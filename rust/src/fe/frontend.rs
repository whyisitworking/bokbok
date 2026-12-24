//! From text to the model's input: runs the pipeline and packs its phonemes into chunks of token ids.
//!
//! The model reads at most 350 phonemes at a time. Longer text is pronounced again sentence by sentence
//! (which can change words that depend on their neighbours, as in the Python), and the sentences are
//! packed into chunks in order, each as full as possible.
//!
//! Kokoro reads as in its own Python package instead: misaki gets the text as it is, line by line, and chunks end where
//! they do there. Only their greatest length is the same as for the other models. With the package's 510 phonemes, memory
//! grows, and the first sound takes longer.
//!
//! Derived from KittenTTS kittentts2_tiny/frontend (Copyright KittenML, Apache-2.0): `front_end`, `_wrap`,
//! `EnglishG2P`, `phonemize` and `KittenTTS2Tiny._tokens`. Changed: ported to Rust, plus input limits.
//! The part for Kokoro is derived from kokoro/pipeline.py (Copyright hexgrad, Apache-2.0): `KPipeline.__call__`,
//! `en_tokenize` and `waterfall_last`. See THIRD_PARTY_NOTICES.md.
use super::data::{text, StrTable};
use super::misaki::{take_hints, FallbackWord, G2p};
use super::regex::Regex;
use super::tts_norm::TtsNorm;
use super::unicode;
use super::words::{words_in_chunks, written_words, ChunkWord, SpokenWord, WrittenWord};
use crate::check;
use crate::error::Result;
use crate::model::{Framing, Model, Reading};
use crate::weights::Weights;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// The most phonemes in a chunk.
const MAX_PHONEMES: usize = 350;

/// The most phonemes in a chunk in Kokoro's package.
const MAX_KOKORO_PHONEMES: usize = 510;

/// The longest text, in characters. Memory and several patterns grow with the whole text, so longer text
/// should be split by the caller. (The Python has no limit, but the same costs.)
pub(crate) const MAX_CHARS: usize = 10_000;

const START_TOKEN: i32 = 0;

/// What the front end made of a text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeResult {
    /// The text as the G2P saw it: with numbers and abbreviations expanded, except for Kokoro.
    pub text: String,
    /// All phonemes; chunks are separated by `" | "`.
    pub phonemes: String,
    /// Words that were not in the lexicon.
    pub fallback: Vec<FallbackWord>,
    /// Text that nothing could pronounce.
    pub skipped: Vec<String>,
    /// Phoneme symbols that the model does not have.
    pub dropped: Vec<String>,
    /// The phonemes in pieces the model can read.
    pub chunks: Vec<String>,
    /// The token ids of every chunk, with start and end tokens.
    pub tokens: Vec<Vec<i32>>,
    /// The words of every chunk.
    pub words: Vec<Vec<ChunkWord>>,
}

/// One chunk to speak.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Piece {
    pub tokens: Vec<i32>,
    pub words: Vec<ChunkWord>,
    /// Whether it begins, and ends, where [`Frontend::split`] cut a sentence in two.
    pub is_cut: [bool; 2],
}

/// The English front end.
///
/// ```no_run
/// use kitten_oxide::fe::Frontend;
/// let mut frontend = Frontend::load("en_frontend.ktf")?;
/// let result = frontend.run("Hello, world!".as_bytes())?;
/// for (chunk, tokens) in result.chunks.iter().zip(&result.tokens) {
///     println!("{chunk}: {} tokens", tokens.len());
/// }
/// # Ok::<(), kitten_oxide::error::Error>(())
/// ```
pub struct Frontend {
    norm: TtsNorm,
    g2p: G2p,
    symbols: SymbolTable,
    sentence_break: Regex,
    max_phonemes: usize,
}

/// A text as read, before the words are told apart.
struct Read {
    result: FeResult,
    words: Vec<SpokenWord>,
    written: Vec<WrittenWord>,
    /// Chunks that are only counted, and not spoken.
    remnants: Vec<usize>,
}

/// Phonemes the model can read, and what was lost on the way.
struct Phonemes {
    phonemes: String,
    /// The same in misaki's pieces, and whether a space follows.
    tokens: Vec<(String, bool)>,
    text: String,
    words: Vec<SpokenWord>,
    fallback: Vec<FallbackWord>,
    skipped: Vec<String>,
    dropped: Vec<String>,
}

impl Frontend {
    /// Loads the front end from its data file (`en_frontend.ktf`).
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_weights(&Weights::open(path)?).map_err(|e| e.in_file(path))
    }

    /// Loads the front end from its data file, opened before.
    pub(crate) fn from_weights(weights: &Weights) -> Result<Self> {
        Ok(Frontend {
            norm: TtsNorm::new()?,
            g2p: G2p::load(weights)?,
            symbols: SymbolTable::load(weights)?,
            sentence_break: Regex::new(r"(?<=[.!?…।])\s+|(?<=[。！？])")?,
            max_phonemes: MAX_PHONEMES,
        })
    }

    /// Reads for this model from now on. A new front end reads like KittenTTS; Kokoro has its own ways.
    pub fn set_model(&mut self, model: &Model) {
        self.symbols.framing = model.framing();
        // Where the package asks espeak, KittenTTS' fallback would spell "10km" as "one zero km".
        self.g2p.say_whole_numbers(self.symbols.framing.reading == Reading::Kokoro);
    }

    /// Reads like Kokoro's package, with chunks as long as there, for the comparison with it. Numbers in unknown
    /// words are read digit by digit, like on the side of the Python.
    #[doc(hidden)]
    pub fn read_like_kokoro(&mut self) {
        self.symbols.framing = Framing::KOKORO;
        self.max_phonemes = MAX_KOKORO_PHONEMES;
    }

    /// Converts UTF-8 text; invalid bytes are replaced by U+FFFD. Fails for text over 10,000 characters.
    pub fn run(&mut self, utf8: &[u8]) -> Result<FeResult> {
        // No character takes more than four bytes, so this much is too long even before decoding.
        let input = if utf8.len() > 4 * MAX_CHARS { Vec::new() } else { unicode::decode_utf8(utf8) };
        check!(
            utf8.len() <= 4 * MAX_CHARS && input.len() <= MAX_CHARS,
            "text longer than {MAX_CHARS} characters: split it (e.g. by paragraph)"
        );
        let Read { mut result, words, written, remnants } = match self.symbols.framing.reading {
            Reading::KittenTts => self.read_like_kitten_tts(&input),
            Reading::Kokoro => self.read_lines(&input),
        };
        result.words = words_in_chunks(&result.chunks, &words, &written);
        for &chunk in remnants.iter().rev() {
            result.chunks.remove(chunk);
            result.words.remove(chunk);
        }
        result.phonemes = result.chunks.join(" | ");
        result.tokens = result.chunks.iter().map(|chunk| self.symbols.tokens(chunk)).collect();
        Ok(result)
    }

    /// `front_end`
    fn read_like_kitten_tts(&mut self, input: &[char]) -> Read {
        let normalized = self.norm.normalize(input);
        let whole = self.phonemize(&normalized);
        let text = normalized.iter().collect();
        let (result, words) = if whole.phonemes.chars().count() <= MAX_PHONEMES {
            let Phonemes { phonemes, words, fallback, skipped, dropped, .. } = whole;
            let chunks = if phonemes.is_empty() { Vec::new() } else { vec![phonemes] };
            (FeResult { text, fallback, skipped, dropped, chunks, ..FeResult::default() }, words)
        } else {
            self.phonemize_sentences(text, &normalized)
        };
        let written = written_words(byte_starts(input).into_iter().zip(input.iter().copied()));
        Read { result, words, written, remnants: Vec::new() }
    }

    /// `KPipeline.__call__`
    fn read_lines(&mut self, input: &[char]) -> Read {
        let starts = byte_starts(input);
        let (mut words, mut written, mut remnants) = (Vec::new(), Vec::new(), Vec::new());
        let mut result = FeResult::default();
        // Spaces at the end change how misaki reads the last word: "$5\r\n" is only "five".
        let end = input.iter().rposition(|&c| !unicode::is_space(c)).map_or(0, |last| last + 1);
        let mut next = 0;
        for line in input[..end].split(|&c| c == '\n') {
            let start = next;
            next += line.len() + 1;
            if unicode::trim(line).is_empty() {
                continue;
            }
            let plain = take_hints(line);
            let places = plain.places.into_iter().map(|place| starts[start + place]);
            written.extend(written_words(places.zip(plain.text)));
            let line = self.phonemize(line);
            if !result.text.is_empty() {
                result.text.push('\n');
            }
            result.text += &line.text;
            for (chunk, is_remnant) in pack(&line.tokens, self.max_phonemes) {
                if is_remnant {
                    remnants.push(result.chunks.len());
                }
                result.chunks.push(chunk);
            }
            words.extend(line.words);
            extend_with_new(&mut result.fallback, line.fallback);
            extend_with_new(&mut result.skipped, line.skipped);
            extend_with_new(&mut result.dropped, line.dropped);
        }
        Read { result, words, written, remnants }
    }

    /// Splits a chunk in two, without the space between them. In its middle third, the end of a sentence is best, then
    /// that of a clause; else it is the space nearest to the middle, if there is one. `None` if it is too short to.
    pub(crate) fn split(&self, piece: &Piece) -> Option<[Piece; 2]> {
        let end = self.symbols.framing.end_tokens;
        let phonemes = piece.tokens.strip_prefix(&[START_TOKEN])?.strip_suffix(end)?;
        let middle = phonemes.len() / 2;
        let is_any = |token: i32, symbols: &str| symbols.chars().any(|s| self.symbols.ids.get(&s) == Some(&token));
        let rank = |cut: usize| {
            let last = phonemes[..cut].iter().rfind(|&&token| !is_any(token, "\"”)"));
            match last {
                Some(&last) if cut.abs_diff(middle) <= phonemes.len() / 6 => {
                    if is_any(last, ".!?…") {
                        0
                    } else if is_any(last, ",;:—") {
                        1
                    } else {
                        2
                    }
                }
                _ => 2,
            }
        };
        let spaces = (1..phonemes.len().saturating_sub(1)).filter(|&i| is_any(phonemes[i], " "));
        let space = spaces.min_by_key(|&i| (rank(i), i.abs_diff(middle)));
        let (first, second) = phonemes.split_at(space.unwrap_or(middle));
        // Like other chunks, the new one does not begin with the space.
        let second = &second[usize::from(space.is_some())..];
        let cut = phonemes.len() - second.len();
        let is_cut = space.is_none_or(|space| rank(space) > 0);
        let [starts_cut, ends_cut] = piece.is_cut;
        let chunk = |phonemes: &[i32], offset: usize, is_cut: [bool; 2]| {
            let own = 1 + offset..1 + offset + phonemes.len();
            let words = piece.words.iter().filter_map(|word| {
                let tokens = word.tokens.start.max(own.start)..word.tokens.end.min(own.end);
                let tokens = (!tokens.is_empty()).then(|| tokens.start - offset..tokens.end - offset)?;
                Some(ChunkWord { tokens, ..word.clone() })
            });
            Piece { words: words.collect(), tokens: [&[START_TOKEN], phonemes, end].concat(), is_cut }
        };
        (!first.is_empty()).then(|| [chunk(first, 0, [starts_cut, is_cut]), chunk(second, cut, [is_cut, ends_cut])])
    }

    fn phonemize_sentences(&mut self, text: String, normalized: &[char]) -> (FeResult, Vec<SpokenWord>) {
        let mut words = Vec::new();
        let mut result = FeResult { text, ..FeResult::default() };
        let mut chunk = String::new();
        for sentence in self.sentence_break.split(normalized, None).into_iter().flatten() {
            if unicode::trim(sentence).is_empty() {
                continue;
            }
            let sentence = self.phonemize(sentence);
            words.extend(sentence.words);
            extend_with_new(&mut result.fallback, sentence.fallback);
            extend_with_new(&mut result.skipped, sentence.skipped);
            extend_with_new(&mut result.dropped, sentence.dropped);
            for piece in wrap(&sentence.phonemes) {
                let joined_len = chunk.chars().count() + 1 + piece.chars().count();
                if !chunk.is_empty() && joined_len > MAX_PHONEMES {
                    result.chunks.push(std::mem::replace(&mut chunk, piece.to_string()));
                } else {
                    chunk = trim(&format!("{chunk} {piece}")).to_string();
                }
            }
        }
        if !chunk.is_empty() {
            result.chunks.push(chunk);
        }
        (result, words)
    }

    /// Pronounces text with the symbols the model was trained on.
    fn phonemize(&mut self, text: &[char]) -> Phonemes {
        let pronunciation = self.g2p.pronounce(text);
        let fold = match self.symbols.framing.reading {
            Reading::KittenTts => fold,
            Reading::Kokoro => Some,
        };
        let (known, unknown): (Vec<char>, Vec<char>) =
            trim(&pronunciation.phonemes).chars().filter_map(fold).partition(|&symbol| self.symbols.is_phoneme(symbol));
        let known_only = |phonemes: String| -> String {
            phonemes.chars().filter_map(fold).filter(|&symbol| self.symbols.is_phoneme(symbol)).collect()
        };
        let tokens = pronunciation.tokens.into_iter().map(|(phonemes, space)| (known_only(phonemes), space)).collect();
        let words = pronunciation.words.into_iter().map(|(text, phonemes)| {
            let is_read = |&symbol: &char| symbol != ' ' && self.symbols.is_phoneme(symbol);
            SpokenWord { text, phonemes: phonemes.chars().filter_map(fold).filter(is_read).count() }
        });
        let words = words.collect();
        let dropped: BTreeSet<char> = unknown.into_iter().collect();
        let mut skipped = Vec::new();
        for text in pronunciation.skipped {
            if !skipped.contains(&text) {
                skipped.push(text);
            }
        }
        Phonemes {
            phonemes: known.into_iter().collect(),
            tokens,
            text: pronunciation.text,
            words,
            fallback: pronunciation.fallback,
            skipped,
            dropped: dropped.into_iter().map(String::from).collect(),
        }
    }
}

/// Appends the items that are not in `list` yet. Repeats within `items` stay.
fn extend_with_new<T: PartialEq>(list: &mut Vec<T>, items: Vec<T>) {
    let old_len = list.len();
    for item in items {
        if !list[..old_len].contains(&item) {
            list.push(item);
        }
    }
}

/// `s.strip()` with Python's idea of whitespace.
fn trim(s: &str) -> &str {
    s.trim_matches(unicode::is_space)
}

/// Cuts phonemes into pieces of at most [`MAX_PHONEMES`], at spaces where possible (`_wrap`).
fn wrap(phonemes: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut rest = phonemes;
    while let Some((limit, _)) = rest.char_indices().nth(MAX_PHONEMES) {
        let cut = rest[..limit].rfind(' ').filter(|&cut| cut > 0).unwrap_or(limit);
        pieces.push(&rest[..cut]);
        rest = trim(&rest[cut..]);
    }
    if !rest.is_empty() {
        pieces.push(rest);
    }
    pieces
}

/// Cuts the pieces of a line into chunks for Kokoro (`en_tokenize`), after a sentence or a pause where possible.
///
/// A chunk still comes out longer if a single word is, or by a symbol, as spaces are miscounted. The Python leaves out
/// what is beyond the 510 that the network takes. Here only a rest of a symbol or two is left out, which by itself would
/// be a noise: it is marked with `true`.
fn pack(tokens: &[(String, bool)], max_phonemes: usize) -> Vec<(String, bool)> {
    let mut chunks = Vec::new();
    // the chunk being filled, and its length as the Python counts it: without the space at its end after a cut
    let (mut start, mut count) = (0, 0);
    for (i, (phonemes, space_after)) in tokens.iter().enumerate() {
        let len = phonemes.trim_end_matches(unicode::is_space).chars().count();
        let mut space = usize::from(*space_after);
        if count + len > max_phonemes {
            let cut = start + cut_after_pause(&tokens[start..i], count + len, max_phonemes);
            chunks.push(joined(&tokens[start..cut]));
            start = cut;
            count = joined(&tokens[start..i]).chars().count();
            if start == i && len == 0 {
                space = 0;
            }
        }
        count += phonemes.chars().count() + space;
    }
    chunks.push(joined(&tokens[start..]));
    let mut pieces = Vec::new();
    for chunk in chunks {
        let phonemes: Vec<char> = chunk.chars().collect();
        for (i, piece) in phonemes.chunks(MAX_KOKORO_PHONEMES).enumerate() {
            pieces.push((piece.iter().collect(), i > 0 && piece.len() <= 2));
        }
    }
    pieces
}

/// The byte at which each character of a text begins.
fn byte_starts(text: &[char]) -> Vec<usize> {
    let after = |byte: &mut usize, c: &char| Some(std::mem::replace(byte, *byte + c.len_utf8()));
    text.iter().scan(0, after).collect()
}

/// How many of the pieces to put into a chunk when the next one would make it `next_count` long (`waterfall_last`).
fn cut_after_pause(tokens: &[(String, bool)], next_count: usize, max_phonemes: usize) -> usize {
    let is_any = |token: &(String, bool), marks: &str| {
        let mut symbols = token.0.chars();
        matches!((symbols.next(), symbols.next()), (Some(symbol), None) if marks.contains(symbol))
    };
    for marks in ["!.?…", ":;", ",—"] {
        let Some(last) = tokens.iter().rposition(|token| is_any(token, marks)) else { continue };
        let is_closed_after = tokens.get(last + 1).is_some_and(|token| is_any(token, ")”"));
        let cut = last + 1 + usize::from(is_closed_after);
        if next_count - joined(&tokens[..cut]).chars().count() <= max_phonemes {
            return cut;
        }
    }
    tokens.len()
}

/// `tokens_to_ps`
fn joined(tokens: &[(String, bool)]) -> String {
    let all: String =
        tokens.iter().flat_map(|(phonemes, space)| [phonemes.as_str(), if *space { " " } else { "" }]).collect();
    trim(&all).to_string()
}

/// KittenTTS' spelling of a phoneme symbol, or `None` for symbols it left out.
fn fold(c: char) -> Option<char> {
    match c {
        // diacritics: dental, syllabic (below and above), non-syllabic
        '\u{32A}' | '\u{329}' | '\u{30D}' | '\u{32F}' => None,
        '\u{5}'..='\u{8}' | '{' | '}' | '[' | ']' | '¿' | '¡' => None,
        'ɭ' | 'ɫ' => Some('l'),
        'ɵ' => Some('ø'),
        // Greek epsilon for the IPA letter
        '\u{3B5}' => Some('\u{25B}'),
        '\u{202F}' => Some(' '),
        _ => Some(c),
    }
}

/// The model's symbols and their token ids.
struct SymbolTable {
    ids: HashMap<char, i32>,
    framing: Framing,
}

impl SymbolTable {
    fn load(weights: &Weights) -> Result<Self> {
        let table = StrTable::open(weights, "vocab")?;
        check!(table.iter().all(|(_, id)| id.len() == 4), "bad vocab entry");
        let entry = |(symbol, id): (&[u8], &[u8])| {
            // symbols of several characters cannot occur in a phoneme string
            let [symbol] = <[char; 1]>::try_from(text(symbol).chars().collect::<Vec<_>>()).ok()?;
            Some((symbol, i32::from_le_bytes(*id.first_chunk()?)))
        };
        Ok(SymbolTable { ids: table.iter().filter_map(entry).collect(), framing: Framing::KITTEN })
    }

    /// Whether English phonemes may contain the symbol. The model also has ʉ, but was not trained with it
    /// for English. The table is KittenTTS', which has five more symbols than Kokoro.
    fn is_phoneme(&self, symbol: char) -> bool {
        let foreign = match self.framing.reading {
            Reading::KittenTts => "ʉ",
            Reading::Kokoro => "ħʏʑʕˤ",
        };
        !foreign.contains(symbol) && self.ids.contains_key(&symbol)
    }

    /// The model input for a chunk (`_tokens`). Parentheses without a token of their own become commas.
    fn tokens(&self, chunk: &str) -> Vec<i32> {
        let id = |symbol| {
            let id = self.ids.get(&symbol);
            id.or_else(|| self.ids.get(&',').filter(|_| matches!(symbol, '(' | ')')))
        };
        let mut tokens = vec![START_TOKEN];
        tokens.extend(chunk.chars().filter_map(id));
        tokens.extend(self.framing.end_tokens);
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontends_can_move_between_threads() {
        fn assert_send<T: Send>() {}
        assert_send::<Frontend>();
    }

    #[test]
    fn wrapping_prefers_spaces() {
        let long = format!("{} {}", "a".repeat(300), "b".repeat(400));
        let lengths: Vec<usize> = wrap(&long).into_iter().map(str::len).collect();
        assert_eq!(lengths, [300, MAX_PHONEMES, 50]);
    }

    #[test]
    fn chunks_for_kokoro_end_after_a_pause() {
        let word = |len: usize| ("a".repeat(len), true);
        let mark = |mark: &str| (mark.to_string(), true);
        let pack = |tokens: &[(String, bool)]| pack(tokens, 510);
        let lens = |tokens: &[(String, bool)]| pack(tokens).iter().map(|chunk| chunk.0.len()).collect::<Vec<_>>();
        assert_eq!(lens(&[word(300), mark(","), word(50), mark("."), word(100), word(100)]), [355, 201]);
        // after the comma, since too much would be left after the full stop
        assert_eq!(lens(&[word(30), mark("."), word(440), mark(","), word(150)]), [475, 150]);
        assert_eq!(lens(&[word(300), word(200), word(100)]), [501, 100]);
        assert_eq!(lens(&[word(1100)]), [510, 510, 80]);
        let is_remnant = |tokens: &[(String, bool)]| pack(tokens).last().is_some_and(|chunk| chunk.1);
        // Kept to fewer phonemes, nothing is lost up to 510.
        let short = super::pack(&[(format!("{} ", "a".repeat(175)), false), word(175), mark("!")], 350);
        assert_eq!(short.iter().map(|(chunk, _)| chunk.len()).sum::<usize>(), 352);
        assert!(super::pack(&[word(351)], 350) == [("a".repeat(351), false)]);
        assert!(is_remnant(&[word(512)]) && !is_remnant(&[word(513)]) && !is_remnant(&[word(510), word(1)]));
        assert!(pack(&[mark("")]).is_empty() && pack(&[]).is_empty());
    }

    #[test]
    fn only_repeats_of_older_items_are_left_out() {
        let mut list = vec![1, 2];
        extend_with_new(&mut list, vec![2, 3, 3]);
        assert_eq!(list, [1, 2, 3, 3]);
    }

    #[test]
    fn long_chunks_split_near_the_middle() {
        let Some(models) = crate::testing::models_with(&["en_frontend.ktf"]) else { return };
        let frontend = Frontend::load(models.join("en_frontend.ktf")).unwrap();
        // One word per run of letters, named after its place in the whole.
        let piece = |text: &str| {
            let word = |(at, letters): (usize, &str)| ChunkWord {
                text: String::new(),
                source: 0..0,
                tokens: 1 + at..1 + at + letters.len(),
            };
            let words = text.split(' ').map(|word| (word.as_ptr() as usize - text.as_ptr() as usize, word));
            let words = words.filter(|(_, letters)| !letters.is_empty()).map(word).collect();
            Piece { tokens: frontend.symbols.tokens(text), words, is_cut: [false; 2] }
        };
        let split = |text| frontend.split(&piece(text));
        let expected = |[first, second]: [&str; 2]| {
            let is_cut = !first.ends_with('.');
            let first = Piece { is_cut: [false, is_cut], ..piece(first) };
            Some([first, Piece { is_cut: [is_cut, false], ..piece(second) }])
        };
        assert_eq!(split("a bit of it"), expected(["a bit", "of it"]));
        assert_eq!(split("a, bit it. of a bit"), expected(["a, bit it.", "of a bit"]));
        assert_eq!(split("a bit of, it a bit"), expected(["a bit of,", "it a bit"]));
        assert_eq!(split("a. bit of it a bit"), expected(["a. bit of", "it a bit"]));
        assert_eq!(split("abcd "), expected(["ab", "cd "]));
        assert_eq!(split("abcd"), expected(["ab", "cd"]));
        assert_eq!(split("a"), None);
        assert_eq!(split(""), None);
    }

    #[test]
    fn missing_data_files_are_errors() {
        assert!(Frontend::load("/nonexistent/en_frontend.ktf").is_err());
    }
}
