//! From text to the model's input: runs the pipeline and packs its phonemes into chunks of token ids.
//!
//! The model reads at most 350 phonemes at a time. Longer text is pronounced again sentence by sentence
//! (which can change words that depend on their neighbours, as in the Python), and the sentences are
//! packed into chunks in order, each as full as possible.
//!
//! Derived from KittenTTS kittentts2_tiny/frontend (Copyright KittenML, Apache-2.0): `front_end`, `_wrap`,
//! `EnglishG2P`, `phonemize` and `KittenTTS2Tiny._tokens`. Changed: ported to Rust, plus input limits.
//! See THIRD_PARTY_NOTICES.md.
use super::data::{text, StrTable};
use super::misaki::{FallbackWord, G2p};
use super::regex::Regex;
use super::tts_norm::TtsNorm;
use super::unicode;
use super::words::{words_in_chunks, ChunkWord, SpokenWord};
use crate::check;
use crate::error::Result;
use crate::model::{Framing, Model};
use crate::weights::Weights;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// The most phonemes in a chunk.
const MAX_PHONEMES: usize = 350;

/// The longest text, in characters. Memory and several patterns grow with the whole text, so longer text
/// should be split by the caller. (The Python has no limit, but the same costs.)
pub(crate) const MAX_CHARS: usize = 10_000;

const START_TOKEN: i32 = 0;

/// What the front end made of a text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeResult {
    /// The text with numbers and abbreviations expanded, as the G2P saw it.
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
}

/// Phonemes the model can read, and what was lost on the way.
struct Phonemes {
    phonemes: String,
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
        })
    }

    /// Makes tokens for this model from now on. A new front end makes them for KittenTTS; Kokoro's end differently.
    pub fn set_model(&mut self, model: &Model) {
        self.symbols.framing = model.framing();
    }

    /// Converts UTF-8 text; invalid bytes are replaced by U+FFFD. Fails for text over 10,000 characters.
    pub fn run(&mut self, utf8: &[u8]) -> Result<FeResult> {
        // No character takes more than four bytes, so this much is too long even before decoding.
        let input = if utf8.len() > 4 * MAX_CHARS { Vec::new() } else { unicode::decode_utf8(utf8) };
        check!(
            utf8.len() <= 4 * MAX_CHARS && input.len() <= MAX_CHARS,
            "text longer than {MAX_CHARS} characters: split it (e.g. by paragraph)"
        );
        let normalized = self.norm.normalize(&input);
        let whole = self.phonemize(&normalized);
        let text = normalized.iter().collect();
        let (result, words) = if whole.phonemes.chars().count() <= MAX_PHONEMES {
            let Phonemes { phonemes, words, fallback, skipped, dropped } = whole;
            let chunks = if phonemes.is_empty() { Vec::new() } else { vec![phonemes.clone()] };
            (FeResult { text, phonemes, fallback, skipped, dropped, chunks, ..FeResult::default() }, words)
        } else {
            self.phonemize_sentences(text, &normalized)
        };
        let tokens = result.chunks.iter().map(|chunk| self.symbols.tokens(chunk)).collect();
        let words = words_in_chunks(&result.chunks, &words, &input);
        Ok(FeResult { tokens, words, ..result })
    }

    /// Splits a chunk in two, at the space nearest to its middle if it has one. `None` if it is too short to.
    pub(crate) fn split(&self, piece: &Piece) -> Option<[Piece; 2]> {
        let end = self.symbols.framing.end_tokens;
        let phonemes = piece.tokens.strip_prefix(&[START_TOKEN])?.strip_suffix(end)?;
        let middle = phonemes.len() / 2;
        let space = self.symbols.ids.get(&' ');
        let spaces = (1..phonemes.len()).filter(|&i| Some(&phonemes[i]) == space);
        let cut = spaces.min_by_key(|i| i.abs_diff(middle)).unwrap_or(middle);
        let (first, second) = phonemes.split_at(cut);
        let chunk = |phonemes: &[i32], offset: usize| {
            let own = 1 + offset..1 + offset + phonemes.len();
            let words = piece.words.iter().filter_map(|word| {
                let tokens = word.tokens.start.max(own.start)..word.tokens.end.min(own.end);
                let tokens = (!tokens.is_empty()).then(|| tokens.start - offset..tokens.end - offset)?;
                Some(ChunkWord { tokens, ..word.clone() })
            });
            Piece { words: words.collect(), tokens: [&[START_TOKEN], phonemes, end].concat() }
        };
        (!first.is_empty()).then(|| [chunk(first, 0), chunk(second, cut)])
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
        result.phonemes = result.chunks.join(" | ");
        (result, words)
    }

    /// Pronounces normalized text with the symbols the model was trained on.
    fn phonemize(&mut self, text: &[char]) -> Phonemes {
        let pronunciation = self.g2p.pronounce(text);
        let (known, unknown): (Vec<char>, Vec<char>) =
            trim(&pronunciation.phonemes).chars().filter_map(fold).partition(|&symbol| self.symbols.is_phoneme(symbol));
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

/// The training data's spelling of a phoneme symbol, or `None` for symbols it left out.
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
    /// for English.
    fn is_phoneme(&self, symbol: char) -> bool {
        symbol != 'ʉ' && self.ids.contains_key(&symbol)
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
            Piece { tokens: frontend.symbols.tokens(text), words }
        };
        let split = |text| frontend.split(&piece(text));
        let expected = |halves: [&str; 2]| Some(halves.map(piece));
        assert_eq!(split("a bit of it"), expected(["a bit", " of it"]));
        assert_eq!(split("abcd"), expected(["ab", "cd"]));
        assert_eq!(split("a"), None);
        assert_eq!(split(""), None);
    }

    #[test]
    fn missing_data_files_are_errors() {
        assert!(Frontend::load("/nonexistent/en_frontend.ktf").is_err());
    }
}
