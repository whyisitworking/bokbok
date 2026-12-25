//! From text to the model's input: runs the pipeline and packs its phonemes into chunks of token ids.
//!
//! The model reads at most 350 phonemes at a time. Longer text is pronounced again sentence by sentence
//! (which can change words that depend on their neighbours, as in the Python), and the sentences are
//! packed into chunks in order, each as full as possible.
//!
//! Kokoro reads as in its own Python package instead: misaki gets the text as it is, line by line, and chunks end where
//! they do there. [`Manner`] has all that differs.
//!
//! Derived from KittenTTS kittentts2_tiny/frontend (Copyright KittenML, Apache-2.0): `front_end`,
//! `EnglishG2P` and `phonemize`. Changed: ported to Rust, plus input limits.
//! The part for Kokoro is derived from kokoro/pipeline.py (Copyright hexgrad, Apache-2.0): `KPipeline.__call__`.
//! See THIRD_PARTY_NOTICES.md.
use super::chunks::{pack, wrap, Packed, Piece};
use super::manner::Manner;
use super::misaki::{take_hints, FallbackWord, G2p, Hint, Plain, SpokenToken};
use super::regex::Regex;
use super::symbols::SymbolTable;
use super::tts_norm::TtsNorm;
use super::unicode::{self, trim_str};
use super::words::{words_in_chunks, written_words, ChunkWord, SpokenWord, WrittenWord};
use crate::check;
use crate::error::Result;
use crate::weights::Weights;
use std::collections::BTreeSet;
use std::ops::Range;
use std::path::Path;

/// The longest text, in characters. Memory and several patterns grow with the whole text, so longer text
/// should be split by the caller. (The Python has no limit, but the same costs.)
pub const MAX_CHARS: usize = 10_000;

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

/// The English front end.
///
/// ```no_run
/// use bokbok::fe::Frontend;
/// let mut frontend = Frontend::load("en_frontend.ktf")?;
/// let result = frontend.run("Hello, world!".as_bytes())?;
/// for (chunk, tokens) in result.chunks.iter().zip(&result.tokens) {
///     println!("{chunk}: {} tokens", tokens.len());
/// }
/// # Ok::<(), bokbok::error::Error>(())
/// ```
pub struct Frontend {
    norm: TtsNorm,
    g2p: G2p,
    symbols: SymbolTable,
    sentence_break: Regex,
    manner: Manner,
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
    /// The same in misaki's pieces.
    tokens: Vec<SpokenToken>,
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
            manner: Manner::KITTEN_TTS,
        })
    }

    /// Reads for this model from now on. A new front end reads like KittenTTS; Kokoro has its own ways.
    pub fn set_model(&mut self, model: &crate::Model) {
        self.set_manner(Manner::of(model.family()));
    }

    /// Reads exactly like Kokoro's package from now on, for the comparison with it.
    #[doc(hidden)]
    pub fn read_like_kokoro(&mut self) {
        self.set_manner(Manner::KOKORO_PACKAGE);
    }

    fn set_manner(&mut self, manner: Manner) {
        self.g2p.say_whole_numbers(manner.says_whole_numbers);
        self.manner = manner;
    }

    /// Converts UTF-8 text; invalid bytes are replaced by U+FFFD. Fails for text over 10,000 characters.
    pub fn run(&mut self, utf8: &[u8]) -> Result<FeResult> {
        // No character takes more than four bytes, so this much is too long even before decoding.
        let input = if utf8.len() > 4 * MAX_CHARS { Vec::new() } else { unicode::decode_utf8(utf8) };
        check!(
            utf8.len() <= 4 * MAX_CHARS && input.len() <= MAX_CHARS,
            "text longer than {MAX_CHARS} characters: split it (e.g. by paragraph)"
        );
        let Read { mut result, words, written, remnants } =
            if self.manner.is_normalized { self.read_normalized(&input) } else { self.read_lines(&input) };
        result.words = words_in_chunks(&result.chunks, &words, &written);
        for &chunk in remnants.iter().rev() {
            result.chunks.remove(chunk);
            result.words.remove(chunk);
        }
        result.phonemes = result.chunks.join(" | ");
        result.tokens = result.chunks.iter().map(|chunk| self.symbols.tokens(chunk, self.manner.end_tokens)).collect();
        Ok(result)
    }

    /// `front_end`
    fn read_normalized(&mut self, input: &[char]) -> Read {
        let normalized = self.norm.normalize(input);
        let whole = self.phonemize(&normalized, &[]);
        let text = normalized.iter().collect();
        let (result, words) = if whole.phonemes.chars().count() <= self.manner.max_phonemes {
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
            next += line.len() + 1;
            let line = unicode::trim_start(line);
            if line.is_empty() {
                continue;
            }
            let start = next - 1 - line.len();
            let Plain { text, places, hints } = take_hints(line);
            let places = places.into_iter().map(|place| starts[start + place]);
            written.extend(written_words(places.zip(text.iter().copied())));
            let line = self.phonemize(&text, &hints);
            if !result.text.is_empty() {
                result.text.push('\n');
            }
            result.text.extend(&text);
            for Packed { phonemes, is_remnant } in pack(&line.tokens, self.manner.max_phonemes) {
                if is_remnant {
                    remnants.push(result.chunks.len());
                }
                result.chunks.push(phonemes);
            }
            words.extend(line.words);
            extend_with_new(&mut result.fallback, line.fallback);
            extend_with_new(&mut result.skipped, line.skipped);
            extend_with_new(&mut result.dropped, line.dropped);
        }
        Read { result, words, written, remnants }
    }

    /// Splits a chunk in two, see [`Piece::split`].
    pub(crate) fn split(&self, piece: &Piece) -> Option<[Piece; 2]> {
        piece.split(&self.symbols, self.manner.end_tokens)
    }

    fn phonemize_sentences(&mut self, text: String, normalized: &[char]) -> (FeResult, Vec<SpokenWord>) {
        let mut words = Vec::new();
        let mut result = FeResult { text, ..FeResult::default() };
        let mut chunk = String::new();
        for sentence in self.sentence_break.split(normalized, None).into_iter().flatten() {
            let sentence = unicode::trim_start(sentence);
            if sentence.is_empty() {
                continue;
            }
            let sentence = self.phonemize(sentence, &[]);
            words.extend(sentence.words);
            extend_with_new(&mut result.fallback, sentence.fallback);
            extend_with_new(&mut result.skipped, sentence.skipped);
            extend_with_new(&mut result.dropped, sentence.dropped);
            for piece in wrap(&sentence.phonemes, self.manner.max_phonemes) {
                let joined_len = chunk.chars().count() + 1 + piece.chars().count();
                if !chunk.is_empty() && joined_len > self.manner.max_phonemes {
                    result.chunks.push(std::mem::replace(&mut chunk, piece.to_string()));
                } else {
                    chunk = trim_str(&format!("{chunk} {piece}")).to_string();
                }
            }
        }
        if !chunk.is_empty() {
            result.chunks.push(chunk);
        }
        (result, words)
    }

    /// Pronounces text with the symbols the model was trained on.
    fn phonemize(&mut self, text: &[char], hints: &[(Range<usize>, Hint)]) -> Phonemes {
        let pronunciation = self.g2p.pronounce(text, hints);
        let Manner { spelling, foreign, .. } = self.manner;
        let is_phoneme = |symbol: char| !foreign.contains(symbol) && self.symbols.contains(symbol);
        let (known, unknown): (Vec<char>, Vec<char>) =
            trim_str(&pronunciation.phonemes).chars().filter_map(spelling).partition(|&symbol| is_phoneme(symbol));
        let known_only = |phonemes: String| -> String {
            phonemes.chars().filter_map(spelling).filter(|&symbol| is_phoneme(symbol)).collect()
        };
        let tokens = pronunciation.tokens.into_iter();
        let tokens = tokens.map(|token| SpokenToken { phonemes: known_only(token.phonemes), ..token }).collect();
        let words = pronunciation.words.into_iter().map(|(text, phonemes)| {
            let is_read = |&symbol: &char| symbol != ' ' && is_phoneme(symbol);
            SpokenWord { text, phonemes: phonemes.chars().filter_map(spelling).filter(is_read).count() }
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

/// The byte at which each character of a text begins.
fn byte_starts(text: &[char]) -> Vec<usize> {
    let after = |byte: &mut usize, c: &char| Some(std::mem::replace(byte, *byte + c.len_utf8()));
    text.iter().scan(0, after).collect()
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
    fn only_repeats_of_older_items_are_left_out() {
        let mut list = vec![1, 2];
        extend_with_new(&mut list, vec![2, 3, 3]);
        assert_eq!(list, [1, 2, 3, 3]);
    }

    #[test]
    fn missing_data_files_are_errors() {
        assert!(Frontend::load("/nonexistent/en_frontend.ktf").is_err());
    }
}
