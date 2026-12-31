//! What differs between reading for KittenTTS and for Kokoro. Everything that depends on the model is decided here; the
//! rest of the front end follows the [`Manner`] it is given.
use super::symbols::fold;
use crate::model::Family;

/// A way to read English text.
#[derive(Clone, Copy, Debug)]
pub struct Manner {
    /// Whether numbers, abbreviations and symbols are written out first, and long text is then read by sentences. If
    /// not, misaki gets the text as it is, line by line: it can read numbers too, and follows hints.
    pub is_normalized: bool,
    /// Whether digits in unknown words are read as whole numbers, "10km" as "ten km" and not as "one zero km".
    pub says_whole_numbers: bool,
    /// The most phonemes in a chunk.
    pub max_phonemes: usize,
    /// The model's spelling of a phoneme symbol, or `None` for one that is left out.
    pub spelling: fn(char) -> Option<char>,
    /// Symbols of the table that English phonemes may not contain.
    pub foreign: &'static str,
    /// The tokens after the last phoneme.
    pub end_tokens: &'static [i32],
}

impl Manner {
    /// Like KittenTTS' Python code. The models have a ʉ, but were not trained with it for English.
    pub const KITTEN_TTS: Self = Self {
        is_normalized: true,
        says_whole_numbers: false,
        max_phonemes: 350,
        spelling: fold,
        foreign: "ʉ",
        end_tokens: &[10, 0],
    };

    /// Like Kokoro's own package, but for two things. Its chunks have up to 510 phonemes, with which memory grows and
    /// the first sound takes longer. And it asks espeak for unknown words, where KittenTTS' fallback would read numbers
    /// digit by digit.
    ///
    /// The symbol table is KittenTTS', which has five symbols that Kokoro lacks.
    pub const KOKORO: Self = Self {
        is_normalized: false,
        says_whole_numbers: true,
        max_phonemes: 350,
        spelling: Some,
        foreign: "ħʏʑʕˤ",
        end_tokens: &[0],
    };

    /// Exactly like Kokoro's package with KittenTTS' fallback, which is what the comparison with Python runs.
    pub const KOKORO_PACKAGE: Self = Self { says_whole_numbers: false, max_phonemes: 510, ..Self::KOKORO };

    /// How to read for these models.
    pub fn of(family: Family) -> Self {
        match family {
            Family::KittenTts => Self::KITTEN_TTS,
            Family::Kokoro => Self::KOKORO,
        }
    }
}
