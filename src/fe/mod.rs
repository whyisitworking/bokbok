//! English text front end: text -> phonemes -> model token ids, on device and without Python.
//!
//! The pipeline is a port of KittenTTS's Python front end and of the third-party pieces it uses, and it
//! produces the same output at every stage:
//!
//! 1. `tts_norm` expands numbers, dates, abbreviations and symbols to their spoken form;
//! 2. `spacy` tokenizes the result and tags parts of speech;
//! 3. `misaki` turns tokens into phonemes: lexicon first, then CMUdict, then the small `bart` model;
//! 4. `symbols` folds the phonemes to the model's symbols, and `chunks` cuts them into what it can read at a time.
//!
//! `frontend` runs the steps. For Kokoro it does what that model's own Python package does: the first step is left out,
//! since misaki can read numbers and symbols too, and the last one cuts elsewhere. `manner` has all that differs.
//!
//! One text has a greatest length. `sections` cuts a longer one before it gets here, where a reader would pause.
//!
//! Below those sit `regex` (Python `re` semantics), `unicode` (CPython 3.11's Unicode 14 tables),
//! `num2words`, and `data` (the string tables of the `.ktf` data file).
//!
//! Text that regular expressions run on is a slice of `char`, so that indices are Python's `str` indices;
//! words and phonemes, which are looked up and glued together, are ordinary strings.
#![forbid(unsafe_code)]

pub(crate) mod bart;
mod chunks;
pub(crate) mod data;
pub(crate) mod frontend;
mod linalg;
mod manner;
pub(crate) mod misaki;
pub(crate) mod num2words;
pub(crate) mod regex;
mod sections;
pub(crate) mod spacy;
mod symbols;
pub(crate) mod tts_norm;
pub(crate) mod unicode;
#[rustfmt::skip] // generated
mod unicode_tables;
mod words;

pub(crate) use chunks::Piece;
pub use frontend::{FeResult, Frontend};
pub use misaki::{FallbackWord, Source};
pub(crate) use sections::first_section;
pub use words::ChunkWord;

/// The parts of the pipeline, for the probe binaries that compare them with Python
/// (`reference/tests/test_frontend.py`). Not part of the API.
#[cfg(feature = "probes")]
#[doc(hidden)]
pub mod probe {
    pub use super::misaki::G2p;
    pub use super::spacy::{Tagger, Tokenizer};
    pub use super::tts_norm::TtsNorm;

    pub mod num2words {
        pub use crate::fe::num2words::*;
    }
    pub mod regex {
        pub use crate::fe::regex::*;
    }
    pub mod unicode {
        pub use crate::fe::unicode::*;
    }
}

/// The converted data file for unit tests.
#[cfg(test)]
fn test_data() -> Option<crate::weights::Weights> {
    const FILE: &str = "en_frontend.ktf";
    Some(crate::weights::Weights::open(crate::testing::models_with(&[FILE])?.join(FILE)).unwrap())
}
