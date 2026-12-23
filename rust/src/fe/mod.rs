//! English text front end: text -> phonemes -> model token ids, on device and without Python.
//!
//! The pipeline is a port of KittenTTS's Python front end and of the third-party pieces it uses, and it
//! produces the same output at every stage:
//!
//! 1. `tts_norm` expands numbers, dates, abbreviations and symbols to their spoken form;
//! 2. `spacy` tokenizes the result and tags parts of speech;
//! 3. `misaki` turns tokens into phonemes: lexicon first, then CMUdict, then the small `bart` model;
//! 4. `frontend` folds the phonemes to the model's symbols and splits them into chunks of token ids.
//!
//! Below those sit `regex` (Python `re` semantics), `unicode` (CPython 3.11's Unicode 14 tables),
//! `num2words`, and `data` (the string tables of the `.ktf` data file).
//!
//! Text that regular expressions run on is a slice of `char`, so that indices are Python's `str` indices;
//! words and phonemes, which are looked up and glued together, are ordinary strings.
#![forbid(unsafe_code)]

pub(crate) mod bart;
pub(crate) mod data;
pub(crate) mod frontend;
mod linalg;
pub(crate) mod misaki;
pub(crate) mod num2words;
pub(crate) mod regex;
pub(crate) mod spacy;
pub(crate) mod tts_norm;
pub(crate) mod unicode;
#[rustfmt::skip] // generated
mod unicode_tables;
mod words;

pub use frontend::{FeResult, Frontend};
pub(crate) use frontend::{Piece, MAX_CHARS};
pub use misaki::{FallbackWord, Source};
pub use words::ChunkWord;

/// The parts of the pipeline, for the probe binaries that compare them with Python (`engine/tests/test_fe.py`). Not
/// part of the API.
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

/// The converted data file for unit tests, which pass vacuously without it.
#[cfg(test)]
fn test_data() -> Option<crate::weights::Weights> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../engine/models/en_frontend.ktf");
    if !std::fs::exists(path).unwrap_or(false) {
        eprintln!("skipped: no {path}");
        return None;
    }
    Some(crate::weights::Weights::open(path).unwrap())
}
