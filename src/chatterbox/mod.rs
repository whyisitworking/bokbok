//! Chatterbox Nano: a language model writes speech tokens for the text, and a second network turns them into sound.
//!
//! It shares the numeric parts of the library with the other models, and nothing else: `tests/boundary.rs` checks that.
#![allow(dead_code)] // until the engine is complete
mod attention;
mod decoder;
mod encoder;
mod engine;
mod excitation;
mod language;
mod layers;
#[rustfmt::skip] // generated
mod letters;
mod sampling;
mod speaking;
mod text;
mod timing;
mod tokenizer;
mod vocoder;
mod voice;

#[cfg(feature = "probes")]
pub use engine::{ChatterboxMethod, ChatterboxPiece, ChatterboxStream, ChatterboxTts};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    /// A file that `reference/chatterbox` makes.
    pub fn model(name: &str) -> PathBuf {
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models")).join(name)
    }

    pub fn temporary(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("bokbok-chatterbox-{}-{name}", std::process::id()))
    }
}
