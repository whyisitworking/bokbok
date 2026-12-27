//! Chatterbox Nano: a language model writes speech tokens for the text, and a second network turns them into sound.
//!
//! It shares the numeric parts of the library with the other models, and nothing else: `tests/boundary.rs` checks that.
#![cfg_attr(not(feature = "probes"), allow(dead_code))] // public without `probes` when its interface is final
mod attention;
mod decoder;
mod encoder;
mod engine;
mod excitation;
mod language;
mod layers;
#[rustfmt::skip] // generated
mod letters;
mod prefix_file;
mod sampling;
mod sound;
mod speaking;
mod text;
mod timing;
mod tokenizer;
mod vocoder;
mod voice;
#[cfg(vulkan)]
mod vulkan;

#[cfg(feature = "probes")]
pub use engine::{ChatterboxMethod, ChatterboxPiece, ChatterboxStream, ChatterboxTts};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    /// A file that `reference/chatterbox` makes.
    pub fn model(name: &str) -> PathBuf {
        let default = || PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models"));
        std::env::var_os("BB_MODELS").map_or_else(default, PathBuf::from).join(name)
    }

    pub fn temporary(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("bokbok-chatterbox-{}-{name}", std::process::id()))
    }
}
