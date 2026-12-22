//! Grapheme-to-phoneme conversion for American English: misaki 0.9.4's `misaki/en.py`, with the fallback
//! KittenTTS trained with (`kittentts2_tiny/frontend/english.py`) in place of espeak.
//!
//! [`G2p`] tokenizes and tags the text, looks every word up in its lexicon, and hands what that does not
//! know to the `Fallback`. Where the Python would raise (it never does on the reference corpus), a word
//! is left unpronounced instead.
//!
//! `G2P.preprocess` is not here: it strips markdown-style links (`[text](feature)`), but
//! [`tts_norm`](super::tts_norm) has replaced every bracket by then. The token features that only such
//! links can set are left out too.
//!
//! Derived from misaki 0.9.4 (misaki/en.py, Copyright hexgrad, Apache-2.0) and KittenTTS english.py
//! (Copyright KittenML, Apache-2.0). Changed: ported to Rust. See THIRD_PARTY_NOTICES.md.
mod fallback;
mod g2p;
mod lexicon;
mod numbers;
mod phonology;
mod split;
mod word;

pub use fallback::{FallbackWord, Source};
pub use g2p::G2p;
