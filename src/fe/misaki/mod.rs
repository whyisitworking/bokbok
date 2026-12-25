//! Grapheme-to-phoneme conversion for American English: misaki 0.9.4's `misaki/en.py`, with the fallback
//! KittenTTS trained with (`kittentts2_tiny/frontend/english.py`) in place of espeak.
//!
//! [`G2p`] tokenizes and tags the text, looks every word up in its lexicon, and hands what that does not
//! know to the `Fallback`. Where the Python would raise (it never does on the reference corpus), a word
//! is left unpronounced instead.
//!
//! KittenTTS' own rules ([`tts_norm`](super::tts_norm)) run before it, and leave neither digits nor brackets. Kokoro
//! gets the text as it is, so only there it reads numbers and follows [`hints`].
//!
//! Derived from misaki 0.9.4 (misaki/en.py, Copyright hexgrad, Apache-2.0) and KittenTTS english.py
//! (Copyright KittenML, Apache-2.0). Changed: ported to Rust. See THIRD_PARTY_NOTICES.md.
mod fallback;
mod g2p;
mod hints;
mod lexicon;
mod numbers;
mod phonology;
mod split;
mod word;

pub use fallback::{FallbackWord, Source};
pub use g2p::{G2p, SpokenToken};
pub(super) use hints::{take_hints, Hint, Plain};
