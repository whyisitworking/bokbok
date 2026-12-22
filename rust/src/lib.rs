//! On-device text to speech with KittenTTS 2 (nano and pico), written for phones.
//!
//! ```no_run
//! use kitten_tts::{audio, fe::Frontend, Chunk, Model, Synthesizer, Voices};
//! use std::sync::Arc;
//!
//! # fn main() -> kitten_tts::error::Result<()> {
//! let mut frontend = Frontend::load("en_frontend.ktf")?;
//! let voices = Voices::load("nano_en.ktv")?;
//! let mut synthesizer = Synthesizer::new(Arc::new(Model::load("nano.ktw")?), 2)?;
//!
//! for (i, tokens) in frontend.run("Hello there.".as_bytes())?.tokens.iter().enumerate() {
//!     let style = voices.style("eleanor", tokens.len())?;
//!     let mut speech = synthesizer.synthesize(Chunk { tokens, style }, 1.0)?;
//!     let playable = audio::postprocess(&mut speech.samples, &speech.durations, i == 0);
//!     // play(&speech.samples[playable]);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! Other languages use the C API in `kitten_tts.h`, implemented by the `capi` module.
//!
//! # Structure
//!
//! | Module | What it does |
//! |---|---|
//! | [`fe`] | English text to phoneme tokens |
//! | `model` | the network, one type per module of the PyTorch original |
//! | `kernels` | convolutions, attention, LSTM and other numeric building blocks |
//! | [`Synthesizer`] | runs a model: threads, precision, batches |
//! | `tensor`, `pool`, `simd`, `math` | what the kernels are made of |
//!
//! `unsafe` code is confined to the convolution kernels (Accelerate's included), `tensor`, `pool`, `simd`, one
//! system call in `cpu`, the memory-mapped files in `weights`, and the C API.
//!
//! # Environment
//!
//! Two variables pick code paths, for tests and measurements: `KT_ACCELERATE=0` uses the NEON kernels on Apple
//! devices too, and `KT_KERNEL=lane` or `dup` forces one of the two single-precision kernels. The C API reads a
//! few more, listed in `capi`.

pub mod audio;
mod capi;
mod cpu;
pub mod error;
pub mod fe;
mod kernels;
mod math;
mod model;
mod pool;
mod simd;
mod synthesizer;
mod tensor;
mod voices;
pub mod weights;

pub(crate) use error::check;
pub use model::{Model, MAX_FRAMES, SAMPLES_PER_FRAME, STYLE_LEN};
pub use synthesizer::{Audio, Chunk, Precision, Synthesizer, MAX_THREADS};
pub use voices::Voices;
