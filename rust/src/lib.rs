//! On-device text to speech with KittenTTS 2 (pico, nano and mini) and Kokoro, written for phones.
//!
//! ```no_run
//! use kitten_oxide::{KittenTts, Utterance};
//!
//! let mut tts = KittenTts::open("models/nano")?;
//! tts.synthesize("Hello from Rust.")?.write_wav("hello.wav")?;
//!
//! let story = Utterance::new("Once upon a time...").voice("otis").speed(1.2);
//! for speech in tts.stream(story)? {
//!     let samples = speech?.into_samples(); // 24 kHz mono, ready to play
//! }
//! # Ok::<(), kitten_oxide::Error>(())
//! ```
//!
//! [`KittenTts`] is all most apps need. The parts it is made of are public too, for phonemes of your own, blended
//! voices or pinned threads: a [`Frontend`](fe::Frontend) turns text into tokens, [`Voices`] has a style for them, a
//! [`Synthesizer`] speaks them, and [`audio::postprocess`] makes the result fit to play.
//!
//! Other languages use the C API in `kitten_tts.h`, implemented by the `capi` module.
//!
//! # Structure
//!
//! | Module | What it does |
//! |---|---|
//! | [`KittenTts`] | text to speech, with everything below |
//! | [`fe`] | English text to phoneme tokens |
//! | `model` | the network, one type per module of the PyTorch original |
//! | `accel` | runs the decoder and the heavy part of the vocoder on a GPU |
//! | `kernels` | convolutions, attention, LSTM and other numeric building blocks |
//! | [`Synthesizer`] | runs a model: threads, precision, batches |
//! | `tensor`, `pool`, `simd`, `math` | what the kernels are made of |
//!
//! `unsafe` code is confined to the convolution kernels (Accelerate's included), `tensor`, `pool`, `simd`, one
//! system call in `cpu`, the memory-mapped files in `weights`, the GPU calls in `accel::vulkan::device` and
//! `accel::metal::device`, and the C API.
//!
//! # Environment
//!
//! Two variables pick code paths, for tests and measurements: `KT_ACCELERATE=0` uses the NEON kernels on Apple
//! devices too, and `KT_KERNEL=lane` or `dup` forces one of the two single-precision kernels. The C API reads a
//! few more, listed in `capi`.

#[cfg(not(target_arch = "aarch64"))]
compile_error!("kitten-oxide runs on 64-bit Arm only (aarch64): Android, iOS, Apple silicon Macs and arm64 Linux");

mod accel;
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
#[cfg(test)]
mod testing;
mod tts;
mod voices;
pub mod weights;

pub use accel::Accelerator;
pub use audio::SAMPLE_RATE;
pub(crate) use error::check;
pub use error::{Error, Result};
pub use model::{Model, MAX_FRAMES, SAMPLES_PER_FRAME, STYLE_LEN};
pub use synthesizer::{Audio, Chunk, Precision, Synthesizer, MAX_THREADS};
pub use tts::{Builder, KittenTts, Speech, Stream, Utterance, Word, SPEEDS};
pub use voices::Voices;
