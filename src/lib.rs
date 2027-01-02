//! On-device text to speech with KittenTTS 2 (pico, nano and mini) and Kokoro, written for phones.
//!
//! ```no_run
//! use bokbok::{BokbokTts, Utterance};
//!
//! let mut tts = BokbokTts::open("models/nano")?;
//! tts.synthesize("Hello from Rust.")?.write_wav("hello.wav")?;
//!
//! let story = Utterance::new("Once upon a time...").voice("otis").speed(1.2);
//! for speech in tts.stream(story)? {
//!     let samples = speech?.into_samples(); // 24 kHz mono, ready to play
//! }
//! # Ok::<(), bokbok::Error>(())
//! ```
//!
//! [`BokbokTts`] is all most apps need. The parts it is made of are public too, for tokens of your own or pinned
//! threads: a [`Frontend`](fe::Frontend) turns text into tokens, [`Voices`] has a style for them, a [`Synthesizer`]
//! speaks them, and [`audio::postprocess`] makes the result fit to play.
//!
//! Other languages use the C API in `bokbok.h`, implemented by the `capi` module.
//!
//! # Structure
//!
//! | Module | What it does |
//! |---|---|
//! | [`BokbokTts`] | text to speech, with everything below |
//! | [`fe`] | English text to phoneme tokens |
//! | `model` | the network, one type per module of the PyTorch original |
//! | `accel` | runs the decoder, the heavy part of the vocoder and, for speed, the text model on a GPU |
//! | `chatterbox` | Chatterbox Nano and Turbo: its network, text and voices, apart from all of the above. With the feature of that name |
//! | `kernels` | convolutions, attention, LSTM and other numeric building blocks |
//! | [`Synthesizer`] | runs a model: threads, precision, batches |
//! | `runtime`, `spectral`, `speech`, `unicode` | what all models share besides the kernels |
//! | `tensor`, `pool`, `simd`, `math` | what the kernels are made of |
//!
//! `unsafe` code is confined to the convolution kernels (Accelerate's included), `tensor`, `pool`, `simd`, one
//! system call in `cpu`, the memory-mapped files in `weights`, the GPU calls in `accel::vulkan::device` and
//! `accel::metal::device`, and the C API.
//!
//! # Environment
//!
//! Two variables pick code paths, for tests and measurements: `BB_ACCELERATE=0` uses the NEON kernels on Apple
//! devices too, and `BB_KERNEL=lane` or `dup` forces one of the two single-precision kernels. The C API reads a
//! few more, listed in `capi`.

#[cfg(not(target_arch = "aarch64"))]
compile_error!("bokbok runs on 64-bit Arm only (aarch64): Android, iOS, Apple silicon Macs and arm64 Linux");

mod accel;
pub mod audio;
mod capi;
#[cfg(feature = "chatterbox")]
mod chatterbox;
mod cpu;
pub mod error;
pub mod fe;
mod kernels;
mod math;
mod model;
mod pool;
mod runtime;
mod simd;
mod spectral;
mod speech;
mod synthesizer;
mod tensor;
#[cfg(test)]
mod testing;
mod tts;
mod unicode;
#[allow(dead_code)] // Chatterbox alone uses some
#[rustfmt::skip] // generated
mod unicode_tables;
mod voices;
pub mod weights;

#[cfg(all(feature = "chatterbox", feature = "probes"))]
pub use accel::allocated_bytes;
pub use accel::Accelerator;
pub use audio::SAMPLE_RATE;
#[cfg(feature = "chatterbox")]
pub use chatterbox::{
    ChatterboxCloner, ChatterboxMethod, ChatterboxPiece, ChatterboxSampling, ChatterboxStream, ChatterboxTts,
};
pub(crate) use error::check;
pub use error::{Error, Result};
pub use model::{Model, MAX_FRAMES, SAMPLES_PER_FRAME, STYLE_LEN};
pub use speech::{Speech, Word};
pub use synthesizer::{Audio, Chunk, Precision, Synthesizer, MAX_THREADS};
pub use tts::{BokbokTts, Builder, Stream, Utterance, SPEEDS};
pub use voices::{Voice, Voices};
