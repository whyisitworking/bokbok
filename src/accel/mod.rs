//! Running the heaviest parts of the network somewhere other than the CPU: the [`VocoderCore`], and in
//! [`Precision::Fastest`](crate::Precision::Fastest) the layers of the [`Bert`].
//!
//! Everything around them stays on the CPU: the rest of the text and prosody networks, the LSTMs, the excitation
//! signal, which needs double precision, and the Fourier transforms. That leaves one round trip per utterance for
//! each: about 0.4 MB each way for every second of speech, and up to 1 MB in and 1.5 MB out for the text.
#[cfg(gpu)]
mod common;
#[cfg(gpu)]
mod job;
#[cfg(metal)]
pub(crate) mod metal;
mod offload;
mod self_test;
#[cfg(vulkan)]
pub(crate) mod vulkan;

use crate::error::{Error, Result};
use crate::model::{Bert, CoreInputs, VocoderCore};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
pub(crate) use offload::Offload;

#[cfg(metal)]
type GpuBackend = job::GpuBackend<metal::MetalVocoder>;
#[cfg(vulkan)]
type GpuBackend = job::GpuBackend<vulkan::VulkanVocoder>;

/// Bytes of memory that the GPU's buffers have, in the whole process.
#[cfg(all(feature = "probes", feature = "chatterbox"))]
#[doc(hidden)]
pub fn allocated_bytes() -> usize {
    #[cfg(vulkan)]
    return vulkan::device::ALLOCATED.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(vulkan))]
    0
}

/// What computes the heaviest parts of the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Accelerator {
    /// Nothing but the CPU.
    #[default]
    Cpu,
    /// The GPU, through Vulkan or, on Apple devices, Metal. Needs the crate feature `vulkan` or `metal`.
    Gpu,
}

impl std::str::FromStr for Accelerator {
    type Err = Error;

    /// Parses `cpu` or `gpu`.
    fn from_str(name: &str) -> Result<Self> {
        match name {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            _ => Err(Error::new(format!("unknown accelerator {name:?}: use cpu or gpu"))),
        }
    }
}

/// An implementation of [`VocoderCore`] on other hardware, with its own copy of the weights.
///
/// One text and one vocoder run may be under way at once, started and finished in any order.
pub(crate) trait Backend: Send {
    /// Whether the hardware can take on inputs of this length. If not, the CPU does this text only.
    fn fits(&self, _inputs: &CoreInputs) -> bool {
        true
    }

    /// Starts to compute what the core's own `run` does, up to rounding. `core` is the one the backend was made
    /// from. Forgets an earlier start that was not finished.
    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()>;

    /// Waits for what was started, and returns it.
    fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor>;

    /// The same hardware for the text model, if it can do that too.
    fn text(&mut self) -> Option<&mut dyn TextBackend> {
        None
    }

    /// Bytes of working memory held, not counting the weights.
    fn working_bytes(&self) -> usize;

    /// Returns working memory to the system.
    fn trim(&mut self);
}

/// A [`Backend`] that can run the layers of a [`Bert`] too.
pub(crate) trait TextBackend {
    /// Prepares to run this text model, or none any more. The latter fails only if the hardware has stopped working.
    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()>;

    /// Whether the text model should run here for a text of this length. Never without [`TextBackend::set_text`].
    fn takes_text(&self, tokens: usize) -> bool;

    /// Starts to compute what [`Bert::layers`] does for `x`, up to rounding, with the model given to
    /// [`TextBackend::set_text`]. Forgets an earlier start that was not finished.
    fn start_text(&mut self, rt: &mut Runtime, x: &Tensor) -> Result<()>;

    /// Waits for the text that was started, and returns the result.
    fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor>;
}

/// Prepares the GPU to run `core`, and makes sure that it does so correctly.
fn open_gpu(core: &VocoderCore) -> Result<Box<dyn Backend>> {
    let mut backend = new_gpu(core)?;
    self_test::sound(&mut *backend, core)?;
    Ok(backend)
}

#[cfg(gpu)]
fn new_gpu(core: &VocoderCore) -> Result<Box<dyn Backend>> {
    Ok(Box::new(GpuBackend::new(core)?))
}

#[cfg(not(gpu))]
fn new_gpu(_: &VocoderCore) -> Result<Box<dyn Backend>> {
    Err(Error::new("this library was built without GPU support (crate feature `vulkan`, or `metal` for Apple devices)"))
}

/// Prepares a backend for the text model, and makes sure that it runs that correctly. If this fails, the backend must
/// not be given any texts.
fn open_text(backend: &mut dyn TextBackend, bert: &Bert) -> Result<()> {
    backend.set_text(Some(bert))?;
    self_test::text(backend, bert)
}

#[cfg(test)]
pub(crate) mod tests;
