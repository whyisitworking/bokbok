//! Running the heaviest parts of the network somewhere other than the CPU: the [`VocoderCore`], and in
//! [`Precision::Fastest`](crate::Precision::Fastest) the layers of the [`Bert`].
//!
//! Everything around them stays on the CPU: the rest of the text and prosody networks, the LSTMs, the excitation
//! signal, which needs double precision, and the Fourier transforms. That leaves one round trip per utterance for
//! each: about 0.4 MB each way for every second of speech, and up to 1 MB in and 1.5 MB out for the text.
#[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos")))]
mod common;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
// Metal goes first where there is both.
#[cfg(all(feature = "vulkan", not(all(feature = "metal", target_os = "macos"))))]
mod vulkan;

use crate::error::{Error, Result};
use crate::model::{Bert, CoreInputs, Runtime, VocoderCore};
use crate::tensor::Tensor;

/// What computes the heaviest parts of the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Accelerator {
    /// Nothing but the CPU.
    #[default]
    Cpu,
    /// The GPU, through Vulkan or, on a Mac, Metal. Needs the crate feature `vulkan` or `metal`.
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

/// An implementation of [`VocoderCore`], and perhaps of [`Bert`], on other hardware, with its own copy of the weights.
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

    /// Prepares to run the text model too, or no longer. The latter fails only if the hardware has stopped working.
    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        crate::check!(bert.is_none(), "no text model on this accelerator");
        Ok(())
    }

    /// Whether the text model should run here for a text of this length. Never without [`Backend::set_text`].
    fn takes_text(&self, _tokens: usize) -> bool {
        false
    }

    /// Starts to compute what [`Bert::layers`] does for `x`, up to rounding. `bert` is the one given to
    /// [`Backend::set_text`]. Forgets an earlier start that was not finished.
    fn start_text(&mut self, _rt: &mut Runtime, _bert: &Bert, _x: &Tensor) -> Result<()> {
        Err(Error::new("no text model on this accelerator"))
    }

    /// Waits for the text that was started, and returns the result.
    fn finish_text(&mut self, _rt: &mut Runtime) -> Result<Tensor> {
        Err(Error::new("no text model on this accelerator"))
    }

    /// Bytes of working memory held, not counting the weights.
    fn working_bytes(&self) -> usize;

    /// Returns working memory to the system.
    fn trim(&mut self);
}

/// Prepares `core` to run on `accelerator`, and makes sure that it does so correctly. `None` stands for the CPU.
pub(crate) fn open(accelerator: Accelerator, core: &VocoderCore) -> Result<Option<Box<dyn Backend>>> {
    match accelerator {
        Accelerator::Cpu => Ok(None),
        #[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos")))]
        Accelerator::Gpu => {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            let mut backend = metal::MetalBackend::new(core)?;
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            let mut backend = vulkan::VulkanBackend::new(core)?;
            self_test(&mut backend, core)?;
            Ok(Some(Box::new(backend)))
        }
        #[cfg(not(any(feature = "vulkan", all(feature = "metal", target_os = "macos"))))]
        Accelerator::Gpu => {
            let _ = core;
            Err(Error::new("this library was built without GPU support (crate feature `vulkan`, or `metal` for Macs)"))
        }
    }
}

/// Prepares a backend for the text model, and makes sure that it runs that correctly. If this fails, the backend must
/// not be given any texts.
pub(crate) fn open_text(backend: &mut dyn Backend, bert: &Bert) -> Result<()> {
    backend.set_text(Some(bert))?;
    self_test_text(backend, bert)
}

/// How many tokens to try a text model with. No multiple of anything in the shaders.
const SELF_TEST_TOKENS: usize = 7;

/// Like [`self_test`], on a few tokens.
fn self_test_text(backend: &mut dyn Backend, bert: &Bert) -> Result<()> {
    /// In dB. Working GPUs reach 50 and more.
    const MIN_RATIO: f64 = 35.0;
    let rt = &mut Runtime::new(1)?;
    let tokens: [usize; SELF_TEST_TOKENS] = std::array::from_fn(|i| i % bert.config.vocabulary);
    let x = bert.embed(rt, &tokens);
    backend.start_text(rt, bert, &x)?;
    let found = backend.finish_text(rt)?;
    let ratio = signal_to_noise(&bert.layers(rt, x), &found);
    let correct = ratio >= MIN_RATIO;
    crate::check!(correct, "the GPU computes wrong results for text ({ratio:.0} dB)");
    Ok(())
}

/// Compares a backend with the CPU on a tenth of a second of made-up speech. There are more kinds of GPUs and
/// drivers than anyone can try, and some have bugs; better slow than noise.
#[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos"), test))]
fn self_test(backend: &mut dyn Backend, core: &VocoderCore) -> Result<()> {
    const FRAMES: usize = 4;
    /// In dB. Working GPUs reach 40 and more.
    const MIN_RATIO: f64 = 25.0;
    let rt = &mut Runtime::new(1)?;
    let inputs = made_up_inputs(rt, core, FRAMES, 1);
    let style = vec![0.1; crate::model::STYLE_LEN / 2];
    backend.start(rt, core, &inputs, &style)?;
    let found = backend.finish(rt)?;
    let expected = core.run(rt, inputs, &style);
    let ratio = signal_to_noise(&expected, &found);
    // False for a ratio that is not a number.
    let correct = ratio >= MIN_RATIO;
    crate::check!(correct, "the GPU computes wrong results ({ratio:.0} dB)");
    Ok(())
}

/// Noise with the shape and roughly the size of the real thing.
#[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos"), test))]
fn made_up_inputs(rt: &Runtime, core: &VocoderCore, frames: usize, seed: u32) -> CoreInputs {
    use crate::model::{DecoderInputs, BINS};
    let mut state = seed;
    let mut random = move || {
        // The constants of Numerical Recipes. The upper bits are random enough.
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    let [front, next] = [&core.decoder.encode, &core.decoder.decode[0]].map(|block| block.conv1.singles().in_channels);
    let mut noise = |channels| {
        Tensor::from_rows(&rt.scratch, channels, frames, |_, row| row.iter_mut().for_each(|x| *x = random()))
    };
    let front = noise(front);
    let skip = noise(next - core.decoder.encode.conv2.singles().out_channels);
    let excitation = Tensor::from_rows(&rt.scratch, 2 * BINS, 120 * frames + 1, |c, row| {
        // Magnitudes, then phases.
        row.iter_mut().for_each(|x| *x = if c < BINS { random().abs() } else { 3.0 * random() });
    });
    CoreInputs::new(rt, DecoderInputs { front, skip }, excitation)
}

/// In dB. Not a number if either is not finite.
fn signal_to_noise(expected: &Tensor, found: &Tensor) -> f64 {
    let (mut signal, mut noise) = (0.0, f64::MIN_POSITIVE);
    for (&x, &y) in expected.rows().flatten().zip(found.rows().flatten()) {
        signal += f64::from(x).powi(2);
        noise += (f64::from(x) - f64::from(y)).powi(2);
    }
    10.0 * (signal / noise).log10()
}

#[cfg(test)]
pub(crate) mod tests;
