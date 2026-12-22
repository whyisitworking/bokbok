//! Running the heaviest part of the network, the [`VocoderCore`], somewhere other than the CPU.
//!
//! Everything around it stays on the CPU: the text and prosody networks, the LSTMs, the excitation signal, which
//! needs double precision, and the Fourier transforms. That leaves one round trip per utterance, of about 0.4 MB
//! each way for every second of speech.
#[cfg(feature = "vulkan")]
mod vulkan;

use crate::error::{Error, Result};
use crate::model::{CoreInputs, Runtime, VocoderCore};
use crate::tensor::Tensor;

/// What computes the bulk of the vocoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Accelerator {
    /// Nothing but the CPU.
    #[default]
    Cpu,
    /// The GPU, through Vulkan. Needs the crate feature `vulkan`.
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
pub(crate) trait CoreBackend: Send {
    /// Whether the hardware can take on inputs of this length. If not, the CPU does this text only.
    fn fits(&self, _inputs: &CoreInputs) -> bool {
        true
    }

    /// Starts to compute what the core's own `run` does, up to rounding. `core` is the one the backend was made
    /// from. Forgets an earlier start that was not finished.
    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()>;

    /// Waits for what was started, and returns it.
    fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor>;

    /// Bytes of working memory held, not counting the weights.
    fn working_bytes(&self) -> usize;

    /// Returns working memory to the system.
    fn trim(&mut self);
}

/// Prepares `core` to run on `accelerator`, and makes sure that it does so correctly. `None` stands for the CPU.
pub(crate) fn open(accelerator: Accelerator, core: &VocoderCore) -> Result<Option<Box<dyn CoreBackend>>> {
    match accelerator {
        Accelerator::Cpu => Ok(None),
        #[cfg(feature = "vulkan")]
        Accelerator::Gpu => {
            let mut backend = vulkan::VulkanCore::new(core)?;
            self_test(&mut backend, core)?;
            Ok(Some(Box::new(backend)))
        }
        #[cfg(not(feature = "vulkan"))]
        Accelerator::Gpu => {
            let _ = core;
            Err(Error::new("this library was built without GPU support (crate feature `vulkan`)"))
        }
    }
}

/// Compares a backend with the CPU on a tenth of a second of made-up speech. There are more kinds of GPUs and
/// drivers than anyone can try, and some have bugs; better slow than noise.
#[cfg(any(feature = "vulkan", test))]
fn self_test(backend: &mut dyn CoreBackend, core: &VocoderCore) -> Result<()> {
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
#[cfg(any(feature = "vulkan", test))]
fn made_up_inputs(rt: &Runtime, core: &VocoderCore, frames: usize, seed: u32) -> CoreInputs {
    use crate::model::BINS;
    let mut state = seed;
    let mut random = move || {
        // The constants of Numerical Recipes. The upper bits are random enough.
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    let channels = core.stages[0].upsample.phases[0].singles().in_channels;
    let features =
        Tensor::from_rows(&rt.scratch, channels, 2 * frames, |_, row| row.iter_mut().for_each(|x| *x = random()));
    let excitation = Tensor::from_rows(&rt.scratch, 2 * BINS, 120 * frames + 1, |c, row| {
        // Magnitudes, then phases.
        row.iter_mut().for_each(|x| *x = if c < BINS { random().abs() } else { 3.0 * random() });
    });
    CoreInputs::new(rt, features, excitation)
}

/// In dB. Not a number if either is not finite.
#[cfg(any(feature = "vulkan", test))]
fn signal_to_noise(expected: &Tensor, found: &Tensor) -> f64 {
    let (mut signal, mut noise) = (0.0, f64::MIN_POSITIVE);
    for (&x, &y) in expected.rows().flatten().zip(found.rows().flatten()) {
        signal += f64::from(x).powi(2);
        noise += (f64::from(x) - f64::from(y)).powi(2);
    }
    10.0 * (signal / noise).log10()
}

#[cfg(test)]
mod tests;
