//! `Decoder`: merges text features, pitch and energy into the generator's input.
use super::layers::{ConvLayer, Loader, ResidualBlock};
use super::{Config, Runtime};
use crate::error::Result;
use crate::kernels::Conv;
use crate::tensor::{Tensor, PAD};
use crate::weights::View;

/// Channels of the text features that every decoding block sees again.
const TEXT_CHANNELS: usize = 64;

pub(crate) struct Decoder {
    pitch: Downsample,
    energy: Downsample,
    pub encode: ResidualBlock,
    text: ConvLayer,
    /// The last one doubles the time axis.
    pub decode: Vec<ResidualBlock>,
}

/// What the residual blocks of a [`Decoder`] work on, at one step per frame.
pub(crate) struct DecoderInputs {
    /// Goes into the first block: the text features, pitch and energy.
    pub front: Tensor,
    /// Joins what each block hands to the next: fewer text features, pitch and energy.
    pub skip: Tensor,
}

#[cfg(any(all(feature = "metal", target_os = "macos"), test))]
impl DecoderInputs {
    pub fn copy(&self, rt: &Runtime) -> Self {
        let copy =
            |x: &Tensor| Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |c, row| row.copy_from_slice(x.row(c)));
        Self { front: copy(&self.front), skip: copy(&self.skip) }
    }
}

/// `Conv1d(1, 1, kernel 3, stride 2, padding 1)`
struct Downsample {
    weights: View<f32>,
    bias: f32,
}

impl Decoder {
    pub(super) fn load(loader: &Loader, config: &Config) -> Result<Self> {
        let (hidden, channels) = (config.hidden, config.vocoder.front_channels);
        let block = |name: &str, inputs, is_last| {
            let outputs = if is_last { config.decoder_channels } else { channels };
            let shape = [inputs, outputs];
            ResidualBlock::load(&loader.scope(name), shape, is_last, config.style, config.vocoder.half_power)
        };
        Ok(Self {
            pitch: Downsample::load(&loader.scope("F0_conv"))?,
            energy: Downsample::load(&loader.scope("N_conv"))?,
            encode: block("encode", hidden + 2, false)?,
            text: loader.conv("asr_res", [TEXT_CHANNELS, hidden, 1])?,
            decode: (0..4)
                .map(|i| block(&format!("decode{i}"), channels + TEXT_CHANNELS + 2, i == 3))
                .collect::<Result<_>>()?,
        })
    }

    /// Everything before the residual blocks. `pitch` and `energy` have two values per frame.
    pub(super) fn prepare(&self, rt: &mut Runtime, text: &Tensor, pitch: &[f32], energy: &[f32]) -> DecoderInputs {
        let contours = [self.pitch.run(rt, pitch), self.energy.run(rt, energy)];
        let mut residual = Tensor::new(&rt.scratch, TEXT_CHANNELS, text.len());
        Conv::new(self.text.singles()).run(&mut rt.pool, text, &mut residual);
        DecoderInputs {
            front: stack(rt, &[text, &contours[0], &contours[1]]),
            skip: stack(rt, &[&residual, &contours[0], &contours[1]]),
        }
    }

    /// The residual blocks. The result has two steps per frame.
    pub fn run(&self, rt: &mut Runtime, inputs: DecoderInputs, style: &[f32]) -> Tensor {
        let DecoderInputs { front, skip } = inputs;
        let mut x = self.encode.run(rt, front, style);
        rt.observe("dec_encode", &x);
        for block in &self.decode {
            let input = stack(rt, &[&x, &skip]);
            drop(x);
            x = block.run(rt, input, style);
        }
        x
    }
}

impl Downsample {
    fn load(loader: &Loader) -> Result<Self> {
        Ok(Self { weights: loader.values("w", 3)?, bias: loader.values("b", 1)?[0] })
    }

    fn run(&self, rt: &Runtime, x: &[f32]) -> Tensor {
        let input = Tensor::from_rows(&rt.scratch, 1, x.len(), |_, row| row.copy_from_slice(x));
        let windows = input.padded_row(0)[PAD - 1..].windows(3).step_by(2);
        Tensor::from_rows(&rt.scratch, 1, x.len() / 2, |_, out| {
            for (out, x) in out.iter_mut().zip(windows.clone()) {
                *out = (self.weights[0] * x[0] + self.weights[1] * x[1] + self.weights[2] * x[2]) + self.bias;
            }
        })
    }
}

/// Concatenates along the channels.
fn stack(rt: &Runtime, parts: &[&Tensor]) -> Tensor {
    let channels = parts.iter().map(|part| part.channels()).sum();
    let mut all = Tensor::new(&rt.scratch, channels, parts[0].len());
    let mut first = 0;
    for part in parts {
        all.copy_rows(first, part);
        first += part.channels();
    }
    all
}
