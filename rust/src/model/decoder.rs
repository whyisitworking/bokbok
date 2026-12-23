//! `Decoder`: merges text features, pitch and energy into the generator's input.
use super::layers::{ConvLayer, Loader, ResidualBlock};
use super::{Config, Runtime};
use crate::error::Result;
use crate::kernels::Conv;
use crate::tensor::{Tensor, PAD};
use crate::weights::View;

/// Channels of the text features that every decoding block sees again.
const TEXT_CHANNELS: usize = 64;

pub(super) struct Decoder {
    pitch: Downsample,
    energy: Downsample,
    encode: ResidualBlock,
    text: ConvLayer,
    /// The last one doubles the time axis.
    decode: Vec<ResidualBlock>,
}

/// `Conv1d(1, 1, kernel 3, stride 2, padding 1)`
struct Downsample {
    weights: View<f32>,
    bias: f32,
}

impl Decoder {
    pub fn load(loader: &Loader, config: &Config) -> Result<Self> {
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

    /// `pitch` and `energy` have two values per frame.
    pub fn run(&self, rt: &mut Runtime, text: Tensor, pitch: &[f32], energy: &[f32], style: &[f32]) -> Tensor {
        let contours = [self.pitch.run(rt, pitch), self.energy.run(rt, energy)];
        let input = stack(rt, &[&text, &contours[0], &contours[1]]);
        let mut x = self.encode.run(rt, input, style);
        rt.observe("dec_encode", &x);
        let mut residual = Tensor::new(&rt.scratch, TEXT_CHANNELS, text.len());
        Conv::new(self.text.singles()).run(&mut rt.pool, &text, &mut residual);
        drop(text);
        for block in &self.decode {
            let input = stack(rt, &[&x, &residual, &contours[0], &contours[1]]);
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
