//! `ProsodyPredictor`: the duration of every token, then pitch and energy over the resulting frames.
use super::layers::{ConvLayer, HalfPower, Loader, LstmLayer, ResidualBlock, StyleProjection};
use super::{Config, Prosody, Runtime, MAX_FRAMES};
use crate::check;
use crate::error::Result;
use crate::kernels::{layer_norm, sigmoid, Conv};
use crate::tensor::Tensor;

pub(super) struct ProsodyPredictor {
    encoder: Vec<EncoderLayer>,
    duration_lstm: LstmLayer,
    duration_logits: ConvLayer,
    frame_lstm: LstmLayer,
    pitch: Contour,
    energy: Contour,
}

/// An LSTM whose output is normalised under the control of the style.
struct EncoderLayer {
    lstm: LstmLayer,
    style: StyleProjection,
}

/// Predicts one value for every half frame.
struct Contour {
    blocks: [ResidualBlock; 3],
    projection: ConvLayer,
}

impl ProsodyPredictor {
    pub fn load(loader: &Loader, config: &Config) -> Result<Self> {
        let (hidden, style) = (config.hidden, config.style);
        let layer = |i| {
            Ok(EncoderLayer {
                lstm: loader.lstm(&format!("dur.lstm{i}"), hidden + style, hidden)?,
                style: StyleProjection::load(&loader.scope(&format!("dur.aln{i}")), hidden, style)?,
            })
        };
        Ok(Self {
            encoder: (0..config.layers).map(layer).collect::<Result<_>>()?,
            duration_lstm: loader.lstm("dur.lstm", hidden + style, hidden)?,
            duration_logits: loader.conv("dur.proj", [config.duration_bins, hidden, 1])?,
            frame_lstm: loader.lstm("shared", hidden + style, hidden)?,
            pitch: Contour::load(loader, "F0", config)?,
            energy: Contour::load(loader, "N", config)?,
        })
    }

    /// `features` come from the language model, `text` from the text encoder.
    pub fn run(&self, rt: &mut Runtime, features: Tensor, text: &Tensor, style: &[f32], speed: f32) -> Result<Prosody> {
        let encoded = self.encode(rt, features, style);
        rt.stage_done("duration_encoder");
        rt.observe_transposed("d", &encoded);

        let durations = self.durations(rt, &encoded, speed);
        rt.stage_done("duration_head");
        let frames = durations.iter().map(|&n| n as usize).fold(0, usize::saturating_add);
        check!(frames <= MAX_FRAMES, "utterance too long for one call (split the text into shorter chunks)");

        let per_frame = repeat(rt, &encoded, &durations, frames);
        drop(encoded);
        rt.observe("en", &per_frame);
        let shared = self.frame_lstm.run(rt, &per_frame);
        drop(per_frame);
        rt.stage_done("shared_lstm");
        rt.observe_transposed("shared_lstm", &shared);

        let pitch = self.pitch.run(rt, &shared, style);
        let energy = self.energy.run(rt, &shared, style);
        rt.stage_done("F0_N");
        rt.observe_slice("F0", &pitch, &[1, pitch.len()]);
        rt.observe_slice("N", &energy, &[1, energy.len()]);
        let text = repeat(rt, text, &durations, frames);
        rt.observe("asr", &text);
        Ok(Prosody { durations, frames, text: text.rows().flatten().copied().collect(), pitch, energy })
    }

    /// `DurationEncoder`: every layer sees the style next to its input.
    fn encode(&self, rt: &mut Runtime, features: Tensor, style: &[f32]) -> Tensor {
        let mut x = with_style(rt, &features, style);
        drop(features);
        for layer in &self.encoder {
            let mut y = layer.lstm.run(rt, &x);
            layer_norm(&mut rt.pool, &mut y, None, 1e-5);
            let (gain, offset) = layer.style.gain_and_offset(style);
            for ((row, gain), offset) in y.rows_mut().zip(gain).zip(offset) {
                row.iter_mut().for_each(|y| *y = *y * gain + offset);
            }
            x = with_style(rt, &y, style);
        }
        x
    }

    /// Frames for each token, at least one.
    fn durations(&self, rt: &mut Runtime, encoded: &Tensor, speed: f32) -> Vec<i32> {
        let states = self.duration_lstm.run(rt, encoded);
        rt.observe_transposed("dur_lstm", &states);
        let weights = self.duration_logits.singles();
        let mut logits = Tensor::new(&rt.scratch, weights.out_channels, states.len());
        Conv::new(weights).run(&mut rt.pool, &states, &mut logits);
        rt.observe_transposed("dur_logits", &logits);
        // A token lasts as many frames as the network expects to pass: the sum of its per-frame probabilities.
        let mut expected = vec![0.0; states.len()];
        for row in logits.rows() {
            expected.iter_mut().zip(row).for_each(|(sum, &logit)| *sum += sigmoid(logit));
        }
        expected.iter_mut().for_each(|frames| *frames /= speed);
        rt.observe_slice("dur_raw", &expected, &[expected.len()]);
        expected.iter().map(|frames| (frames.round_ties_even() as i32).max(1)).collect()
    }
}

impl Contour {
    fn load(loader: &Loader, name: &str, config: &Config) -> Result<Self> {
        let hidden = config.hidden;
        let block = |i: usize, channels, upsample| {
            let scope = loader.scope(&format!("{name}{i}"));
            ResidualBlock::load(&scope, channels, upsample, config.style, HalfPower::Divide)
        };
        Ok(Self {
            blocks: [
                block(0, [hidden, hidden], false)?,
                block(1, [hidden, hidden / 2], true)?,
                block(2, [hidden / 2, hidden / 2], false)?,
            ],
            projection: loader.conv(&format!("{name}.proj"), [1, hidden / 2, 1])?,
        })
    }

    fn run(&self, rt: &mut Runtime, shared: &Tensor, style: &[f32]) -> Vec<f32> {
        let mut x = Tensor::new(&rt.scratch, shared.channels(), shared.len());
        x.copy_rows(0, shared);
        for block in &self.blocks {
            x = block.run(rt, x, style);
        }
        let mut y = Tensor::new(&rt.scratch, 1, x.len());
        Conv::new(self.projection.singles()).run(&mut rt.pool, &x, &mut y);
        y.row(0).to_vec()
    }
}

/// `x` with one constant row added per style value.
fn with_style(rt: &Runtime, x: &Tensor, style: &[f32]) -> Tensor {
    let channels = x.channels();
    Tensor::from_rows(&rt.scratch, channels + style.len(), x.len(), |c, row| match c.checked_sub(channels) {
        Some(s) => row.fill(style[s]),
        None => row.copy_from_slice(x.row(c)),
    })
}

/// Holds every token for its duration.
fn repeat(rt: &Runtime, x: &Tensor, durations: &[i32], frames: usize) -> Tensor {
    Tensor::from_rows(&rt.scratch, x.channels(), frames, |c, mut row| {
        for (&x, &duration) in x.row(c).iter().zip(durations) {
            let (held, rest) = row.split_at_mut(duration as usize);
            held.fill(x);
            row = rest;
        }
    })
}
