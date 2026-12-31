//! The four spectrograms that the networks take.
use crate::error::Result;
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::{View, Weights};
use std::f64::consts::PI;

type Complex = [f64; 2];

/// Strength of each band every few samples.
struct Spectrogram {
    /// How much each frequency counts in each band, `[band][frequency]`.
    filters: View<f32>,
    bands: usize,
    /// Points of the Fourier transform.
    points: usize,
    /// Samples from one step to the next.
    hop: usize,
    /// At most as long as the transform.
    window: Vec<f64>,
    /// `exp(-2 pi i k / points)`
    turns: Vec<Complex>,
}

pub(super) struct Spectrograms {
    clip: Spectrogram,
    tokens: Spectrogram,
    speaker: Spectrogram,
    voice: Spectrogram,
}

impl Spectrograms {
    pub fn new(weights: &Weights) -> Result<Self> {
        let new = |name: &str, bands: usize, points: usize, hop: usize, window: Vec<f64>| -> Result<_> {
            let filters = weights.f32(name, bands * (points / 2 + 1))?;
            let turn = |k: usize| {
                let (sin, cos) = (-2.0 * PI * k as f64 / points as f64).sin_cos();
                [cos, sin]
            };
            Ok(Spectrogram { filters, bands, points, hop, window, turns: (0..points).map(turn).collect() })
        };
        let hann =
            |len: usize, period: usize| (0..len).map(move |n| 0.5 - 0.5 * (2.0 * PI * n as f64 / period as f64).cos());
        Ok(Self {
            clip: new("mel.clip", 80, 1920, 480, hann(1920, 1920).collect())?,
            tokens: new("mel.s3", 128, 400, 160, hann(400, 400).collect())?,
            speaker: new("mel.campplus", 80, 512, 160, hann(400, 399).map(|x| x.powf(0.85)).collect())?,
            voice: new("mel.ve", 40, 400, 160, hann(400, 400).collect())?,
        })
    }

    /// What the sound part keeps of the clip, from 24 kHz: 50 steps a second.
    pub fn clip(&self, rt: &mut Runtime, x: &[f32]) -> Tensor {
        let magnitude = |power: f64| (power + 1e-9).sqrt();
        let mut y = self.clip.run(rt, &mirrored(x, 720), x.len() / 480, |_| {}, magnitude);
        y.rows_mut().flatten().for_each(|x| *x = x.max(1e-5).ln());
        y
    }

    /// For the speech tokens, from 16 kHz: 100 steps a second.
    pub fn tokens(&self, rt: &mut Runtime, x: &[f32]) -> Tensor {
        let mut y = self.tokens.run(rt, &mirrored(x, 200), x.len() / 160, |_| {}, |power| power);
        y.rows_mut().flatten().for_each(|x| *x = x.max(1e-10).log10());
        let least = y.rows().flatten().copied().fold(f32::MIN, f32::max) - 8.0;
        y.rows_mut().flatten().for_each(|x| *x = (x.max(least) + 4.0) / 4.0);
        y
    }

    /// For the sound part's speaker, from 16 kHz: 100 steps a second, as Kaldi computes them.
    pub fn speaker(&self, rt: &mut Runtime, x: &[f32]) -> Tensor {
        let frames = (x.len() - 400) / 160 + 1;
        // Without its mean, and with high sounds stronger.
        let prepare = |x: &mut [f64]| {
            let mean = x.iter().sum::<f64>() / x.len() as f64;
            x.iter_mut().for_each(|x| *x -= mean);
            (1..x.len()).rev().for_each(|i| x[i] -= 0.97 * x[i - 1]);
            x[0] -= 0.97 * x[0];
        };
        let mut y = self.speaker.run(rt, x, frames, prepare, |power| power);
        for row in y.rows_mut() {
            row.iter_mut().for_each(|x| *x = x.max(f32::EPSILON).ln());
            let mean = row.iter().map(|x| f64::from(*x)).sum::<f64>() / row.len() as f64;
            row.iter_mut().for_each(|x| *x -= mean as f32);
        }
        y
    }

    /// For the language part's speaker, from 16 kHz: 100 steps a second.
    pub fn voice(&self, rt: &mut Runtime, x: &[f32]) -> Tensor {
        self.voice.run(rt, &mirrored(x, 200), x.len() / 160 + 1, |_| {}, |power| power)
    }
}

impl Spectrogram {
    /// `[band][frame]`. `prepare` changes the samples of a frame before the window, and `level` the power of a frequency.
    fn run(
        &self,
        rt: &mut Runtime,
        x: &[f32],
        frames: usize,
        prepare: impl Fn(&mut [f64]) + Sync,
        level: impl Fn(f64) -> f64 + Sync,
    ) -> Tensor {
        let mut columns = vec![0.0f32; frames * self.bands];
        let mut each: Vec<_> = columns.chunks_exact_mut(self.bands).collect();
        rt.pool.for_each_mut(&mut each, |frame, column| {
            let mut samples: Vec<f64> =
                x[frame * self.hop..][..self.window.len()].iter().map(|x| f64::from(*x)).collect();
            prepare(&mut samples);
            let mut signal: Vec<Complex> = samples.iter().zip(&self.window).map(|(x, w)| [x * w, 0.0]).collect();
            signal.resize(self.points, [0.0; 2]);
            let mut spectrum = vec![[0.0; 2]; self.points];
            transform(&signal, 1, &mut spectrum, &self.turns);
            let levels: Vec<f64> =
                spectrum[..=self.points / 2].iter().map(|[re, im]| level(re * re + im * im)).collect();
            for (band, filter) in column.iter_mut().zip(self.filters.chunks_exact(levels.len())) {
                *band = filter.iter().zip(&levels).map(|(w, x)| f64::from(*w) * x).sum::<f64>() as f32;
            }
        });
        Tensor::from_rows(&rt.scratch, self.bands, frames, |band, row| {
            row.iter_mut().zip(columns[band..].iter().step_by(self.bands)).for_each(|(y, x)| *y = *x);
        })
    }
}

/// `x` with `side` more samples at both ends, which mirror those inside.
fn mirrored(x: &[f32], side: usize) -> Vec<f32> {
    let (before, after) = (x[1..=side].iter().rev(), x[x.len() - 1 - side..x.len() - 1].iter().rev());
    before.chain(x).chain(after).copied().collect()
}

/// The Fourier transform of every `stride`th element of `x`, for lengths whose prime factors are 2, 3 and 5.
fn transform(x: &[Complex], stride: usize, y: &mut [Complex], turns: &[Complex]) {
    let len = y.len();
    let Some(parts) = [2, 3, 5].into_iter().find(|prime| len.is_multiple_of(*prime)) else {
        assert_eq!(len, 1, "another prime factor");
        y[0] = x[0];
        return;
    };
    let part = len / parts;
    y.chunks_exact_mut(part).enumerate().for_each(|(r, y)| transform(&x[r * stride..], stride * parts, y, turns));
    for k in 0..part {
        let of: [Complex; 5] = std::array::from_fn(|r| if r < parts { y[r * part + k] } else { [0.0; 2] });
        for q in 0..parts {
            let at = q * part + k;
            let turned = of[..parts].iter().enumerate().map(|(r, [re, im])| {
                let [cos, sin] = turns[r * at * stride % turns.len()];
                [re * cos - im * sin, re * sin + im * cos]
            });
            y[at] = turned.fold([0.0; 2], |sum, x| [sum[0] + x[0], sum[1] + x[1]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_as_defined() {
        for len in [400, 512, 1920] {
            let x: Vec<Complex> = (0..len).map(|n| [(n * n % 17) as f64 - 8.0, (n * 7 % 5) as f64]).collect();
            let turn = |k: usize| (-2.0 * PI * k as f64 / len as f64).sin_cos();
            let turns: Vec<Complex> = (0..len).map(|k| [turn(k).1, turn(k).0]).collect();
            let mut y = vec![[0.0; 2]; len];
            transform(&x, 1, &mut y, &turns);
            for k in [0, 1, 7, len / 2, len - 1] {
                let terms = x.iter().enumerate().map(|(n, [re, im])| {
                    let [cos, sin] = turns[n * k % len];
                    [re * cos - im * sin, re * sin + im * cos]
                });
                let sum = terms.fold([0.0; 2], |sum, x| [sum[0] + x[0], sum[1] + x[1]]);
                assert!((y[k][0] - sum[0]).abs() < 1e-8 && (y[k][1] - sum[1]).abs() < 1e-8, "{len}: {k}");
            }
        }
    }

    #[test]
    fn both_ends_are_mirrored() {
        assert_eq!(mirrored(&[1.0, 2.0, 3.0, 4.0], 2), [3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
    }
}
