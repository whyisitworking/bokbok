//! The short Fourier transforms at both ends of the generator: 20 points, every 5 samples.
//!
//! At this size a table of cosines and sines beats a fast transform.
use super::Runtime;
use crate::tensor::Tensor;
use std::f64::consts::PI;

/// Points per transform.
pub(super) const FFT: usize = 20;
/// Samples between transforms.
pub(super) const HOP: usize = 5;
/// Distinct frequencies of a real signal.
pub(crate) const BINS: usize = FFT / 2 + 1;

/// Samples or frames per parallel task.
const BLOCK: usize = 8192;

/// How the network encodes magnitudes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Magnitude {
    /// `exp(x)`
    Exp,
    /// `ln(1 + exp(x))`, in mini.
    Softplus,
}

impl Magnitude {
    fn decode(self, x: f32) -> f32 {
        match self {
            Self::Exp => x.exp(),
            // Beyond this, PyTorch takes the function for the identity, before the exponential overflows.
            Self::Softplus if x > 20.0 => x,
            Self::Softplus => x.exp().ln_1p(),
        }
    }
}

/// Window and basis functions.
pub(super) struct Fourier {
    /// A periodic Hann window.
    window: [f32; FFT],
    cos: [[f32; FFT]; BINS],
    sin: [[f32; FFT]; BINS],
    magnitude: Magnitude,
}

impl Fourier {
    pub fn new(magnitude: Magnitude) -> Self {
        let angle = |k: usize, n: usize| 2.0 * PI * k as f64 * n as f64 / FFT as f64;
        let table = |f: fn(f64) -> f64| std::array::from_fn(|k| std::array::from_fn(|n| f(angle(k, n)) as f32));
        Self {
            window: std::array::from_fn(|n| 0.5 - 0.5 * angle(1, n).cos() as f32),
            cos: table(f64::cos),
            sin: table(f64::sin),
            magnitude,
        }
    }

    /// Magnitudes (first [`BINS`] rows) and phases of the transforms centred on every [`HOP`]th sample.
    pub fn analyze(&self, rt: &mut Runtime, signal: &[f32]) -> Tensor {
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, signal.len() / HOP + 1);
        // The signal is mirrored at its ends.
        let sample = |i: usize| {
            let position = i.abs_diff(FFT / 2);
            signal[if position < signal.len() { position } else { 2 * (signal.len() - 1) - position }]
        };
        const FRAMES: usize = BLOCK / 8;
        let mut blocks: Vec<_> = spectrum.column_groups_mut(FRAMES).collect();
        rt.pool.for_each_mut(&mut blocks, |block, columns| {
            let mut rows: Vec<_> = columns.rows_mut().collect();
            for t in 0..rows[0].len() {
                let start = (block * FRAMES + t) * HOP;
                let x: [f32; FFT] = std::array::from_fn(|n| sample(start + n) * self.window[n]);
                for k in 0..BINS {
                    let (mut re, mut im) = (0.0, 0.0);
                    for n in 0..FFT {
                        re += x[n] * self.cos[k][n];
                        im -= x[n] * self.sin[k][n];
                    }
                    if k == 0 || k == BINS - 1 {
                        // Exactly real, so that the phase is 0 or +pi as in the original, never -pi.
                        im = 0.0;
                    }
                    rows[k][t] = f32::hypot(re, im);
                    rows[BINS + k][t] = f32::atan2(im, re);
                }
            }
        });
        spectrum
    }

    /// The waveform whose transforms have the given encoded magnitudes (first [`BINS`] rows) and, as arguments of a
    /// further sine, phases. Overlapping windows are averaged, and half a window is cut off at each end.
    pub fn synthesize(&self, rt: &mut Runtime, spectrum: &Tensor) -> Vec<f32> {
        const TRIM: usize = FFT / 2;
        let last_frame = spectrum.len() - 1;
        let mut wav = vec![0.0; HOP * last_frame];
        let mut blocks: Vec<_> = wav.chunks_mut(BLOCK).collect();
        rt.pool.for_each_mut(&mut blocks, |block, out| {
            // Positions before trimming.
            let start = block * BLOCK + TRIM;
            // Frames that reach into this block; neighbouring blocks compute a few of them again.
            let first = (start + HOP).saturating_sub(FFT) / HOP;
            let last = ((start + out.len() - 1) / HOP).min(last_frame);
            let frames: Vec<[f32; FFT]> = (first..=last).map(|t| self.frame(spectrum, t)).collect();
            for (i, out) in out.iter_mut().enumerate() {
                let position = start + i;
                let (mut sum, mut weight) = (0.0, 0.0);
                for t in (position + HOP).saturating_sub(FFT) / HOP..=(position / HOP).min(last_frame) {
                    let n = position - t * HOP;
                    if n < FFT {
                        sum += frames[t - first][n];
                        weight += self.window[n] * self.window[n];
                    }
                }
                *out = sum / weight;
            }
        });
        wav
    }

    /// The windowed inverse transform of frame `t`.
    fn frame(&self, spectrum: &Tensor, t: usize) -> [f32; FFT] {
        let bins: [(f32, f32); BINS] = std::array::from_fn(|k| {
            let magnitude = self.magnitude.decode(spectrum.row(k)[t]);
            let phase = spectrum.row(BINS + k)[t].sin();
            (magnitude * phase.cos(), magnitude * phase.sin())
        });
        std::array::from_fn(|n| {
            let (first, last) = (bins[0].0, bins[BINS - 1].0);
            let ends = first + if n % 2 == 1 { -last } else { last };
            let mut sum = 0.0;
            for (k, (re, im)) in bins.iter().enumerate().take(BINS - 1).skip(1) {
                sum += re * self.cos[k][n] - im * self.sin[k][n];
            }
            (ends + 2.0 * sum) / FFT as f32 * self.window[n]
        })
    }
}
