//! The short Fourier transforms at both ends of a vocoder: 16 or 20 points, every 4 or 5 samples.
//!
//! At these sizes a table of cosines and sines beats a fast transform.
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use std::f64::consts::PI;

/// Samples or frames per parallel task.
const BLOCK: usize = 8192;

/// Magnitude and phase of a complex number.
pub(crate) fn polar(re: f32, im: f32) -> (f32, f32) {
    (f32::hypot(re, im), f32::atan2(im, re))
}

/// Window and basis functions for transforms of `FFT` points, `HOP` samples apart. `BINS` is `FFT / 2 + 1`, the distinct
/// frequencies of a real signal.
pub(crate) struct Fourier<const FFT: usize, const HOP: usize, const BINS: usize> {
    /// A periodic Hann window.
    window: [f32; FFT],
    cos: [[f32; FFT]; BINS],
    sin: [[f32; FFT]; BINS],
}

impl<const FFT: usize, const HOP: usize, const BINS: usize> Fourier<FFT, HOP, BINS> {
    pub fn new() -> Self {
        const { assert!(BINS == FFT / 2 + 1) };
        let angle = |k: usize, n: usize| 2.0 * PI * k as f64 * n as f64 / FFT as f64;
        let table = |f: fn(f64) -> f64| std::array::from_fn(|k| std::array::from_fn(|n| f(angle(k, n)) as f32));
        Self {
            window: std::array::from_fn(|n| 0.5 - 0.5 * angle(1, n).cos() as f32),
            cos: table(f64::cos),
            sin: table(f64::sin),
        }
    }

    /// The transforms centred on every `HOP`th sample. `encode` turns the real and the imaginary part of a value into what
    /// stands in the first and the last `BINS` rows, such as [`polar`].
    pub fn analyze(&self, rt: &mut Runtime, signal: &[f32], encode: impl Fn(f32, f32) -> (f32, f32) + Sync) -> Tensor {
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
                    (rows[k][t], rows[BINS + k][t]) = encode(re, im);
                }
            }
        });
        spectrum
    }

    /// The waveform with the given transforms. `decode` turns what stands in the first and the last `BINS` rows into the real
    /// and the imaginary part. Overlapping windows are averaged, and half a window is cut off at each end.
    pub fn synthesize(
        &self,
        rt: &mut Runtime,
        spectrum: &Tensor,
        decode: impl Fn(f32, f32) -> (f32, f32) + Sync,
    ) -> Vec<f32> {
        let last_frame = spectrum.len() - 1;
        let mut wav = vec![0.0; HOP * last_frame];
        let mut blocks: Vec<_> = wav.chunks_mut(BLOCK).collect();
        rt.pool.for_each_mut(&mut blocks, |block, out| {
            // Positions before trimming.
            let start = block * BLOCK + FFT / 2;
            // Frames that reach into this block; neighbouring blocks compute a few of them again.
            let first = (start + HOP).saturating_sub(FFT) / HOP;
            let last = ((start + out.len() - 1) / HOP).min(last_frame);
            let frames: Vec<[f32; FFT]> = (first..=last).map(|t| self.frame(spectrum, t, &decode)).collect();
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
    fn frame(&self, spectrum: &Tensor, t: usize, decode: impl Fn(f32, f32) -> (f32, f32)) -> [f32; FFT] {
        let bins: [(f32, f32); BINS] = std::array::from_fn(|k| decode(spectrum.row(k)[t], spectrum.row(BINS + k)[t]));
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
