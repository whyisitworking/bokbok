//! The generator's excitation signal: nine harmonics of the pitch plus a little noise, like the buzz of vocal
//! folds and the breath around it.
use super::layers::Loader;
use crate::check;
use crate::error::Result;
use crate::math;
use crate::runtime::Runtime;
use crate::simd::{map, map_in_place};
use crate::weights::View;
use std::sync::OnceLock;

const HARMONICS: usize = 9;
const SAMPLE_RATE: f32 = 24_000.0;
/// Samples per pitch value.
const UPSAMPLING: usize = 300;
/// Pitch below this, in Hz, means unvoiced.
const VOICED_ABOVE: f32 = 10.0;
const SINE_AMPLITUDE: f32 = 0.1;
const VOICED_NOISE: f32 = 0.003;
const UNVOICED_NOISE: f32 = SINE_AMPLITUDE / 3.0;

/// Samples per parallel task, and per vectorised step within it.
const BLOCK: usize = 8192;
const STEP: usize = 256;

/// Where the signal's noise comes from.
#[derive(Clone, Copy)]
pub(crate) enum Noise<'a> {
    /// Generated; the same seed gives the same noise.
    Seed(u64),
    /// Given by a test: `HARMONICS` normal values for every sample.
    Values(&'a [f32]),
}

pub(super) struct Source {
    weights: View<f32>,
    bias: f32,
}

impl Source {
    pub fn load(loader: &Loader) -> Result<Self> {
        Ok(Self { weights: loader.values("w", HARMONICS)?, bias: loader.values("b", 1)?[0] })
    }

    /// `UPSAMPLING` samples for every value of `pitch`, in Hz.
    pub fn run(&self, rt: &mut Runtime, pitch: &[f32], noise: Noise) -> Result<Vec<f32>> {
        let mut signal = vec![0.0; pitch.len() * UPSAMPLING];
        if let Noise::Values(values) = noise {
            check!(values.len() == signal.len() * HARMONICS, "noise length does not match 600 * sum(durations) * 9");
        }
        let phases: [Vec<f32>; HARMONICS] = std::array::from_fn(|h| phases(pitch, (h + 1) as f32));
        let mut blocks: Vec<_> = signal.chunks_mut(BLOCK).collect();
        rt.pool.for_each_mut(&mut blocks, |block, out| {
            for (step, out) in out.chunks_mut(STEP).enumerate() {
                self.fill(pitch, &phases, noise, block * BLOCK + step * STEP, out);
            }
        });
        Ok(signal)
    }

    /// Computes the samples from `start` on.
    fn fill(&self, pitch: &[f32], phases: &[Vec<f32>; HARMONICS], noise: Noise, start: usize, out: &mut [f32]) {
        let mut sines = [[0.0; STEP]; HARMONICS];
        for (sines, phases) in sines.iter_mut().zip(phases) {
            let mut angles = [0.0; STEP];
            let angles = &mut angles[..out.len()];
            angles.iter_mut().enumerate().for_each(|(i, angle)| *angle = interpolate(phases, start + i));
            map(angles, &mut sines[..out.len()], math::sin_large, f32::sin);
        }
        for (i, out) in out.iter_mut().enumerate() {
            let sample = start + i;
            let voiced = if pitch[sample / UPSAMPLING] > VOICED_ABOVE { 1.0 } else { 0.0 };
            let noise_level = voiced * VOICED_NOISE + (1.0 - voiced) * UNVOICED_NOISE;
            let noise = noise.at(sample);
            let mut sum = 0.0;
            for h in 0..HARMONICS {
                let sine = sines[h][i] * SINE_AMPLITUDE;
                sum += (sine * voiced + noise_level * noise[h]) * self.weights[h];
            }
            *out = sum + self.bias;
        }
        map_in_place(out, math::tanh, f32::tanh);
    }
}

/// The phase of one harmonic at every pitch value, in radians, growing without bound.
fn phases(pitch: &[f32], harmonic: f32) -> Vec<f32> {
    // PyTorch accumulates single-precision cumulative sums in double precision.
    let mut turns = 0.0f64;
    pitch
        .iter()
        .map(|hz| {
            turns += f64::from((hz * harmonic / SAMPLE_RATE).rem_euclid(1.0));
            turns as f32 * 2.0 * std::f32::consts::PI * UPSAMPLING as f32
        })
        .collect()
}

/// `F.interpolate(mode="linear", scale_factor=300)` at one position, with PyTorch's single-precision steps.
#[inline(always)]
fn interpolate(values: &[f32], position: usize) -> f32 {
    const SCALE: f32 = (1.0 / UPSAMPLING as f64) as f32;
    let last = values.len() - 1;
    let x = (SCALE * (position as f32 + 0.5) - 0.5).max(0.0);
    let left = (x as usize).min(last);
    let fraction = (x - left as f32).clamp(0.0, 1.0);
    (1.0 - fraction) * values[left] + fraction * values[(left + 1).min(last)]
}

impl Noise<'_> {
    /// The noise seed for the utterance after this one.
    pub fn next_seed(seed: u64) -> u64 {
        hash(seed.wrapping_add(1))
    }

    #[inline(always)]
    fn at(self, sample: usize) -> [f32; HARMONICS] {
        match self {
            Self::Values(values) => std::array::from_fn(|h| values[sample * HARMONICS + h]),
            Self::Seed(seed) => {
                let table = normal_table();
                // A counter-based generator: tasks can start at any sample. One hash indexes three values.
                let bits: [u64; HARMONICS / 3] =
                    std::array::from_fn(|q| hash(seed ^ hash(sample as u64 * 3 + q as u64)));
                std::array::from_fn(|h| table[(bits[h / 3] >> (16 * (h % 3))) as u16 as usize])
            }
        }
    }
}

/// The finaliser of SplitMix64.
#[inline(always)]
fn hash(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Normally distributed values to draw from. A lookup costs far less than transforming uniform numbers, and at
/// this noise level nobody can hear that values repeat.
fn normal_table() -> &'static [f32; 1 << 16] {
    static TABLE: OnceLock<Box<[f32; 1 << 16]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([0.0; 1 << 16]);
        for (i, pair) in table.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            // The Box-Muller transform.
            const TWO_POW_53: f64 = (1u64 << 53) as f64;
            let bits = hash(0x6b_6974_7465 ^ hash(2 * i as u64));
            let above_zero = ((bits >> 11) + 1) as f64 / TWO_POW_53; // (0, 1]
            let angle = (hash(bits) >> 11) as f64 / TWO_POW_53; // [0, 1)
            let radius = (-2.0 * above_zero.ln()).sqrt();
            let (sin, cos) = (2.0 * std::f64::consts::PI * angle).sin_cos();
            *pair = [(radius * cos) as f32, (radius * sin) as f32];
        }
        table
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_noise_is_standard_normal() {
        let values: Vec<f64> = (0..100_000).flat_map(|i| Noise::Seed(7).at(i)).map(f64::from).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / values.len() as f64;
        assert!(mean.abs() < 0.01 && (variance - 1.0).abs() < 0.01, "mean {mean}, variance {variance}");
    }

    #[test]
    fn interpolation_hits_the_centres_and_holds_the_ends() {
        let values = [1.0, 3.0, 5.0];
        assert_eq!(interpolate(&values, 0), 1.0);
        assert!((interpolate(&values, 450) - 3.0).abs() < 0.01);
        assert_eq!(interpolate(&values, 899), 5.0);
    }
}
