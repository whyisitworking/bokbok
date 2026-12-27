//! What the vocoder shapes into speech: a sum of harmonics where there is a pitch, and noise.
use super::sampling::Random;
use crate::error::Result;
use crate::runtime::Runtime;
use crate::weights::{View, Weights};
use std::f32::consts::PI;

pub(super) const RATE: usize = 24_000;
/// Samples of a frame.
pub(super) const FRAME: usize = 480;
const HARMONICS: usize = 9;
/// Pitches up to this many Hz count as none.
pub(super) const VOICED: f32 = 10.0;
/// Of each harmonic.
const LOUDNESS: f32 = 0.1;
/// Of the noise, with a pitch and without.
const NOISE: [f32; 2] = [0.003, LOUDNESS / 3.0];

pub(super) struct Excitation {
    /// How the harmonics are mixed.
    weights: View<f32>,
    bias: f32,
}

impl Excitation {
    pub fn new(weights: &Weights) -> Result<Self> {
        const NAME: &str = "voc.m_source.l_linear";
        let bias = weights.f32(&format!("{NAME}.bias"), 1)?[0];
        Ok(Self { weights: weights.f32(&format!("{NAME}.weight"), HARMONICS)?, bias })
    }

    /// [`FRAME`] samples for every frame of the pitch.
    pub fn run(&self, rt: &mut Runtime, pitch: &[f32], random: &mut Random) -> Vec<f32> {
        let mut phases = std::array::from_fn(|_| (random.uniform() * 2.0 - 1.0) * PI);
        phases[0] = 0.0;
        let mut noise = vec![0.0; pitch.len() * FRAME];
        random.normal(&mut noise);
        self.merge(&mut noise);
        self.with(rt, pitch, &phases, noise)
    }

    /// Without a pitch, for these normal numbers, one for each sample.
    #[cfg(any(test, vulkan))]
    pub fn of_noise(&self, rt: &mut Runtime, mut noise: Vec<f32>) -> Vec<f32> {
        self.merge(&mut noise);
        let pitch = vec![0.0; noise.len() / FRAME];
        self.with(rt, &pitch, &[0.0; HARMONICS], noise)
    }

    /// The original has noise for every harmonic. A sum of normal numbers is one normal number.
    fn merge(&self, noise: &mut [f32]) {
        let loudness = self.weights.iter().map(|w| w * w).sum::<f32>().sqrt();
        noise.iter_mut().for_each(|x| *x *= loudness);
    }

    /// With the phase of each harmonic and the sum of their noise. Becomes the signal in place.
    fn with(&self, rt: &mut Runtime, pitch: &[f32], phases: &[f32; HARMONICS], mut noise: Vec<f32>) -> Vec<f32> {
        assert_eq!(noise.len(), pitch.len() * FRAME);
        // Turns of each harmonic in a sample, and those before each frame.
        let step = |pitch: f32, h: usize| f64::from(pitch * (h + 1) as f32 / RATE as f32);
        let mut turns = [0.0; HARMONICS];
        let mut frames: Vec<_> = noise
            .chunks_mut(FRAME)
            .zip(pitch)
            .map(|(samples, &pitch)| {
                let before = turns;
                turns.iter_mut().enumerate().for_each(|(h, turns)| *turns += step(pitch, h) * FRAME as f64);
                (samples, pitch, before)
            })
            .collect();
        rt.pool.for_each_mut(&mut frames, |_, (samples, pitch, before)| {
            let is_voiced = *pitch > VOICED;
            let loudness = if is_voiced { NOISE[0] } else { NOISE[1] };
            for (i, x) in samples.iter_mut().enumerate() {
                let mut sum = self.bias + loudness * *x;
                if is_voiced {
                    for (h, ((weight, phase), before)) in self.weights.iter().zip(phases).zip(&*before).enumerate() {
                        // Rounded where the original rounds, or a high harmonic would drift away from its phase.
                        let turn = (before + step(*pitch, h) * (i + 1) as f64) as f32 % 1.0;
                        sum += weight * LOUDNESS * (2.0 * PI * turn + phase).sin();
                    }
                }
                *x = sum.tanh();
            }
        });
        noise
    }
}

#[cfg(test)]
mod tests {
    use super::super::language::tests::{closeness, floats, golden};
    use super::super::tests::model;
    use super::*;

    fn load() -> (Runtime, Excitation, Weights) {
        let weights = Weights::open(model("chatterbox_nano.ktw")).unwrap();
        (Runtime::new(3).unwrap(), Excitation::new(&weights).unwrap(), golden())
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn excitation_matches_pytorch() {
        let (mut rt, excitation, golden) = load();
        for case in ["short", "medium", "voiced"] {
            let saved = |name: &str| floats(&golden, &format!("{case}.{name}"));
            let (phases, nine) = (saved("phases").try_into().unwrap(), saved("harmonic_noise"));
            let samples = nine.len() / HARMONICS;
            let mix = |i| (0..HARMONICS).map(|h| excitation.weights[h] * nine[h * samples + i]).sum();
            let noise: Vec<f32> = (0..samples).map(mix).collect();
            let signal = excitation.with(&mut rt, &saved("pitch"), &phases, noise);
            let closeness = closeness(&saved("excitation"), &signal);
            println!("{case}: {closeness:.1} dB");
            assert!(closeness > 90.0, "{case}: {closeness:.1} dB");
        }
    }

    /// One number that stands for nine.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn merged_noise_is_as_loud_as_nine() {
        let (mut rt, excitation, golden) = load();
        let deviation = |signal: &[f32]| {
            let mean = signal.iter().sum::<f32>() / signal.len() as f32;
            (signal.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / signal.len() as f32).sqrt()
        };
        let signal = excitation.run(&mut rt, &floats(&golden, "medium.pitch"), &mut Random::new(3, 0));
        let ratio = deviation(&signal) / deviation(&floats(&golden, "medium.excitation"));
        assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
    }
}
