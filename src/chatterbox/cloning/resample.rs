//! Another number of samples per second.
use std::f64::consts::PI;

/// As good as the ear can use. The original has soxr do this, whose results differ a little.
pub(super) fn resample(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    // What passes unchanged, as a part of all that the lower of the two rates can hold, and how much of the rest is left.
    const PASSED: f64 = 0.9136;
    const QUIETER: f64 = 120.0; // dB
    let ratio = (to as f64 / from as f64).min(1.0);
    let cutoff = ratio * (1.0 + PASSED) / 2.0;
    // Kaiser's formulas for the length and the shape of the window.
    let reach = (QUIETER - 7.95) / (14.36 * ratio * (1.0 - PASSED));
    let shape = 0.1102 * (QUIETER - 8.7);
    let highest = bessel(shape);
    let window = |d: f64| bessel(shape * (1.0 - (d / reach).powi(2)).max(0.0).sqrt()) / highest;
    convert(x, from, to, reach, |d| cutoff * sinc(cutoff * d) * window(d))
}

/// From 24 to 16 kHz as torchaudio does it, with a short filter.
pub(super) fn resample_clip(x: &[f32]) -> Vec<f32> {
    const CUTOFF: f64 = 0.99 * 2.0 / 3.0;
    const CROSSINGS: f64 = 6.0;
    let window = |t: f64| (t * PI / CROSSINGS / 2.0).cos().powi(2);
    convert(x, 24_000, 16_000, CROSSINGS / CUTOFF, |d| CUTOFF * sinc(CUTOFF * d) * window(CUTOFF * d))
}

/// Every new sample is the sum of the old ones nearer than `reach`, times `filter` of their distance.
fn convert(x: &[f32], from: usize, to: usize, reach: f64, filter: impl Fn(f64) -> f64) -> Vec<f32> {
    let divisor = greatest_common_divisor(from, to);
    let (from, to) = (from / divisor, to / divisor);
    let side = reach.ceil() as usize;
    // New samples lie at `to` different places between two old ones.
    let weight = |place: usize, i: usize| {
        let distance = i as f64 - (side - 1) as f64 - place as f64 / to as f64;
        if distance.abs() < reach {
            filter(distance) as f32
        } else {
            0.0
        }
    };
    let filters: Vec<Vec<f32>> = (0..to).map(|place| (0..2 * side).map(|i| weight(place, i)).collect()).collect();
    let mut padded = vec![0.0; side - 1];
    padded.extend(x);
    padded.resize(padded.len() + side + 1, 0.0);
    let sample = |n: usize| {
        let (at, place) = (n * from / to, n * from % to);
        let terms = padded[at..][..2 * side].iter().zip(&filters[place]);
        terms.map(|(x, w)| f64::from(*x) * f64::from(*w)).sum::<f64>() as f32
    };
    (0..(x.len() * to).div_ceil(from)).map(sample).collect()
}

fn greatest_common_divisor(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        greatest_common_divisor(b, a % b)
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// The modified Bessel function of order zero.
fn bessel(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..60 {
        term *= (x / 2.0 / f64::from(k)).powi(2);
        sum += term;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone stays the same tone, and one that the new rate cannot hold is gone.
    #[test]
    fn tones_survive_or_vanish() {
        for (from, to) in [(44_100, 24_000), (48_000, 24_000), (24_000, 16_000), (16_000, 24_000), (8_000, 24_000)] {
            let tone = |rate: usize, len: usize, pitch: f64| -> Vec<f32> {
                (0..len).map(|n| (2.0 * PI * pitch * n as f64 / rate as f64).sin() as f32).collect()
            };
            let lower = from.min(to) as f64;
            let kept = resample(&tone(from, from, 0.44 * lower), from, to);
            assert_eq!(kept.len(), to);
            let expected = tone(to, to, 0.44 * lower);
            let middle = to / 4..to / 2;
            let error = middle.clone().map(|n| (kept[n] - expected[n]).abs()).fold(0.0, f32::max);
            assert!(error < 1e-5, "{from} to {to}: {error}");
            if from > to {
                let gone = resample(&tone(from, from, 0.51 * lower), from, to);
                let rest = middle.map(|n| gone[n].abs()).fold(0.0, f32::max);
                assert!(rest < 1e-5, "{from} to {to}: {rest}");
            }
        }
    }

    #[test]
    fn lengths_are_rounded_up() {
        assert_eq!(resample(&[0.5; 100], 24_000, 24_000), [0.5; 100]);
        assert_eq!(resample(&[0.5; 100], 24_000, 16_000).len(), 67);
        assert_eq!(resample_clip(&[0.5; 100]).len(), 67);
    }
}
