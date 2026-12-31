//! How loud a recording is, by ITU-R BS.1770-4.
use std::f64::consts::{FRAC_1_SQRT_2, PI};

const RATE: f64 = 24_000.0;
/// Seconds of a block, which begin every tenth of a second.
const BLOCK: f64 = 0.4;

/// In LUFS, of at least [`BLOCK`] seconds at 24 kHz. Nothing if they are silent.
pub(super) fn loudness(x: &[f32]) -> Option<f64> {
    let heard: Vec<f64> = high_pass().run(high_shelf().run(x.iter().map(|x| f64::from(*x)))).collect();
    let blocks = ((x.len() as f64 / RATE - BLOCK) / (BLOCK * 0.25)).round_ties_even() as usize + 1;
    let power = |block: usize| {
        let edge = |blocks: f64| ((BLOCK * (block as f64 * 0.25 + blocks) * RATE) as usize).min(heard.len());
        heard[edge(0.0)..edge(1.0)].iter().map(|x| x * x).sum::<f64>() / (BLOCK * RATE)
    };
    let powers: Vec<f64> = (0..blocks).map(power).collect();
    let mean = |least: f64| {
        let loud: Vec<f64> = powers.iter().copied().filter(|power| level(*power) > least).collect();
        (!loud.is_empty()).then(|| loud.iter().sum::<f64>() / loud.len() as f64)
    };
    const SILENT: f64 = -70.0;
    let relative = level(mean(SILENT)?) - 10.0;
    mean(relative.max(SILENT)).map(level)
}

fn level(power: f64) -> f64 {
    -0.691 + 10.0 * power.log10()
}

/// A filter whose next output depends on the last two inputs and outputs.
struct Biquad {
    inputs: [f64; 3],
    outputs: [f64; 2],
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        Self { inputs: b.map(|b| b / a[0]), outputs: [a[1] / a[0], a[2] / a[0]] }
    }

    fn run(self, x: impl Iterator<Item = f64>) -> impl Iterator<Item = f64> {
        let mut state = [0.0; 2];
        x.map(move |x| {
            let y = self.inputs[0] * x + state[0];
            state = [self.inputs[1] * x - self.outputs[0] * y + state[1], self.inputs[2] * x - self.outputs[1] * y];
            y
        })
    }
}

/// The head makes high sounds louder.
fn high_shelf() -> Biquad {
    let a = 10f64.powf(4.0 / 40.0);
    let (sin, cos) = (2.0 * PI * 1500.0 / RATE).sin_cos();
    let slope = 2.0 * a.sqrt() * sin / (2.0 * FRAC_1_SQRT_2);
    let (sum, difference) = (a + 1.0, a - 1.0);
    Biquad::new(
        [
            a * (sum + difference * cos + slope),
            -2.0 * a * (difference + sum * cos),
            a * (sum + difference * cos - slope),
        ],
        [sum - difference * cos + slope, 2.0 * (difference - sum * cos), sum - difference * cos - slope],
    )
}

/// Very low ones are hardly heard.
fn high_pass() -> Biquad {
    let (sin, cos) = (2.0 * PI * 38.0 / RATE).sin_cos();
    let half = (1.0 + cos) / 2.0;
    Biquad::new([half, -2.0 * half, half], [1.0 + sin, -2.0 * cos, 1.0 - sin])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard's test tone, for which the original's pyloudnorm says -3.0634 LUFS at 24 kHz. The standard says -3.01.
    #[test]
    fn a_full_tone_is_as_loud_as_the_original_says() {
        let tone = |loud: f64| -> Vec<f32> {
            (0..48_000).map(|n| (loud * (2.0 * PI * 997.0 * f64::from(n) / RATE).sin()) as f32).collect()
        };
        assert!((loudness(&tone(1.0)).unwrap() + 3.0634).abs() < 1e-3);
        assert!((loudness(&tone(0.1)).unwrap() + 23.0634).abs() < 1e-3);
        assert_eq!(loudness(&tone(1e-5)), None);
        assert_eq!(loudness(&[0.0; 48_000]), None);
    }
}
