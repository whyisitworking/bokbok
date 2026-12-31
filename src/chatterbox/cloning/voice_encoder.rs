//! What a voice is like, for the language part: an LSTM listens to overlapping pieces of 1.6 seconds.
use super::super::layers::Layer;
use crate::check;
use crate::error::Result;
use crate::kernels::{lstm_steps, Residual};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::{View, Weights};
use std::ops::Range;

/// Units of a layer, and numbers that describe a voice.
const UNITS: usize = 256;
/// Steps of a piece, and from the start of one to the next.
const PIECE: usize = 160;
const NEXT: usize = 77;
/// The last piece may lack a fifth of its steps, which are zeros then.
const ENOUGH: usize = PIECE * 4 / 5;
/// Pieces at a time, so that a long recording does not need more memory.
const BATCH: usize = 32;

pub(super) struct VoiceEncoder {
    /// For every layer what goes into the gates, and what the step before adds: `[from][gate * unit]`.
    layers: Vec<(Layer, View<f32>)>,
    project: Layer,
}

impl VoiceEncoder {
    pub fn new(weights: &Weights) -> Result<Self> {
        let layer = |i: usize| {
            let input =
                Layer::new(weights, &format!("ve.lstm.{i}.input"), [4 * UNITS, if i == 0 { 40 } else { UNITS }, 1])?;
            Ok((input, weights.f32(&format!("ve.lstm.{i}.recurrent"), 4 * UNITS * UNITS)?))
        };
        let project = Layer::new(weights, "ve.proj", [UNITS, UNITS, 1])?;
        Ok(Self { layers: (0..3).map(layer).collect::<Result<_>>()?, project })
    }

    pub fn run(&self, rt: &mut Runtime, mel: &Tensor) -> Vec<f32> {
        let pieces = pieces(mel.len());
        let mut sum = vec![0.0; UNITS];
        for first in (0..pieces).step_by(BATCH) {
            self.add(rt, mel, first..pieces.min(first + BATCH), &mut sum);
        }
        normal(sum)
    }

    /// Adds what these pieces say to `sum`.
    fn add(&self, rt: &mut Runtime, mel: &Tensor, range: Range<usize>, sum: &mut [f32]) {
        let pieces = range.len();
        // One piece after the other.
        let mut x = Tensor::from_rows(&rt.scratch, mel.channels(), pieces * PIECE, |band, row| {
            for (i, piece) in row.as_chunks_mut::<PIECE>().0.iter_mut().enumerate() {
                let start = (range.start + i) * NEXT;
                let known = &mel.row(band)[start..mel.len().min(start + PIECE)];
                piece[..known.len()].copy_from_slice(known);
                piece[known.len()..].fill(0.0);
            }
        });
        for (input, recurrent) in &self.layers {
            let mut gates = Tensor::new(&rt.scratch, 4 * UNITS, x.len());
            input.run(rt, &x, &mut gates, 1, 0, Residual::None);
            let mut outputs = vec![vec![0.0; PIECE * UNITS]; pieces];
            rt.pool.for_each_mut(&mut outputs, |piece, outputs| {
                let mut steps = vec![0.0; PIECE * 4 * UNITS];
                for (gate, row) in gates.rows().enumerate() {
                    let steps = steps[gate..].iter_mut().step_by(4 * UNITS);
                    steps.zip(&row[piece * PIECE..]).for_each(|(step, x)| *step = *x);
                }
                let gates = steps.as_chunks_mut::<{ 4 * UNITS }>().0.iter_mut().map(|step| &mut step[..]);
                let outputs = outputs.as_chunks_mut::<UNITS>().0.iter_mut().map(|output| &mut output[..]);
                lstm_steps(gates.zip(outputs), recurrent, UNITS);
            });
            x = Tensor::from_rows(&rt.scratch, UNITS, x.len(), |unit, row| {
                for (row, outputs) in row.as_chunks_mut::<PIECE>().0.iter_mut().zip(&outputs) {
                    row.iter_mut().zip(outputs[unit..].iter().step_by(UNITS)).for_each(|(y, x)| *y = *x);
                }
            });
        }
        // Only the last step of a piece counts.
        let last = Tensor::from_rows(&rt.scratch, UNITS, pieces, |unit, row| {
            row.iter_mut().zip(x.row(unit).as_chunks::<PIECE>().0).for_each(|(y, piece)| *y = piece[PIECE - 1]);
        });
        let mut projected = Tensor::new(&rt.scratch, UNITS, pieces);
        self.project.run(rt, &last, &mut projected, 1, 0, Residual::None);
        for piece in 0..pieces {
            let voice = normal(projected.rows().map(|row| row[piece].max(0.0)).collect());
            sum.iter_mut().zip(voice).for_each(|(sum, x)| *sum += x);
        }
    }
}

/// How many pieces so many steps have.
fn pieces(steps: usize) -> usize {
    let room = (steps + NEXT).saturating_sub(PIECE);
    let (whole, rest) = (room / NEXT, room % NEXT);
    whole + usize::from(whole == 0 || rest + PIECE - NEXT >= ENOUGH)
}

/// The same direction with length 1.
fn normal(mut x: Vec<f32>) -> Vec<f32> {
    let length = x.iter().map(|x| x * x).sum::<f32>().sqrt();
    x.iter_mut().for_each(|x| *x /= length);
    x
}

/// `x` at 16 kHz without the silence at both ends: what is 20 dB below the loudest place.
pub(super) fn trimmed(x: &[f32]) -> Result<&[f32]> {
    const FRAME: usize = 2048;
    const HOP: usize = 512;
    let power = |i: usize| {
        let frame = &x[(i * HOP).saturating_sub(FRAME / 2)..x.len().min(i * HOP + FRAME / 2)];
        frame.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / FRAME as f64
    };
    let powers: Vec<f64> = (0..=x.len() / HOP).map(power).collect();
    let least = powers.iter().copied().fold(1e-10, f64::max) / 100.0;
    let is_heard = |power: &f64| power.max(1e-10) > least;
    let ends = powers.iter().position(is_heard).zip(powers.iter().rposition(is_heard));
    let heard = ends.map_or(&x[..0], |(first, last)| &x[first * HOP..x.len().min((last + 1) * HOP)]);
    check!(
        heard.len() >= super::LOW,
        "all but less than a second of the recording is much quieter than its loudest sound"
    );
    Ok(heard)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_last_piece_needs_most_of_its_steps() {
        for (steps, expected) in [(1, 1), (100, 1), (160, 1), (204, 1), (205, 2), (237, 2), (281, 2), (282, 3)] {
            assert_eq!(pieces(steps), expected, "{steps}");
        }
    }

    #[test]
    fn silence_is_cut_off() {
        let mut x = vec![0.001; 60_000];
        x[20_000..40_000].fill(0.5);
        let heard = trimmed(&x).unwrap();
        assert!((20_000..24_000).contains(&heard.len()));
        x.fill(0.0);
        x[59_990..].fill(0.5);
        assert!(trimmed(&x).is_err());
    }
}
