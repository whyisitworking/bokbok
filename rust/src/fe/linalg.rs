//! Dense `f32` kernels for the front end's two small networks (the tagger and the G2P fallback).
//!
//! The order of the additions is part of the contract. Every dot product keeps eight partial sums, one per
//! `index % 8`, and folds them in a fixed order; products and sums are rounded separately (no fused
//! multiply-add). That is the arithmetic the reference output was verified with, and the compiler can
//! vectorise it without being allowed to reorder floats.
use crate::error::Result;
use crate::simd::F32x4;
use crate::weights::{View, Weights};

const LANES: usize = 8;

/// Partial sums of a dot product.
type Sums = [F32x4; LANES / 4];

fn load(block: &[f32; LANES]) -> Sums {
    let (halves, _) = block.as_chunks::<4>();
    std::array::from_fn(|i| F32x4::load(&halves[i]))
}

fn fold(sums: Sums, rest: impl Iterator<Item = f32>) -> f32 {
    let mut s = [0.0; LANES];
    for (out, sum) in s.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
        sum.store(out);
    }
    for (sum, product) in s.iter_mut().zip(rest) {
        *sum += product;
    }
    ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]))
}

/// Dot product of two vectors of the same length.
pub fn dot(a: &[f32], x: &[f32]) -> f32 {
    let [sum] = dot_rows(a, x);
    sum
}

/// Dot products of `R` consecutive rows of `rows` with the same `x`: independent chains for the CPU, each
/// bit-identical to [`dot`] of that row. `rows` holds at least `R * x.len()` values.
#[inline]
pub fn dot_rows<const R: usize>(rows: &[f32], x: &[f32]) -> [f32; R] {
    let n = x.len();
    let (x_blocks, x_rest) = x.as_chunks::<LANES>();
    let rows: [_; R] = std::array::from_fn(|r| rows[r * n..][..n].as_chunks::<LANES>());
    // the same length as `x_blocks`, spelled out so that the bounds checks in the loop disappear
    let blocks = rows.map(|(blocks, _)| &blocks[..x_blocks.len()]);
    let mut sums = [[F32x4::splat(0.0); LANES / 4]; R];
    for (i, x) in x_blocks.iter().enumerate() {
        let x = load(x);
        for r in 0..R {
            let (sum, a) = (sums[r], load(&blocks[r][i]));
            sums[r] = std::array::from_fn(|k| sum[k] + a[k] * x[k]);
        }
    }
    std::array::from_fn(|r| fold(sums[r], rows[r].1.iter().zip(x_rest).map(|(a, x)| a * x)))
}

/// The index of the largest value, the first one on ties.
pub fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = i;
        }
    }
    best
}

/// A fully connected layer: `y = W x + b`.
pub struct Linear {
    weight: View<f32>,
    bias: View<f32>,
    inputs: usize,
}

impl Linear {
    /// Loads an `outputs` x `inputs` weight matrix and its bias.
    pub fn load(w: &Weights, weight: &str, bias: &str, outputs: usize, inputs: usize) -> Result<Self> {
        Ok(Linear { weight: w.f32(weight, outputs * inputs)?, bias: w.f32(bias, outputs)?, inputs })
    }

    /// Applies the layer to one vector.
    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        const AT_ONCE: usize = 4;
        let (weight, x) = (&*self.weight, &x[..self.inputs]);
        let (groups, rest) = y.as_chunks_mut::<AT_ONCE>();
        let grouped_rows = weight.chunks_exact(AT_ONCE * self.inputs);
        for (y, row) in rest.iter_mut().zip(grouped_rows.remainder().chunks_exact(self.inputs)) {
            *y = dot(row, x);
        }
        for (y, rows) in groups.iter_mut().zip(grouped_rows) {
            *y = dot_rows(rows, x);
        }
        for (y, b) in y.iter_mut().zip(&*self.bias) {
            *y += b;
        }
    }

    /// Applies the layer to every row of `xs`.
    pub fn apply_rows(&self, xs: &[f32], ys: &mut [f32]) {
        for (x, y) in xs.chunks_exact(self.inputs).zip(ys.chunks_exact_mut(self.bias.len())) {
            self.apply(x, y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_agree_with_single_dots_bit_for_bit() {
        // 19 inputs: two full blocks and a remainder
        let x: Vec<f32> = (0..19).map(|i| (i as f32 * 0.37).sin()).collect();
        let rows: Vec<f32> = (0..3 * 19).map(|i| (i as f32 * 0.11).cos()).collect();
        let together = dot_rows::<3>(&rows, &x);
        for (row, sum) in rows.chunks(19).zip(together) {
            assert_eq!(dot(row, &x).to_bits(), sum.to_bits());
        }
    }

    #[test]
    fn argmax_takes_the_first_of_equals() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    }
}
