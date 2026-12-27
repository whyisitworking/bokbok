//! Matrix products in half precision, of matrices from the model and of those made on the way, as in attention.
//!
//! They are convolutions with one tap whose partial sums stay in halves for longer: moving them to singles as often as
//! the vocoder's convolutions do would take about as long as the multiplications.
use super::conv::{Conv, Residual, ROWS};
use super::conv_half::HalfWeights;
use crate::pool::ThreadPool;
use crate::simd::F32x4;
use crate::tensor::Tensor;

/// Terms summed in half precision before moving to single precision.
pub(super) const TERMS: usize = 64;

/// `y = weights * x + bias + residual`, for weights with one tap.
pub(crate) fn multiply_halves(
    pool: &mut ThreadPool,
    weights: HalfWeights,
    residual: Residual,
    x: &Tensor<u16>,
    y: &mut Tensor,
) {
    assert_eq!(weights.taps, 1, "a matrix has one tap");
    Conv::new(weights).residual(residual).compute::<TERMS>(pool, x, y, false);
}

/// A matrix made on the way, packed like [`HalfWeights`].
pub(crate) struct HalfMatrix {
    packed: Vec<u16>,
    outputs: usize,
    inputs: usize,
}

impl HalfMatrix {
    /// From its rows, or with `transpose` from its columns.
    pub fn pack(rows: &[&[f32]], transpose: bool) -> Self {
        let (count, len) = (rows.len(), rows.first().map_or(0, |row| row.len()));
        let (outputs, inputs) = if transpose { (len, count) } else { (count, len) };
        let mut packed = vec![0; outputs.next_multiple_of(ROWS) * inputs];
        for (block, out) in packed.chunks_exact_mut((ROWS * inputs).max(1)).enumerate() {
            let first = block * ROWS;
            let out = out.as_chunks_mut::<ROWS>().0;
            if transpose {
                for (out, row) in out.iter_mut().zip(rows) {
                    let part = &row[first..len.min(first + ROWS)];
                    let mut eight = [0.0; ROWS];
                    eight[..part.len()].copy_from_slice(part);
                    *out = halves(&eight);
                }
            } else {
                let rows = &rows[first..count.min(first + ROWS)];
                for (i, out) in out.iter_mut().enumerate() {
                    *out = halves(&std::array::from_fn(|lane| rows.get(lane).map_or(0.0, |row| row[i])));
                }
            }
        }
        Self { packed, outputs, inputs }
    }

    /// `y = self * x`.
    pub fn multiply(&self, pool: &mut ThreadPool, x: &Tensor<u16>, y: &mut Tensor) {
        let weights = HalfWeights {
            packed: &self.packed,
            bias: None,
            out_channels: self.outputs,
            in_channels: self.inputs,
            taps: 1,
        };
        multiply_halves(pool, weights, Residual::None, x, y);
    }
}

fn halves(x: &[f32; ROWS]) -> [u16; ROWS] {
    let [a, b] = [0, 4].map(|i| F32x4::load(&std::array::from_fn(|lane| x[i + lane])).to_half());
    std::array::from_fn(|lane| if lane < 4 { a[lane] } else { b[lane - 4] })
}

#[cfg(test)]
mod tests {
    use super::super::conv_f32::tests::Noise;
    use super::super::half;
    use super::*;
    use crate::cpu;
    use crate::tensor::Scratch;

    #[test]
    fn half_products_match_the_plain_sum() {
        if !cpu::has_fp16() {
            return;
        }
        let (scratch, mut noise) = (Scratch::new(), Noise(5));
        let mut solo = ThreadPool::new(1).unwrap();
        for (outputs, inputs, len) in [(1, 1, 1), (8, 64, 24), (13, 65, 25), (64, 200, 96), (200, 64, 96)] {
            for transpose in [false, true] {
                let (count, width) = if transpose { (inputs, outputs) } else { (outputs, inputs) };
                let matrix = noise.tensor(&scratch, count, width);
                let x = noise.tensor(&scratch, inputs, len);
                let halves = Tensor::from_rows(&scratch, inputs, len, |c, row| {
                    row.iter_mut().zip(x.row(c)).for_each(|(h, x)| *h = half::from_f32(*x));
                });
                let mut y = Tensor::new(&scratch, outputs, len);
                let rows: Vec<&[f32]> = matrix.rows().collect();
                HalfMatrix::pack(&rows, transpose).multiply(&mut solo, &halves, &mut y);
                let (mut signal, mut error) = (0.0, 0.0);
                for (o, row) in y.rows().enumerate() {
                    for (t, y) in row.iter().enumerate() {
                        let weight = |i: usize| if transpose { rows[i][o] } else { rows[o][i] };
                        let sum: f64 = (0..inputs).map(|i| f64::from(weight(i)) * f64::from(x.row(i)[t])).sum();
                        signal += sum * sum;
                        error += (sum - f64::from(*y)).powi(2);
                    }
                }
                // 57 dB: 64 terms are summed with 11 bits.
                assert!(signal > 5e5 * error, "{outputs} x {inputs}, {len} steps, {transpose}: {signal} {error}");
            }
        }
    }
}
