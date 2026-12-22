//! Int8 linear layers on ARMv8.6 matrix-multiply instructions, for the text model in the fastest mode.
//!
//! Weights have one scale per output channel. Inputs have one scale per token and [`GROUP`] channels: the text
//! model has a few outlier channels, and with a single scale per token they would leave the others no
//! precision.
use super::conv::{Conv, Output, TileKernel, ROWS};
use super::ConvWeights;
use crate::cpu;
use crate::pool::ThreadPool;
use crate::tensor::{Scratch, Tensor, PAD};

/// Input channels that share a scale.
const GROUP: usize = 64;

/// Tokens per tile.
const TOKENS: usize = 8;

/// Largest quantised magnitude; -128 stays unused to keep the range symmetric.
const MAX: f32 = 127.0;

/// A linear layer's weights as int8, owned.
pub(crate) struct Int8Weights {
    /// `[out / 8][in / 8][row pair][row of the pair][8 inputs]`: the operand layout of SMMLA.
    packed: Vec<i8>,
    scales: Vec<f32>,
    in_channels: usize,
}

/// Borrowed weights plus the bias, which stays in single precision.
#[derive(Clone, Copy)]
pub(crate) struct Int8Linear<'a> {
    pub weights: &'a Int8Weights,
    pub bias: Option<&'a [f32]>,
}

fn quantize(x: f32, inverse_scale: f32) -> i8 {
    // The cast saturates, but only the clamp keeps the range symmetric.
    (x * inverse_scale).round_ties_even().clamp(-MAX, MAX) as i8
}

fn inverse(peak: f32) -> f32 {
    if peak > 0.0 {
        MAX / peak
    } else {
        0.0
    }
}

impl Int8Weights {
    /// Quantises a linear layer.
    pub fn new(layer: &ConvWeights) -> Self {
        let (outputs, inputs) = (layer.out_channels, layer.in_channels);
        assert!(layer.taps == 1 && inputs % GROUP == 0, "int8 layers need one tap and whole channel groups");
        let mut packed = vec![0; outputs.next_multiple_of(ROWS) * inputs];
        let mut scales = vec![0.0; outputs];
        for o in 0..outputs {
            let peak = (0..inputs).fold(0.0, |peak: f32, i| peak.max(layer.at(o, i, 0).abs()));
            scales[o] = peak / MAX;
            for i in 0..inputs {
                let step = ((o / ROWS) * (inputs / 8) + i / 8) * 64;
                packed[step + (o % ROWS) * 8 + i % 8] = quantize(layer.at(o, i, 0), inverse(peak));
            }
        }
        Self { packed, scales, in_channels: inputs }
    }
}

impl Conv<'_, Int8Linear<'_>> {
    /// Computes the layer for every token (time step) of `x`.
    ///
    /// # Panics
    /// If the CPU lacks int8 matrix multiplication.
    pub fn run(&self, pool: &mut ThreadPool, scratch: &Scratch, x: &Tensor, y: &mut Tensor) {
        let Int8Linear { weights, bias } = self.weights;
        assert!(cpu::has_i8mm(), "this CPU has no int8 matrix multiplication");
        assert!(self.pad == 0 && x.channels() == weights.in_channels && x.len() == y.len(), "linear layer shape");
        assert_eq!(y.channels(), weights.scales.len(), "linear layer shape");
        let peaks = peaks(pool, scratch, x);
        let inputs = quantize_tokens(pool, scratch, x, &peaks);
        let kernel = Int8Kernel { weights, inputs: &inputs, peaks: &peaks };
        Output { bias, epilogue: self.epilogue, collect_moments: false }.compute(pool, &kernel, y);
    }
}

/// The largest magnitude in every channel group (rows) of every token (columns).
///
/// The number of tokens is rounded up to whole tiles, with zeros for the rest.
fn peaks(pool: &mut ThreadPool, scratch: &Scratch, x: &Tensor) -> Tensor {
    let tokens = x.len().next_multiple_of(TOKENS);
    let mut peaks = Tensor::new(scratch, x.channels() / GROUP, tokens);
    pool.for_each_row(&mut peaks, |group, peaks| {
        peaks.fill(0.0);
        for c in group * GROUP..(group + 1) * GROUP {
            peaks.iter_mut().zip(&x.padded_row(c)[PAD..]).for_each(|(peak, x)| *peak = peak.max(x.abs()));
        }
    });
    peaks
}

/// One row per pair of tokens: for every 8 channels, those of the first token and then those of the second.
fn quantize_tokens(pool: &mut ThreadPool, scratch: &Scratch, x: &Tensor, peaks: &Tensor) -> Tensor<i8> {
    let mut quantized = Tensor::new(scratch, peaks.len() / 2, 2 * x.channels());
    pool.for_each_row(&mut quantized, |pair, out| {
        let tokens = 2 * pair..2 * pair + 2;
        for (group, out) in out.as_chunks_mut::<{ 2 * GROUP }>().0.iter_mut().enumerate() {
            let inverse_scales = [2 * pair, 2 * pair + 1].map(|token| inverse(peaks.row(group)[token]));
            for i in 0..GROUP {
                // Reads the zero halo for tokens past the end.
                let x = &x.padded_row(group * GROUP + i)[PAD..][tokens.clone()];
                for (half, (&x, inverse_scale)) in x.iter().zip(inverse_scales).enumerate() {
                    out[(i / 8) * 16 + half * 8 + i % 8] = quantize(x, inverse_scale);
                }
            }
        }
    });
    quantized
}

/// Exists only after `run` checked the CPU.
struct Int8Kernel<'a> {
    weights: &'a Int8Weights,
    inputs: &'a Tensor<i8>,
    peaks: &'a Tensor,
}

impl TileKernel<TOKENS> for Int8Kernel<'_> {
    type TaskGuard = ();

    fn enter_task(&self) {}

    #[inline(always)]
    fn sums(&self, block: usize, time: usize) -> [[f32; TOKENS]; ROWS] {
        let size = self.weights.in_channels * ROWS;
        let weights = &self.weights.packed[block * size..][..size];
        let inputs = std::array::from_fn(|pair| self.inputs.row(time / 2 + pair));
        // SAFETY: `run` checked that the CPU has the instructions.
        let mut sums = unsafe { tile(weights, inputs, self.peaks, time) };
        for (sums, scale) in sums.iter_mut().zip(&self.weights.scales[block * ROWS..]) {
            sums.iter_mut().for_each(|sum| *sum *= scale);
        }
        sums
    }
}

/// Exact integer sums over each channel group, rescaled and added up in single precision.
///
/// # Safety
/// The CPU must have FEAT_I8MM.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn tile(weights: &[i8], inputs: [&[i8]; TOKENS / 2], peaks: &Tensor, time: usize) -> [[f32; TOKENS]; ROWS] {
    use std::arch::aarch64::*;

    /// `sums += a * b`, for 2 x 8 matrices `a` and (transposed) `b`: the unstable intrinsic `vmmlaq_s32`.
    #[target_feature(enable = "neon,i8mm")]
    #[inline]
    fn multiply_add(sums: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut out = sums;
        // SAFETY: a register-only instruction, available by this function's target feature.
        unsafe {
            std::arch::asm!("smmla {s:v}.4s, {a:v}.16b, {b:v}.16b", s = inout(vreg) out, a = in(vreg) a, b = in(vreg) b,
                            options(pure, nomem, nostack, preserves_flags));
        }
        out
    }
    let load = |bytes: &[i8; 16]| {
        // SAFETY: reads the sixteen bytes behind the reference.
        unsafe { vld1q_s8(bytes.as_ptr()) }
    };

    // totals[p][q]: rows 2p and 2p + 1 for tokens 2q and 2q + 1, in that order.
    let mut totals = [[vdupq_n_f32(0.0); TOKENS / 2]; ROWS / 2];
    for (group, weights) in weights.as_chunks::<{ GROUP * ROWS }>().0.iter().enumerate() {
        let inputs = inputs.map(|row| &row[group * 2 * GROUP..][..2 * GROUP]);
        let mut sums = [[vdupq_n_s32(0); TOKENS / 2]; ROWS / 2];
        for (step, weights) in weights.as_chunks::<64>().0.iter().enumerate() {
            let x = inputs.map(|row| load(&row.as_chunks::<16>().0[step]));
            for (sums, weights) in sums.iter_mut().zip(weights.as_chunks::<16>().0) {
                let w = load(weights);
                for (sum, x) in sums.iter_mut().zip(x) {
                    *sum = multiply_add(*sum, w, x);
                }
            }
        }
        for (pair, scales) in peaks.row(group)[time..][..TOKENS].as_chunks::<2>().0.iter().enumerate() {
            let [a, b] = scales.map(|peak| peak / MAX);
            // SAFETY: reads a four-element array.
            let scales = unsafe { vld1q_f32([a, b, a, b].as_ptr()) };
            for (totals, sums) in totals.iter_mut().zip(&sums) {
                totals[pair] = vfmaq_f32(totals[pair], vcvtq_f32_s32(sums[pair]), scales);
            }
        }
    }

    let mut out = [[0.0; TOKENS]; ROWS];
    for (out, totals) in out.as_chunks_mut::<2>().0.iter_mut().zip(totals) {
        let [first, second] = out;
        let columns = first.as_chunks_mut::<2>().0.iter_mut().zip(second.as_chunks_mut::<2>().0);
        for ((first, second), total) in columns.zip(totals) {
            // SAFETY: each half-register store writes the two floats of its array.
            unsafe {
                vst1_f32(first.as_mut_ptr(), vget_low_f32(total));
                vst1_f32(second.as_mut_ptr(), vget_high_f32(total));
            }
        }
    }
    out
}

/// Never reached: `run` refuses CPUs without the instructions.
///
/// # Safety
/// None.
#[cfg(not(target_arch = "aarch64"))]
unsafe fn tile(_: &[i8], _: [&[i8]; TOKENS / 2], _: &Tensor, _: usize) -> [[f32; TOKENS]; ROWS] {
    unreachable!("int8 kernels need aarch64")
}

#[cfg(test)]
mod tests {
    use super::super::conv::Residual;
    use super::super::conv_f32::tests::{reference, relative_error, Noise};
    use super::*;

    #[test]
    fn is_close_to_single_precision_despite_outlier_channels() {
        if !cpu::has_i8mm() {
            return;
        }
        let scratch = Scratch::new();
        let mut pool = ThreadPool::new(4).unwrap();
        let mut noise = Noise(3);
        for (outputs, inputs, tokens) in [(2304, 768, 37), (768, 2048, 13), (768, 128, 1), (20, 64, 30)] {
            let packed = noise.weights(outputs, inputs, 1);
            let bias: Vec<f32> = (0..outputs).map(|_| noise.next() * 0.1).collect();
            let layer = ConvWeights {
                packed: &packed,
                bias: Some(&bias),
                out_channels: outputs,
                in_channels: inputs,
                taps: 1,
                row_major: None,
            };
            let mut x = noise.tensor(&scratch, inputs, tokens);
            x.rows_mut().step_by(97).for_each(|row| row.iter_mut().for_each(|x| *x *= 20.0));
            let residual = noise.tensor(&scratch, outputs, tokens);
            let mut y = Tensor::new(&scratch, outputs, tokens);
            let expected = reference(&Conv::new(layer).residual(Residual::Add(&residual)), &x, &residual);
            let weights = Int8Weights::new(&layer);
            let quantized = Int8Linear { weights: &weights, bias: Some(&bias) };
            Conv::new(quantized).residual(Residual::Add(&residual)).run(&mut pool, &scratch, &x, &mut y);
            let error = relative_error(&y, &expected);
            assert!(error < 2e-2, "{outputs} x {inputs}, {tokens} tokens: {error:e}");
        }
    }

    #[test]
    fn integers_that_fit_are_computed_exactly() {
        if !cpu::has_i8mm() {
            return;
        }
        // Peaks of exactly 127 make every scale 1, so there is nothing to round.
        let scratch = Scratch::new();
        let integer = |n: usize| (n * 7919 % 255) as f32 - 127.0;
        let (outputs, inputs, tokens) = (16, 128, 11);
        let mut packed: Vec<f32> = (0..outputs * inputs).map(integer).collect();
        packed[..ROWS].fill(127.0);
        packed[ROWS * inputs..][..ROWS].fill(127.0);
        let layer = ConvWeights {
            packed: &packed,
            bias: None,
            out_channels: outputs,
            in_channels: inputs,
            taps: 1,
            row_major: None,
        };
        let x = Tensor::from_rows(&scratch, inputs, tokens, |c, row| {
            row.iter_mut().enumerate().for_each(|(t, x)| *x = if c % GROUP == 0 { 127.0 } else { integer(c * 31 + t) });
        });
        let mut y = Tensor::new(&scratch, outputs, tokens);
        let expected = reference(&Conv::new(layer), &x, &y);
        let weights = Int8Weights::new(&layer);
        let mut pool = ThreadPool::new(2).unwrap();
        Conv::new(Int8Linear { weights: &weights, bias: None }).run(&mut pool, &scratch, &x, &mut y);
        for (row, expected) in y.rows().zip(&expected) {
            assert!(row.iter().zip(expected).all(|(&y, &e)| f64::from(y) == e));
        }
    }
}
