//! Int8 matrices with a scale for every output and 64 inputs, for Chatterbox Nano's language model.
//!
//! Finer scales than those of [`Int8Weights`](super::Int8Weights) keep the model's choices closer to the original's. One
//! layout serves a single token as well as many at once: several sentences side by side read the matrix only once.
//!
//! Inputs have a scale for every token and 64 numbers. The result for a token never depends on the others.
use crate::cpu;
use crate::pool::ThreadPool;
use std::arch::aarch64::*;
use std::arch::asm;

/// Inputs that share a scale.
const GROUP: usize = 64;
/// Outputs of a tile.
const ROWS: usize = 8;
/// Tokens of a tile.
const TOKENS: usize = 8;
/// Largest quantised magnitude; -128 stays unused to keep the range symmetric.
const MAX: f32 = 127.0;

/// A matrix as the model file has it, see [`Int8Data`](crate::weights::Int8Data).
#[derive(Clone, Copy)]
pub(crate) struct Int8Matrix<'a> {
    /// `[out / 8][in / 8][8 outputs][8 inputs]`, the operand layout of SMMLA.
    pub packed: &'a [i8],
    /// `[out / 8][in / 64][8 outputs]`
    pub scales: &'a [f32],
    pub outputs: usize,
    pub inputs: usize,
}

/// A matrix made at run time.
pub(crate) struct OwnInt8Matrix {
    packed: Vec<i8>,
    scales: Vec<f32>,
    outputs: usize,
    inputs: usize,
}

/// The instructions a CPU offers. Both give the same bits.
#[derive(Clone, Copy)]
enum Tile {
    /// SDOT
    Dots,
    /// SMMLA
    Products,
}

/// Inputs in int8, by pairs of tokens.
struct Inputs {
    /// `[token / 2][in / 8][token of the pair][8 inputs]`
    values: Vec<i8>,
    /// `[token][in / 64]`
    scales: Vec<f32>,
    tokens: usize,
    /// Numbers of a token, padded to whole groups.
    padded: usize,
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

fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |peak: f32, x| if x.abs() > peak { x.abs() } else { peak })
}

impl OwnInt8Matrix {
    /// `at(output, input)` is asked for every weight.
    pub fn new(outputs: usize, inputs: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let (padded, groups) = (inputs.next_multiple_of(GROUP), inputs.div_ceil(GROUP));
        let mut packed = vec![0; outputs.next_multiple_of(ROWS) * padded];
        let mut scales = vec![0.0; packed.len() / GROUP];
        for o in 0..outputs {
            for g in 0..groups {
                let group = g * GROUP..inputs.min((g + 1) * GROUP);
                let peak = group.clone().fold(0.0, |peak: f32, i| peak.max(at(o, i).abs()));
                scales[(o / ROWS * groups + g) * ROWS + o % ROWS] = peak / MAX;
                for i in group {
                    let block = (o / ROWS * (padded / 8) + i / 8) * 64;
                    packed[block + o % ROWS * 8 + i % 8] = quantize(at(o, i), inverse(peak));
                }
            }
        }
        Self { packed, scales, outputs, inputs }
    }

    /// Bytes of [`write`](Self::write) for a matrix of this shape.
    pub fn file_bytes(outputs: usize, inputs: usize) -> usize {
        let weights = outputs.next_multiple_of(ROWS) * inputs.next_multiple_of(GROUP);
        weights + weights / GROUP * size_of::<f32>()
    }

    /// Appends the weights, then the scales.
    pub fn write(&self, bytes: &mut Vec<u8>) {
        bytes.extend(self.packed.iter().map(|x| x.cast_unsigned()));
        bytes.extend(self.scales.iter().flat_map(|x| x.to_le_bytes()));
    }

    /// From what [`write`](Self::write) made of a matrix of this shape. None if there are more or fewer bytes.
    pub fn read(outputs: usize, inputs: usize, bytes: &[u8]) -> Option<Self> {
        let weights = outputs.next_multiple_of(ROWS) * inputs.next_multiple_of(GROUP);
        let (packed, scales) = bytes.split_at_checked(weights)?;
        let packed = packed.iter().map(|x| x.cast_signed()).collect();
        let scales = scales.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect();
        (bytes.len() == Self::file_bytes(outputs, inputs)).then_some(Self { packed, scales, outputs, inputs })
    }

    pub fn borrow(&self) -> Int8Matrix<'_> {
        Int8Matrix { packed: &self.packed, scales: &self.scales, outputs: self.outputs, inputs: self.inputs }
    }
}

impl Inputs {
    fn new(x: &[f32], width: usize) -> Self {
        let (tokens, padded, groups) = (x.len() / width, width.next_multiple_of(GROUP), width.div_ceil(GROUP));
        let mut values = vec![0; tokens.next_multiple_of(2) * padded];
        let mut scales = vec![0.0; tokens.next_multiple_of(2) * groups];
        for (t, x) in x.chunks_exact(width).enumerate() {
            for (g, x) in x.chunks(GROUP).enumerate() {
                let peak = peak(x);
                scales[t * groups + g] = peak / MAX;
                for (e, x) in x.chunks(8).enumerate() {
                    let at = t / 2 * 2 * padded + ((g * GROUP / 8 + e) * 2 + t % 2) * 8;
                    values[at..][..x.len()].iter_mut().zip(x).for_each(|(v, x)| *v = quantize(*x, inverse(peak)));
                }
            }
        }
        Self { values, scales, tokens, padded }
    }
}

/// Lets the threads of a pool write different parts of one slice.
struct Shared(*mut f32);
// SAFETY: every task writes its own outputs, see `Int8Matrix::run_with`.
unsafe impl Sync for Shared {}

impl Int8Matrix<'_> {
    /// `y[token][out] = sum over in of matrix[out][in] * x[token][in]`
    ///
    /// # Panics
    /// If the CPU has no int8 dot products.
    pub fn run(&self, pool: &mut ThreadPool, x: &[f32], y: &mut [f32]) {
        self.run_with(Tile::of_this_cpu(), pool, x, y);
    }

    /// The same on this thread alone, as a task of a pool needs it.
    pub fn run_here(&self, x: &[f32], y: &mut [f32]) {
        let x = self.checked(x, y);
        let blocks = self.outputs.div_ceil(ROWS);
        // SAFETY: `checked` made sure that `y` has the outputs of every token, and nobody else has it.
        unsafe { self.blocks(Tile::of_this_cpu(), 0..blocks, &x, y.as_mut_ptr()) };
    }

    fn run_with(&self, tile: Tile, pool: &mut ThreadPool, x: &[f32], y: &mut [f32]) {
        let x = self.checked(x, y);
        let blocks = self.outputs.div_ceil(ROWS);
        let parts = if pool.threads() == 1 { 1 } else { blocks.min(4 * pool.threads()) };
        let shared = &Shared(y.as_mut_ptr());
        pool.for_each(parts, |part| {
            let own = part * blocks / parts..(part + 1) * blocks / parts;
            // SAFETY: as in `run_here`, and the blocks of the tasks do not overlap.
            unsafe { self.blocks(tile, own, &x, shared.0) };
        });
    }

    /// The inputs as whole numbers, after a check that everything has the right size.
    fn checked(&self, x: &[f32], y: &[f32]) -> Inputs {
        let size = self.outputs.next_multiple_of(ROWS) * self.inputs.next_multiple_of(GROUP);
        assert!(self.packed.len() == size && self.scales.len() == size / GROUP, "int8 matrix shape");
        assert!(x.len().is_multiple_of(self.inputs), "int8 matrix input");
        let x = Inputs::new(x, self.inputs);
        assert_eq!(y.len(), x.tokens * self.outputs, "int8 matrix output");
        x
    }

    /// Computes whole blocks of outputs for every token.
    ///
    /// # Safety
    /// `y` has `x.tokens * self.outputs` numbers, and nobody else uses those of `blocks`.
    unsafe fn blocks(&self, tile: Tile, blocks: std::ops::Range<usize>, x: &Inputs, y: *mut f32) {
        let groups = x.padded / GROUP;
        for block in blocks {
            let weights = &self.packed[block * ROWS * x.padded..][..ROWS * x.padded];
            let scales = &self.scales[block * ROWS * groups..][..ROWS * groups];
            let rows = ROWS.min(self.outputs - block * ROWS);
            for first in (0..x.tokens).step_by(TOKENS) {
                let tokens = TOKENS.min(x.tokens - first);
                let out = tile.run(weights, scales, x, first, tokens.div_ceil(2));
                for t in 0..tokens {
                    for row in 0..rows {
                        let value = out[row / 2][t / 2][row % 2 * 2 + t % 2];
                        // SAFETY: inside `y`, and in the part that is ours alone.
                        unsafe { *y.add((first + t) * self.outputs + block * ROWS + row) = value };
                    }
                }
            }
        }
    }
}

/// `[row / 2][token / 2][row of the pair, token of the pair]`
type Tiled = [[[f32; 4]; TOKENS / 2]; ROWS / 2];

impl Tile {
    fn of_this_cpu() -> Self {
        if cpu::has_i8mm() {
            return Self::Products;
        }
        assert!(cpu::has_dotprod(), "this CPU has no int8 dot products");
        Self::Dots
    }

    /// 8 outputs for `pairs` pairs of tokens from token `first` on.
    fn run(self, weights: &[i8], scales: &[f32], x: &Inputs, first: usize, pairs: usize) -> Tiled {
        // SAFETY: a `Tile` is only made after asking the CPU, and `tile` checks the sizes.
        unsafe {
            match (self, pairs) {
                (Self::Products, 1) => products::<1>(weights, scales, x, first),
                (Self::Products, 2) => products::<2>(weights, scales, x, first),
                (Self::Products, 3) => products::<3>(weights, scales, x, first),
                (Self::Products, _) => products::<4>(weights, scales, x, first),
                (Self::Dots, 1) => dots::<1>(weights, scales, x, first),
                (Self::Dots, 2) => dots::<2>(weights, scales, x, first),
                (Self::Dots, 3) => dots::<3>(weights, scales, x, first),
                (Self::Dots, _) => dots::<4>(weights, scales, x, first),
            }
        }
    }
}

/// # Safety
/// The CPU has FEAT_I8MM.
#[target_feature(enable = "neon,i8mm")]
unsafe fn products<const PAIRS: usize>(weights: &[i8], scales: &[f32], x: &Inputs, first: usize) -> Tiled {
    let add = |mut sum: [int32x4_t; 2], w: int8x16_t, x: int8x16_t| {
        // SAFETY: only registers, and the CPU has the instruction.
        unsafe {
            asm!("smmla {s:v}.4s, {w:v}.16b, {x:v}.16b", s = inout(vreg) sum[0], w = in(vreg) w, x = in(vreg) x,
                options(pure, nomem, nostack));
        }
        sum
    };
    // SAFETY: NEON is there.
    unsafe { tile::<PAIRS>(weights, scales, x, first, add, |sum| sum[0]) }
}

/// # Safety
/// The CPU has FEAT_DotProd.
#[target_feature(enable = "neon,dotprod")]
unsafe fn dots<const PAIRS: usize>(weights: &[i8], scales: &[f32], x: &Inputs, first: usize) -> Tiled {
    // One sum for each token of the pair: two halves of the first row, then two of the second.
    let add = |mut sum: [int32x4_t; 2], w: int8x16_t, x: int8x16_t| {
        // SAFETY: only registers, and the CPU has the instructions.
        unsafe {
            let x = vreinterpretq_s64_s8(x);
            for (sum, x) in sum.iter_mut().zip([vdupq_laneq_s64::<0>(x), vdupq_laneq_s64::<1>(x)]) {
                asm!("sdot {s:v}.4s, {w:v}.16b, {x:v}.16b", s = inout(vreg) *sum, w = in(vreg) w,
                    x = in(vreg) vreinterpretq_s8_s64(x), options(pure, nomem, nostack));
            }
        }
        sum
    };
    // SAFETY: NEON is there.
    unsafe {
        tile::<PAIRS>(weights, scales, x, first, add, |sum| {
            let rows = vpaddq_s32(sum[0], sum[1]);
            let (low, high) = (vget_low_s32(rows), vget_high_s32(rows));
            vcombine_s32(vzip1_s32(low, high), vzip2_s32(low, high))
        })
    }
}

/// The loop around both instructions. `add` adds the products of two rows and two tokens for 8 inputs, and `total` gives
/// their sums as `[row, token]`.
///
/// # Safety
/// The CPU has NEON.
#[inline(always)]
unsafe fn tile<const PAIRS: usize>(
    weights: &[i8],
    scales: &[f32],
    x: &Inputs,
    first: usize,
    add: impl Fn([int32x4_t; 2], int8x16_t, int8x16_t) -> [int32x4_t; 2],
    total: impl Fn([int32x4_t; 2]) -> int32x4_t,
) -> Tiled {
    let groups = x.padded / GROUP;
    assert!(first.is_multiple_of(2) && weights.len() == ROWS * x.padded && scales.len() == ROWS * groups);
    assert!(x.values.len() >= (first + 2 * PAIRS) * x.padded && x.scales.len() >= (first + 2 * PAIRS) * groups);
    let mut out = [[[0.0; 4]; TOKENS / 2]; ROWS / 2];
    // SAFETY: all places are inside the slices, whose sizes were checked above.
    unsafe {
        let inputs: [*const i8; PAIRS] = std::array::from_fn(|p| x.values.as_ptr().add((first + 2 * p) * x.padded));
        let mut totals = [[vdupq_n_f32(0.0); PAIRS]; ROWS / 2];
        for g in 0..groups {
            let mut sums = [[[vdupq_n_s32(0); 2]; PAIRS]; ROWS / 2];
            for e in g * GROUP / 8..(g + 1) * GROUP / 8 {
                let x: [int8x16_t; PAIRS] = std::array::from_fn(|p| vld1q_s8(inputs[p].add(16 * e)));
                for (r, sums) in sums.iter_mut().enumerate() {
                    let w = vld1q_s8(weights.as_ptr().add(64 * e + 16 * r));
                    sums.iter_mut().zip(x).for_each(|(sum, x)| *sum = add(*sum, w, x));
                }
            }
            for (r, (totals, sums)) in totals.iter_mut().zip(sums).enumerate() {
                let rows = vld1_f32(scales.as_ptr().add(g * ROWS + 2 * r));
                let rows = vcombine_f32(vdup_lane_f32::<0>(rows), vdup_lane_f32::<1>(rows));
                for (p, (sum, part)) in totals.iter_mut().zip(sums).enumerate() {
                    let token = (first + 2 * p) * groups + g;
                    let tokens = vld1_f32([x.scales[token], x.scales[token + groups]].as_ptr());
                    let scale = vmulq_f32(rows, vcombine_f32(tokens, tokens));
                    *sum = vfmaq_f32(*sum, vcvtq_f32_s32(total(part)), scale);
                }
            }
        }
        for (out, totals) in out.iter_mut().zip(totals) {
            out.iter_mut().zip(totals).for_each(|(out, total)| vst1q_f32(out.as_mut_ptr(), total));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of very different size, some of them zero.
    fn numbers(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1 << 24) as f32 - 0.5
        };
        (0..count).map(|i| next() * [1.0, 0.01, 30.0, 0.0][i / 50 % 4]).collect()
    }

    fn matrix(outputs: usize, inputs: usize) -> (OwnInt8Matrix, Vec<f32>) {
        let w = numbers(outputs * inputs, 1);
        (OwnInt8Matrix::new(outputs, inputs, |o, i| w[o * inputs + i]), w)
    }

    /// Whole numbers and their scale, as every group of 64 has them.
    fn rounded(x: &[f32]) -> Vec<f64> {
        let group = |x: &[f32]| {
            let peak = x.iter().fold(0.0f32, |peak, x| peak.max(x.abs()));
            let inverse = if peak > 0.0 { MAX / peak } else { 0.0 };
            x.iter().map(|x| (x * inverse).round_ties_even() as f64 * (peak / MAX) as f64).collect::<Vec<_>>()
        };
        x.chunks(GROUP).flat_map(group).collect()
    }

    fn tiles() -> Vec<Tile> {
        let all = [(cpu::has_dotprod(), Tile::Dots), (cpu::has_i8mm(), Tile::Products)];
        all.into_iter().filter(|(there, _)| *there).map(|(_, tile)| tile).collect()
    }

    #[test]
    fn matches_the_plain_sum() {
        for (outputs, inputs, most) in [(768, 2304, 3), (6563, 768, 1), (17, 100, 9), (1, 1, 2)] {
            let (matrix, w) = matrix(outputs, inputs);
            let w: Vec<_> = w.chunks(inputs).map(rounded).collect();
            for tokens in 1..=most {
                let x = numbers(tokens * inputs, 2);
                for tile in tiles() {
                    let mut y = vec![0.0; tokens * outputs];
                    matrix.borrow().run_with(tile, &mut ThreadPool::new(3).unwrap(), &x, &mut y);
                    for (x, y) in x.chunks(inputs).map(rounded).zip(y.chunks(outputs)) {
                        for (w, y) in w.iter().zip(y) {
                            let terms = || w.iter().zip(&x).map(|(w, x)| w * x);
                            let (sum, size) = (terms().sum::<f64>(), terms().map(f64::abs).sum::<f64>());
                            assert!((sum - *y as f64).abs() <= 1e-5 * size, "{outputs} x {inputs}: {sum} {y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn both_tiles_agree_exactly() {
        let (matrix, _) = matrix(77, 300);
        let x = numbers(9 * 300, 3);
        let mut results = tiles().into_iter().map(|tile| {
            let mut y = vec![0.0; 9 * 77];
            matrix.borrow().run_with(tile, &mut ThreadPool::new(1).unwrap(), &x, &mut y);
            y.iter().map(|y| y.to_bits()).collect::<Vec<_>>()
        });
        let first = results.next().unwrap();
        assert!(results.all(|result| result == first));
    }

    #[test]
    fn tokens_do_not_influence_each_other() {
        let (matrix, _) = matrix(40, 192);
        let x = numbers(8 * 192, 4);
        let mut together = vec![0.0; 8 * 40];
        matrix.borrow().run(&mut ThreadPool::new(2).unwrap(), &x, &mut together);
        for (x, together) in x.chunks(192).zip(together.chunks(40)) {
            let mut alone = [0.0; 40];
            matrix.borrow().run_here(x, &mut alone);
            assert_eq!(alone, together);
        }
    }

    #[test]
    fn a_row_of_zeros_is_zero() {
        let zeros = OwnInt8Matrix::new(9, 64, |_, _| 0.0);
        let mut y = [1.0; 9];
        zeros.borrow().run_here(&[1.0; 64], &mut y);
        assert_eq!(y, [0.0; 9]);
        let ones = OwnInt8Matrix::new(9, 64, |_, _| 1.0);
        ones.borrow().run_here(&[0.0; 64], &mut y);
        assert_eq!(y, [0.0; 9]);
    }

    /// `cargo test --release --features chatterbox speed_of_int8 -- --ignored --nocapture`
    #[test]
    #[ignore = "prints times"]
    fn speed_of_int8() {
        let (matrix, _) = matrix(768, 2304);
        let mut pool = ThreadPool::new(2).unwrap();
        for tokens in [1, 4, 8] {
            let (x, mut y) = (numbers(tokens * 2304, 5), vec![0.0; tokens * 768]);
            let time = |_| {
                let start = std::time::Instant::now();
                matrix.borrow().run(&mut pool, &x, &mut y);
                start.elapsed().as_secs_f64() * 1e6
            };
            println!("{tokens} tokens: {:.1} us", (0..300).map(time).fold(f64::MAX, f64::min));
        }
    }
}
