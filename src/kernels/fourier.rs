//! Long convolutions in half precision through short Fourier transforms.
//!
//! The input is cut into overlapping pieces of [`N`] steps. A piece is transformed, every frequency is multiplied by a
//! matrix of its own, and the result is transformed back; the first `N - taps + 1` steps of it are outputs. Seven or
//! eleven taps then cost about two multiplications per output and pair of channels, and the result is more accurate,
//! as fewer halves are summed.
//!
//! Two channels share a complex transform. A complex product takes three real ones, so there are [`PARTS`] real matrices:
//! two for the lowest and the highest frequency, which are real, and three for each one between.
use super::conv::ROWS;
use super::conv_half::{tile, FlushSubnormals, HalfWeights, STEPS};
use super::matmul_half::TERMS;
use crate::cpu;
use crate::pool::ThreadPool;
use crate::simd::F32x4;
use crate::tensor::{Tensor, PAD};
use std::cell::RefCell;
use std::ops::{Add, Mul, Sub};

/// Steps of a transform.
const N: usize = 32;
const PARTS: usize = 2 + 3 * (N / 2 - 1);
/// Pieces transformed at once.
const LANES: usize = 8;

/// A convolution with as many outputs as inputs that looks as far ahead as back.
pub(crate) struct FourierConv {
    /// `[part][output / 8][input][8]`.
    matrices: Vec<u16>,
    bias: Vec<f32>,
    channels: usize,
    taps: usize,
}

/// A thread's memory: `[part][channel][piece]` before and after the matrices.
#[derive(Default)]
struct Room {
    before: Vec<u16>,
    after: Vec<f32>,
}
thread_local!(static ROOM: RefCell<Room> = RefCell::default());

impl FourierConv {
    pub fn new(weights: HalfWeights) -> Self {
        let (channels, taps) = (weights.in_channels, weights.taps);
        assert!(weights.out_channels == channels && channels.is_multiple_of(ROWS), "{channels} channels");
        assert!(taps % 2 == 1 && taps < N, "{taps} taps");
        let row = channels * ROWS;
        let mut singles = vec![0.0; channels * channels * taps];
        to_singles(&weights.packed[..singles.len()], &mut singles);
        // Of the transform c + id of the taps: c, c + d and d - c.
        let factors = |part: usize| {
            let frequency = [0, N / 2].get(part).copied().unwrap_or((part + 1) / 3);
            move |tap: usize| {
                let angle = std::f64::consts::TAU * (frequency * tap % N) as f64 / N as f64;
                let (c, d) = (angle.cos(), -angle.sin());
                if part < 2 {
                    c
                } else {
                    [c, c + d, d - c][(part + 1) % 3]
                }
            }
        };
        let mut matrices = Vec::with_capacity(PARTS * channels * channels);
        let mut sums = vec![0.0f32; row];
        for part in 0..PARTS {
            let factor = factors(part);
            for block in singles.chunks_exact(taps * row) {
                sums.fill(0.0);
                for (tap, weights) in block.chunks_exact(row).enumerate() {
                    let factor = factor(tap) as f32;
                    sums.iter_mut().zip(weights).for_each(|(sum, w)| *sum += factor * w);
                }
                matrices.extend(sums.as_chunks::<4>().0.iter().flat_map(|x| F32x4::load(x).to_half()));
            }
        }
        let bias = weights.bias.map_or_else(|| vec![0.0; channels], <[f32]>::to_vec);
        Self { matrices, bias, channels, taps }
    }

    /// `y = conv(x)`, or `y += conv(x)` with `add`.
    pub fn run(&self, pool: &mut ThreadPool, x: &Tensor, y: &mut Tensor, dilation: usize, add: bool) {
        assert!(cpu::has_fp16(), "this CPU has no half-precision arithmetic");
        assert_eq!((x.channels(), y.channels(), x.len()), (self.channels, self.channels, y.len()), "convolution shape");
        assert!(dilation > 0 && self.taps / 2 * dilation <= PAD, "convolution leaves the halo");
        let (len, new) = (y.len(), N - self.taps + 1);
        // With a dilation, every so many steps form a sequence of their own. A piece is where its outputs start.
        let pieces: Vec<usize> = (0..dilation).flat_map(|first| (first..len).step_by(new * dilation)).collect();
        // Few enough that a task's numbers stay in the cache.
        let span = if self.channels > 128 { 2 * STEPS } else { STEPS };
        let shared = y.shared();
        pool.for_each(pieces.len().div_ceil(span), |task| {
            let pieces = &pieces[task * span..pieces.len().min((task + 1) * span)];
            let width = pieces.len().next_multiple_of(STEPS);
            let size = PARTS * self.channels * width;
            ROOM.with_borrow_mut(|room| {
                if room.before.len() < size {
                    room.before.resize(size, 0);
                    room.after.resize(size, 0.0);
                }
                let (before, after) = (&mut room.before[..size], &mut room.after[..size]);
                self.forward(x, pieces, width, dilation, before);
                self.multiply(before, after, width);
                self.back(after, pieces, width, |c, start, values| {
                    for (t, value) in (start..len).step_by(dilation).zip(values) {
                        // SAFETY: every step of a channel belongs to one piece, and the slice ends here.
                        let y = unsafe { &mut shared.slice_mut(c, t..t + 1)[0] };
                        *y = if add { *y + value } else { *value };
                    }
                });
            });
        });
    }

    /// The parts are scaled so that they fit into halves.
    fn forward(&self, x: &Tensor, pieces: &[usize], width: usize, dilation: usize, out: &mut [u16]) {
        for pair in 0..self.channels / 2 {
            let rows = [2 * pair, 2 * pair + 1].map(|c| x.padded_row(c));
            for (group, pieces) in pieces.chunks(LANES).enumerate() {
                let load = |row: &[f32]| {
                    let mut steps = [[0.0; LANES]; N];
                    for (lane, piece) in pieces.iter().enumerate() {
                        // Behind the halo there is nothing but zeros.
                        let values = row[PAD + piece - self.taps / 2 * dilation..].iter().step_by(dilation);
                        steps.iter_mut().zip(values).for_each(|(step, x)| step[lane] = *x);
                    }
                    steps.map(|step| Lanes::load(&step))
                };
                let (mut re, mut im) = (load(rows[0]), load(rows[1]));
                transform(&mut re, &mut im);
                let mut put = |part: usize, values: [Lanes; 2]| {
                    for (second, value) in values.into_iter().enumerate() {
                        let at = (part * self.channels + 2 * pair + second) * width + group * LANES;
                        value.store_halves(&mut out[at..at + LANES]);
                    }
                };
                let (whole, half) = (Lanes::splat(1.0 / 8.0), Lanes::splat(1.0 / 16.0));
                put(0, [re[0] * whole, im[0] * whole]);
                put(1, [re[N / 2] * whole, im[N / 2] * whole]);
                for k in 1..N / 2 {
                    // The two real signals' own transforms, a + ib and c + id.
                    let (p, q, r, s) = (re[k] * half, re[N - k] * half, im[k] * half, im[N - k] * half);
                    let (a, b, c, d) = (p + q, r - s, r + s, q - p);
                    put(3 * k - 1, [a + b, c + d]);
                    put(3 * k, [a, c]);
                    put(3 * k + 1, [b, d]);
                }
            }
        }
    }

    fn multiply(&self, before: &[u16], after: &mut [f32], width: usize) {
        let _guard = FlushSubnormals::enter();
        let (part, block) = (self.channels * width, self.channels * ROWS);
        let matrices = self.matrices.chunks_exact(self.channels * self.channels);
        for ((matrix, x), y) in matrices.zip(before.chunks_exact(part)).zip(after.chunks_exact_mut(part)) {
            for (weights, y) in matrix.chunks_exact(block).zip(y.chunks_exact_mut(ROWS * width)) {
                for first in (0..width).step_by(STEPS) {
                    // SAFETY: `run` checked the CPU. The tile reads `STEPS` numbers of each of the `channels` rows of `x`,
                    // which are `width` long, a multiple of `STEPS`.
                    let sums = unsafe { tile::<TERMS>(weights, x[first..].as_ptr(), width, self.channels, 1) };
                    for (y, sums) in y.chunks_exact_mut(width).zip(&sums) {
                        y[first..first + STEPS].copy_from_slice(sums);
                    }
                }
            }
        }
    }

    /// Calls `write(channel, piece, its outputs)`.
    fn back(&self, from: &[f32], pieces: &[usize], width: usize, write: impl Fn(usize, usize, &[f32])) {
        let new = N - self.taps + 1;
        let scale = Lanes::splat(8.0 / N as f32);
        for pair in 0..self.channels / 2 {
            for (group, pieces) in pieces.chunks(LANES).enumerate() {
                let get = |part: usize| {
                    [0, 1].map(|second| {
                        let at = (part * self.channels + 2 * pair + second) * width + group * LANES;
                        Lanes::from_slice(&from[at..at + LANES]) * scale
                    })
                };
                let (mut re, mut im) = ([Lanes::splat(0.0); N], [Lanes::splat(0.0); N]);
                [re[0], im[0]] = get(0);
                [re[N / 2], im[N / 2]] = get(1);
                for k in 1..N / 2 {
                    let ([p, t], [q, u], [r, v]) = (get(3 * k - 1), get(3 * k), get(3 * k + 1));
                    let (a, b, c, d) = (p + r, p - q, t + v, t - u);
                    // The first signal plus i times the second, and the same for the mirrored frequency.
                    (re[k], im[k]) = (a - d, b + c);
                    (re[N - k], im[N - k]) = (a + d, c - b);
                }
                // The way back is the way there with both parts swapped.
                transform(&mut im, &mut re);
                for (second, steps) in [re, im].into_iter().enumerate() {
                    let c = 2 * pair + second;
                    let steps = steps.map(|step| (step + Lanes::splat(self.bias[c])).to_array());
                    for (lane, piece) in pieces.iter().enumerate() {
                        let values: [f32; N] = std::array::from_fn(|t| steps[t][lane]);
                        write(c, *piece, &values[..new]);
                    }
                }
            }
        }
    }
}

fn to_singles(halves: &[u16], singles: &mut [f32]) {
    let (halves, singles) = (halves.as_chunks::<4>().0, singles.as_chunks_mut::<4>().0);
    halves.iter().zip(singles).for_each(|(h, s)| F32x4::from_half(h).store(s));
}

/// A number of each of [`LANES`] pieces.
#[derive(Clone, Copy)]
struct Lanes(F32x4, F32x4);

impl Lanes {
    #[inline(always)]
    fn splat(x: f32) -> Self {
        Self(F32x4::splat(x), F32x4::splat(x))
    }

    #[inline(always)]
    fn load(x: &[f32; LANES]) -> Self {
        Self::from_slice(x)
    }

    #[inline(always)]
    fn from_slice(x: &[f32]) -> Self {
        let x = x.as_chunks::<4>().0;
        Self(F32x4::load(&x[0]), F32x4::load(&x[1]))
    }

    #[inline(always)]
    fn to_array(self) -> [f32; LANES] {
        let mut x = [0.0; LANES];
        let halves = x.as_chunks_mut::<4>().0;
        self.0.store(&mut halves[0]);
        self.1.store(&mut halves[1]);
        x
    }

    #[inline(always)]
    fn store_halves(self, out: &mut [u16]) {
        out[..4].copy_from_slice(&self.0.to_half());
        out[4..8].copy_from_slice(&self.1.to_half());
    }

    /// `(self + i im) * (c + i s)`.
    #[inline(always)]
    fn turned(self, im: Self, (c, s): (f32, f32)) -> (Self, Self) {
        let (c, s) = (F32x4::splat(c), F32x4::splat(s));
        let re_of = |re: F32x4, im: F32x4| (re * c).sub_mul(im, s);
        let im_of = |re: F32x4, im: F32x4| (re * s).add_mul(im, c);
        (Self(re_of(self.0, im.0), re_of(self.1, im.1)), Self(im_of(self.0, im.0), im_of(self.1, im.1)))
    }
}

impl Add for Lanes {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0, self.1 + other.1)
    }
}

impl Sub for Lanes {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self(self.0 - other.0, self.1 - other.1)
    }
}

impl Mul for Lanes {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self(self.0 * other.0, self.1 * other.1)
    }
}

/// The Fourier transform of [`N`] complex numbers: two rounds that split by four, then one that splits by two.
#[inline(always)]
fn transform(re: &mut [Lanes; N], im: &mut [Lanes; N]) {
    let zero = [Lanes::splat(0.0); N];
    let (mut a_re, mut a_im, mut b_re, mut b_im) = (zero, zero, zero, zero);
    split_by_four::<8, 1>(re, im, &mut a_re, &mut a_im);
    split_by_four::<2, 4>(&a_re, &a_im, &mut b_re, &mut b_im);
    for (x, b) in [(re, b_re), (im, b_im)] {
        for i in 0..N / 2 {
            (x[i], x[i + N / 2]) = (b[i] + b[i + N / 2], b[i] - b[i + N / 2]);
        }
    }
}

/// A round of the transform after Stockham, for `STRIDE` transforms of `4 * QUARTER` numbers each.
#[inline(always)]
fn split_by_four<const QUARTER: usize, const STRIDE: usize>(
    re: &[Lanes; N],
    im: &[Lanes; N],
    out_re: &mut [Lanes; N],
    out_im: &mut [Lanes; N],
) {
    let step = STRIDE * QUARTER;
    for (p, q) in (0..QUARTER).flat_map(|p| (0..STRIDE).map(move |q| (p, q))) {
        let at = q + STRIDE * p;
        let sum = |x: &[Lanes; N], i: usize| x[i] + x[i + 2 * step];
        let difference = |x: &[Lanes; N], i: usize| x[i] - x[i + 2 * step];
        let (a_re, a_im, b_re, b_im) = (sum(re, at), sum(im, at), difference(re, at), difference(im, at));
        let (c_re, c_im) = (sum(re, at + step), sum(im, at + step));
        let (d_re, d_im) = (difference(re, at + step), difference(im, at + step));
        let to = q + STRIDE * 4 * p;
        (out_re[to], out_im[to]) = (a_re + c_re, a_im + c_im);
        let results = [(b_re + d_im, b_im - d_re), (a_re - c_re, a_im - c_im), (b_re - d_im, b_im + d_re)];
        for (j, (re, im)) in (1..).zip(results) {
            let turn = TURNS[j * p * (N / (4 * QUARTER))];
            (out_re[to + j * STRIDE], out_im[to + j * STRIDE]) = if p == 0 { (re, im) } else { re.turned(im, turn) };
        }
    }
}

/// Cosine and sine of `-2 pi k / N`.
const TURNS: [(f32, f32); N] = {
    const COSINES: [f32; 9] =
        [1.0, 0.980_785_25, 0.923_879_5, 0.831_469_6, 0.707_106_77, 0.555_570_24, 0.382_683_43, 0.195_090_32, 0.0];
    let mut turns = [(0.0, 0.0); N];
    let mut k = 0;
    while k < N {
        let (c, s) = (COSINES[k % 8], COSINES[8 - k % 8]);
        turns[k] = match k / 8 {
            0 => (c, -s),
            1 => (-s, -c),
            2 => (-c, s),
            _ => (s, c),
        };
        k += 1;
    }
    turns
};

#[cfg(test)]
mod tests {
    use super::super::conv_f32::tests::Noise;
    use super::super::half;
    use super::*;
    use crate::tensor::Scratch;

    #[test]
    fn fourier_matches_direct() {
        if !cpu::has_fp16() {
            return;
        }
        let (scratch, mut noise) = (Scratch::new(), Noise(3));
        let mut pool = ThreadPool::new(3).unwrap();
        let channels = 16;
        for taps in [7, 11] {
            let weights = noise.weights(channels, channels, taps);
            let packed: Vec<u16> = weights.iter().map(|w| half::from_f32(*w)).collect();
            let bias: Vec<f32> = (0..channels).map(|o| o as f32 * 0.1).collect();
            let shape =
                HalfWeights { packed: &packed, bias: Some(&bias), out_channels: channels, in_channels: channels, taps };
            let conv = FourierConv::new(shape);
            for (dilation, len) in [1, 3, 5].into_iter().flat_map(|d| [1, 15, 300, 1001].map(|len| (d, len))) {
                let x = noise.tensor(&scratch, channels, len);
                for add in [false, true] {
                    let before = noise.tensor(&scratch, channels, len);
                    let mut y = Tensor::new(&scratch, channels, len);
                    y.copy_rows(0, &before);
                    conv.run(&mut pool, &x, &mut y, dilation, add);
                    let (mut signal, mut error) = (0.0, 0.0);
                    for o in 0..channels {
                        for t in 0..len {
                            let mut sum = f64::from(bias[o]) + if add { f64::from(before.row(o)[t]) } else { 0.0 };
                            for (k, i) in (0..taps).flat_map(|k| (0..channels).map(move |i| (k, i))) {
                                let at = (t + k * dilation).checked_sub(taps / 2 * dilation);
                                let x = at.and_then(|at| x.row(i).get(at)).copied().unwrap_or(0.0);
                                let w = half::to_f32(packed[((o / 8 * taps + k) * channels + i) * 8 + o % 8]);
                                sum += f64::from(w) * f64::from(x);
                            }
                            signal += sum * sum;
                            error += (sum - f64::from(y.row(o)[t])).powi(2);
                        }
                    }
                    let snr = 10.0 * (signal / error).log10();
                    assert!(snr > 60.0, "{taps} taps, dilation {dilation}, {len} steps, {add}: {snr:.1} dB");
                }
            }
        }
    }
}
