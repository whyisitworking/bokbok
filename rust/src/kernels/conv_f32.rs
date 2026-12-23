//! Single-precision convolution: a NEON micro-kernel, or Apple's matrix unit where there is one.
use super::conv::{assert_reads_stay_in_halo, Conv, Output, TileKernel, ROWS};
use super::moments::Moments;
use crate::pool::ThreadPool;
use crate::tensor::{Rows, RowsMut, Tensor};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Time steps per tile: 8 x 12 sums fill 24 of the 32 vector registers. The last tile of a row computes only 4 or 8
/// if that is enough, which matters for the text model: a short sentence has a dozen tokens.
const STEPS: usize = 12;

/// Weights packed for the micro-kernel, `[out / 8][tap][in][8]`: eight output channels side by side.
#[derive(Clone, Copy)]
pub(crate) struct ConvWeights<'a> {
    pub packed: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub out_channels: usize,
    pub in_channels: usize,
    pub taps: usize,
    /// The same weights as `[tap][out][in]`, which is what Accelerate takes. Present if it is in use.
    #[cfg_attr(not(target_vendor = "apple"), expect(dead_code, reason = "only Accelerate reads it"))]
    pub row_major: Option<&'a [f32]>,
}

impl ConvWeights<'_> {
    /// The weight from input `i` to output `o` at tap `k`.
    pub fn at(&self, o: usize, i: usize, k: usize) -> f32 {
        self.packed[(((o / ROWS) * self.taps + k) * self.in_channels + i) * ROWS + o % ROWS]
    }

    /// The weights from input `i` to the four outputs from `4 * group` at tap `k`. Zero for outputs past the last.
    #[cfg(all(feature = "vulkan", not(all(feature = "metal", target_os = "macos"))))]
    pub fn four(&self, group: usize, i: usize, k: usize) -> &[f32; 4] {
        const GROUPS: usize = ROWS / 4;
        &self.packed.as_chunks().0
            [(((group / GROUPS) * self.taps + k) * self.in_channels + i) * GROUPS + group % GROUPS]
    }

    /// Unpacks to `[tap][out][in]`.
    pub fn to_row_major(self) -> Vec<f32> {
        let index = |k| (0..self.out_channels).flat_map(move |o| (0..self.in_channels).map(move |i| (o, i, k)));
        // `collect` does not know the length, and would leave a trail of outgrown buffers in the allocator.
        let mut weights = Vec::with_capacity(self.taps * self.out_channels * self.in_channels);
        weights.extend((0..self.taps).flat_map(index).map(|(o, i, k)| self.at(o, i, k)));
        weights
    }
}

impl Conv<'_, ConvWeights<'_>> {
    /// Computes the output into `y`, whose length decides how much is computed.
    pub fn run(&self, pool: &mut ThreadPool, x: &Tensor, y: &mut Tensor) {
        self.compute(pool, x, y, false);
    }

    /// Like [`Conv::run`], and returns the moments of the output.
    pub fn run_with_moments(&self, pool: &mut ThreadPool, x: &Tensor, y: &mut Tensor) -> Moments {
        self.compute(pool, x, y, true).unwrap_or_default()
    }

    fn compute(&self, pool: &mut ThreadPool, x: &Tensor, y: &mut Tensor, collect_moments: bool) -> Option<Moments> {
        let w = &self.weights;
        assert_eq!((x.channels(), y.channels()), (w.in_channels, w.out_channels), "convolution channels");
        #[cfg(target_vendor = "apple")]
        if let Some(row_major) = w.row_major {
            super::accelerate::convolve(self, row_major, x, y);
            return collect_moments.then(|| Moments::of(pool, y));
        }
        let tile = tile_function();
        self.compute_tiled(pool, x, y, collect_moments, tile)
    }

    fn compute_tiled(
        &self,
        pool: &mut ThreadPool,
        x: &Tensor,
        y: &mut Tensor,
        collect_moments: bool,
        tile: TileFunction,
    ) -> Option<Moments> {
        let w = &self.weights;
        assert!(w.taps > 0 && w.packed.len() >= w.out_channels.next_multiple_of(ROWS) * w.taps * w.in_channels);
        assert_reads_stay_in_halo(x.len(), y.len(), w.taps, self.dilation, self.pad, STEPS);
        let kernel = F32Kernel { conv: self, x, len: y.len(), tile };
        Output { bias: w.bias, epilogue: self.epilogue, collect_moments }.compute(pool, &kernel, y)
    }
}

/// `y = w * x` on the calling thread, for matrices made on the fly: `packed` is `[out / 8][in][8]`, with one output
/// per row of `y` and one input per row of `x`.
pub(super) fn multiply(packed: &[f32], x: Rows, y: &mut RowsMut) {
    let tile = tile_function();
    let block_len = x.count() * ROWS;
    let storage = x.storage();
    // The last tile may end in the halo.
    let reach = (x.count() - 1) * x.stride() + x.len().next_multiple_of(STEPS);
    assert!(reach <= storage.len(), "matrix product leaves the halo");
    let mut y: Vec<_> = y.iter_mut().collect();
    assert!(packed.len() >= y.len().div_ceil(ROWS) * block_len && y.iter().all(|y| y.len() == x.len()));
    for (weights, y) in packed.chunks_exact(block_len).zip(y.chunks_mut(ROWS)) {
        for time in (0..x.len()).step_by(STEPS) {
            let input = Input { start: storage[time..].as_ptr(), stride: x.stride(), channels: x.count(), dilation: 1 };
            // SAFETY: `reach` covers every read.
            let sums = unsafe { tile(weights, input, x.len() - time) };
            for (y, sums) in y.iter_mut().zip(&sums) {
                let steps = time..y.len().min(time + STEPS);
                y[steps.clone()].copy_from_slice(&sums[..steps.len()]);
            }
        }
    }
}

struct F32Kernel<'a> {
    conv: &'a Conv<'a, ConvWeights<'a>>,
    x: &'a Tensor,
    /// Length of the output.
    len: usize,
    tile: TileFunction,
}

impl TileKernel<STEPS> for F32Kernel<'_> {
    type TaskGuard = ();

    fn enter_task(&self) {}

    #[inline(always)]
    fn sums(&self, block: usize, time: usize) -> [[f32; STEPS]; ROWS] {
        let w = &self.conv.weights;
        let size = w.taps * w.in_channels * ROWS;
        let weights = &w.packed[block * size..][..size];
        let input = Input {
            start: self.x.element_ptr(time as isize - self.conv.pad as isize),
            stride: self.x.stride(),
            channels: w.in_channels,
            dilation: self.conv.dilation,
        };
        // SAFETY: `compute_tiled` checked that all reads stay within the tensor's rows and halos.
        unsafe { (self.tile)(weights, input, self.len - time) }
    }
}

/// The input window of a tile.
#[derive(Clone, Copy)]
struct Input {
    /// The first time step that the first tap reads, in the first channel.
    start: *const f32,
    stride: usize,
    channels: usize,
    dilation: usize,
}

/// Computes a tile, or as much of it as holds the given number of steps; the rest is zero.
type TileFunction = unsafe fn(&[f32], Input, usize) -> [[f32; STEPS]; ROWS];

/// The fastest micro-kernel for this CPU.
///
/// Cores differ: multiplying by one lane of a register saves loads and wins on Apple's cores, but runs at half
/// rate on Qualcomm's Oryon, where broadcasting each weight first is faster. So this times both, once.
fn tile_function() -> TileFunction {
    static FASTEST: OnceLock<TileFunction> = OnceLock::new();
    *FASTEST.get_or_init(|| match std::env::var("KT_KERNEL").as_deref() {
        Ok("lane") => tile_by_lane,
        Ok("dup") => tile_by_broadcast,
        _ => {
            let candidates: [TileFunction; 2] = [tile_by_lane, tile_by_broadcast];
            let mut best = [Duration::MAX; 2];
            for _ in 0..3 {
                for (best, tile) in best.iter_mut().zip(candidates) {
                    *best = time_tiles(tile).min(*best);
                }
            }
            candidates[usize::from(best[1] < best[0])]
        }
    })
}

/// Times a vocoder-sized convolution.
fn time_tiles(tile: TileFunction) -> Duration {
    const CHANNELS: usize = 48;
    const LEN: usize = 200 * STEPS;
    let scratch = crate::tensor::Scratch::new();
    let x = Tensor::from_rows(&scratch, CHANNELS, LEN, |_, row| row.fill(0.5));
    let packed = vec![0.01; CHANNELS * CHANNELS * 3];
    let weights = ConvWeights {
        packed: &packed,
        bias: None,
        out_channels: CHANNELS,
        in_channels: CHANNELS,
        taps: 3,
        row_major: None,
    };
    let conv = Conv::new(weights).pad(1);
    let kernel = F32Kernel { conv: &conv, x: &x, len: LEN, tile };
    let start = Instant::now();
    for i in 0..LEN / STEPS {
        std::hint::black_box(kernel.sums(i % (CHANNELS / ROWS), i * STEPS));
    }
    start.elapsed()
}

/// Both micro-kernels: for every tap and input channel, fused multiply-adds of up to 3 input vectors by 8 weights.
macro_rules! neon_tile {
    ($(#[$doc:meta])* $name:ident, |$weights:ident| $load:expr, $multiply:ident) => {
        $(#[$doc])*
        /// # Safety
        /// Every step read, `start + tap * dilation + channel * stride + (0..12)`, must be inside one allocation.
        unsafe fn $name(weights: &[f32], input: Input, steps: usize) -> [[f32; STEPS]; ROWS] {
            use std::arch::aarch64::*;

            #[inline(always)]
            unsafe fn sums<const VECTORS: usize>(weights: &[f32], input: Input) -> [[f32; STEPS]; ROWS] {
                // SAFETY: input reads are the caller's promise; weights are read eight at a time from a slice cut
                // into chunks of eight; NEON is part of the baseline.
                unsafe {
                    let mut sums = [[vdupq_n_f32(0.0); VECTORS]; ROWS];
                    for (tap, weights) in weights.chunks_exact(input.channels * ROWS).enumerate() {
                        let mut x = input.start.add(tap * input.dilation);
                        for $weights in weights.as_chunks::<ROWS>().0 {
                            let steps: [_; VECTORS] = std::array::from_fn(|i| vld1q_f32(x.add(4 * i)));
                            let w = $load;
                            $multiply!(sums, steps, w, 0 1 2 3 4 5 6 7);
                            // Wrapping: after the last channel this points past the window, and is not used.
                            x = x.wrapping_add(input.stride);
                        }
                    }
                    sums.map(|row| {
                        let mut out = [0.0; STEPS];
                        row.iter().zip(out.as_chunks_mut::<4>().0).for_each(|(v, out)| vst1q_f32(out.as_mut_ptr(), *v));
                        out
                    })
                }
            }

            /// Four steps. Eight sums are too few to keep a core busy, as each has to wait for its last multiply-add, so
            /// even and odd input channels have sums of their own. (One function for both cases makes the compiler keep
            /// the sums of the full tile in memory.)
            #[inline(always)]
            unsafe fn four_steps(weights: &[f32], input: Input) -> [[f32; STEPS]; ROWS] {
                // SAFETY: as above.
                unsafe {
                    let mut even = [[vdupq_n_f32(0.0)]; ROWS];
                    let mut odd = even;
                    for (tap, weights) in weights.chunks_exact(input.channels * ROWS).enumerate() {
                        let mut x = input.start.add(tap * input.dilation);
                        let (pairs, last) = weights.as_chunks::<ROWS>().0.as_chunks::<2>();
                        for [first, second] in pairs {
                            let steps = [vld1q_f32(x)];
                            let $weights = first;
                            let w = $load;
                            $multiply!(even, steps, w, 0 1 2 3 4 5 6 7);
                            let steps = [vld1q_f32(x.add(input.stride))];
                            let $weights = second;
                            let w = $load;
                            $multiply!(odd, steps, w, 0 1 2 3 4 5 6 7);
                            // Wrapping: as above.
                            x = x.wrapping_add(2 * input.stride);
                        }
                        for $weights in last {
                            let steps = [vld1q_f32(x)];
                            let w = $load;
                            $multiply!(even, steps, w, 0 1 2 3 4 5 6 7);
                        }
                    }
                    std::array::from_fn(|row| {
                        let mut out = [0.0; STEPS];
                        vst1q_f32(out.as_mut_ptr(), vaddq_f32(even[row][0], odd[row][0]));
                        out
                    })
                }
            }

            // SAFETY: passed on to the caller.
            unsafe {
                match steps {
                    0..=4 => four_steps(weights, input),
                    5..=8 => sums::<2>(weights, input),
                    _ => sums::<3>(weights, input),
                }
            }
        }
    };
}

macro_rules! by_lane {
    ($sums:ident, $steps:ident, $w:ident, $($row:literal)+) => {$(
        for (sum, x) in $sums[$row].iter_mut().zip($steps) {
            *sum = vfmaq_laneq_f32::<{ $row % 4 }>(*sum, x, $w[$row / 4]);
        }
    )+};
}

macro_rules! by_broadcast {
    ($sums:ident, $steps:ident, $w:ident, $($row:literal)+) => {$(
        let w = vld1q_dup_f32(&$w[$row]);
        for (sum, x) in $sums[$row].iter_mut().zip($steps) {
            *sum = vfmaq_f32(*sum, x, w);
        }
    )+};
}

neon_tile! {
    /// Multiplies by one lane of a weight register.
    tile_by_lane, |w| [vld1q_f32(w.as_ptr()), vld1q_f32(w.as_ptr().add(4))], by_lane
}

neon_tile! {
    /// Broadcasts each weight to a register of its own.
    tile_by_broadcast, |w| w, by_broadcast
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::conv::{Residual, Scale};
    use super::*;
    use crate::tensor::Scratch;

    /// Deterministic, roughly normal noise.
    pub struct Noise(pub u64);

    impl Noise {
        pub fn next(&mut self) -> f32 {
            let uniform = |state: &mut u64| {
                *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (*state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            };
            (0..12).map(|_| uniform(&mut self.0)).sum()
        }

        pub fn tensor(&mut self, scratch: &Scratch, channels: usize, len: usize) -> Tensor {
            Tensor::from_rows(scratch, channels, len, |_, row| row.fill_with(|| self.next()))
        }

        pub fn weights(&mut self, out_channels: usize, in_channels: usize, taps: usize) -> Vec<f32> {
            let scale = 1.0 / ((in_channels * taps) as f32).sqrt();
            let mut packed = vec![0.0; out_channels.next_multiple_of(ROWS) * in_channels * taps];
            packed.fill_with(|| self.next() * scale);
            packed
        }
    }

    /// The definition of a convolution, in double precision.
    pub fn reference(conv: &Conv<ConvWeights>, x: &Tensor, before: &Tensor) -> Vec<Vec<f64>> {
        let w = &conv.weights;
        let output = |o: usize, t: usize| {
            let mut sum = w.bias.map_or(0.0, |bias| f64::from(bias[o]));
            for k in 0..w.taps {
                if let Some(t) = (t + k * conv.dilation).checked_sub(conv.pad).filter(|&t| t < x.len()) {
                    sum += (0..w.in_channels).map(|i| f64::from(w.at(o, i, k)) * f64::from(x.row(i)[t])).sum::<f64>();
                }
            }
            sum += match conv.epilogue.residual {
                Residual::None => 0.0,
                Residual::InPlace => f64::from(before.row(o)[t]),
                Residual::Add(r) => f64::from(r.row(o)[t]),
            };
            match conv.epilogue.scale {
                Scale::One => sum,
                Scale::Times(s) => sum * f64::from(s),
                Scale::Over(s) => sum / f64::from(s),
            }
        };
        (0..w.out_channels).map(|o| (0..before.len()).map(|t| output(o, t)).collect()).collect()
    }

    /// Root-mean-square error relative to the reference.
    pub fn relative_error(y: &Tensor, reference: &[Vec<f64>]) -> f64 {
        let (mut error, mut power) = (0.0, 0.0);
        for (row, reference) in y.rows().zip(reference) {
            for (&y, r) in row.iter().zip(reference) {
                error += (f64::from(y) - r).powi(2);
                power += r * r;
            }
        }
        (error / power).sqrt()
    }

    #[test]
    fn matches_the_definition_for_every_shape_the_model_uses() {
        // out, in, taps, dilation, pad, input length, output length
        let shapes = [
            (48, 48, 3, 1, 1, 1000, 1000),
            (48, 48, 11, 5, 25, 997, 997),
            (96, 96, 7, 3, 9, 333, 333),
            (22, 48, 7, 1, 3, 661, 661),
            (96, 192, 2, 1, 1, 52, 53),
            (96, 132, 2, 1, 0, 101, 100),
            (768, 128, 1, 1, 0, 37, 37),
            (1, 128, 1, 1, 0, 5, 5),
            (50, 256, 1, 1, 0, 1, 1),
        ];
        let scratch = Scratch::new();
        let mut noise = Noise(1);
        for threads in [1, 4] {
            let mut pool = ThreadPool::new(threads).unwrap();
            for (n, &(out, input, taps, dilation, pad, input_len, len)) in shapes.iter().enumerate() {
                let packed = noise.weights(out, input, taps);
                let bias: Vec<f32> = (0..out).map(|_| noise.next()).collect();
                let weights = ConvWeights {
                    packed: &packed,
                    bias: Some(&bias),
                    out_channels: out,
                    in_channels: input,
                    taps,
                    row_major: None,
                };
                let (x, before) = (noise.tensor(&scratch, input, input_len), noise.tensor(&scratch, out, len));
                let residual = [Residual::None, Residual::Add(&before), Residual::InPlace][n % 3];
                let scale = [Scale::One, Scale::Times(0.5), Scale::Over(1.5)][n / 3];
                let conv = Conv::new(weights).pad(pad).dilation(dilation).residual(residual).scale(scale);
                let expected = reference(&conv, &x, &before);
                let row_major = weights.to_row_major();
                let accelerated = Conv { weights: ConvWeights { row_major: Some(&row_major), ..weights }, ..conv };

                for (name, tile) in [("lane", tile_by_lane as TileFunction), ("broadcast", tile_by_broadcast)] {
                    let mut y = Tensor::from_rows(&scratch, out, len, |c, row| row.copy_from_slice(before.row(c)));
                    let moments = conv.compute_tiled(&mut pool, &x, &mut y, true, tile).unwrap();
                    let error = relative_error(&y, &expected);
                    assert!(error < 2e-6, "{name}, shape {n}: {error:e}");
                    let direct = Moments::of(&mut pool, &y);
                    for (a, b) in moments.normalizers(1e-5).zip(direct.normalizers(1e-5)) {
                        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 / b.1 - 1.0).abs() < 1e-6);
                    }
                }
                let mut y = Tensor::from_rows(&scratch, out, len, |c, row| row.copy_from_slice(before.row(c)));
                accelerated.run(&mut pool, &x, &mut y);
                let error = relative_error(&y, &expected);
                assert!(error < 2e-6, "accelerated, shape {n}: {error:e}");
            }
        }
    }

    #[test]
    fn matches_the_definition_for_every_length_of_the_last_tile() {
        let scratch = Scratch::new();
        let mut noise = Noise(2);
        let mut pool = ThreadPool::new(1).unwrap();
        // An odd and an even number of inputs, which the narrowest tile takes in pairs.
        for (input, taps, pad) in [(33, 1, 0), (32, 3, 1)] {
            let packed = noise.weights(20, input, taps);
            let weights = ConvWeights {
                packed: &packed,
                bias: None,
                out_channels: 20,
                in_channels: input,
                taps,
                row_major: None,
            };
            let conv = Conv::new(weights).pad(pad);
            for len in 1..=2 * STEPS {
                let x = noise.tensor(&scratch, input, len);
                let mut y = Tensor::new(&scratch, 20, len);
                let expected = reference(&conv, &x, &y);
                for (name, tile) in [("lane", tile_by_lane as TileFunction), ("broadcast", tile_by_broadcast)] {
                    conv.compute_tiled(&mut pool, &x, &mut y, false, tile);
                    let error = relative_error(&y, &expected);
                    assert!(error < 1e-6, "{name}, {input} inputs, {len} steps: {error:e}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "halo")]
    fn refuses_to_read_outside_the_halo() {
        let scratch = Scratch::new();
        let packed = vec![0.0; 8 * 40];
        let weights =
            ConvWeights { packed: &packed, bias: None, out_channels: 8, in_channels: 1, taps: 40, row_major: None };
        let (x, mut y) = (Tensor::new(&scratch, 1, 10), Tensor::new(&scratch, 8, 100));
        Conv::new(weights).dilation(3).run(&mut ThreadPool::new(1).unwrap(), &x, &mut y);
    }
}
