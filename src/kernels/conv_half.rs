//! Half-precision convolution, for the vocoder in the faster modes.
//!
//! Halves fit eight to a register, twice as many as singles, but have only 11 bits of precision. So partial
//! sums stay in halves for just [`TERMS_PER_FLUSH`] terms before they are added to single-precision totals,
//! which keeps the error near that of rounding the inputs.
use super::conv::{assert_reads_stay_in_halo, Conv, Output, TileKernel, ROWS};
use super::moments::Moments;
use crate::cpu;
use crate::pool::ThreadPool;
use crate::tensor::Tensor;

/// Time steps per tile: 8 x 24 half-precision sums fill 24 of the 32 vector registers.
pub(super) const STEPS: usize = 24;

/// Terms of a convolution summed in half precision before moving to single precision.
const TERMS_PER_FLUSH: usize = 16;

/// Half-precision weights, packed like [`super::ConvWeights`]; the bias stays in single precision.
#[derive(Clone, Copy)]
pub(crate) struct HalfWeights<'a> {
    pub packed: &'a [u16],
    pub bias: Option<&'a [f32]>,
    pub out_channels: usize,
    pub in_channels: usize,
    pub taps: usize,
}

impl Conv<'_, HalfWeights<'_>> {
    /// Computes the output into `y`, whose length decides how much is computed.
    ///
    /// # Panics
    /// If the CPU lacks half-precision arithmetic.
    pub fn run(&self, pool: &mut ThreadPool, x: &Tensor<u16>, y: &mut Tensor) {
        self.compute::<TERMS_PER_FLUSH, true>(pool, x, y, false);
    }

    /// Like [`Conv::run`], and returns the moments of the output.
    pub fn run_with_moments(&self, pool: &mut ThreadPool, x: &Tensor<u16>, y: &mut Tensor) -> Moments {
        self.compute::<TERMS_PER_FLUSH, true>(pool, x, y, true).unwrap_or_default()
    }

    /// Like [`Conv::run`], but without treating subnormal numbers as zero, which costs networks with small activations up to
    /// 11 dB.
    #[cfg(feature = "chatterbox")]
    pub fn run_precisely(&self, pool: &mut ThreadPool, x: &Tensor<u16>, y: &mut Tensor) {
        self.compute::<TERMS_PER_FLUSH, false>(pool, x, y, false);
    }

    /// With partial sums of `TERMS` terms in half precision. `FLUSH` treats subnormal numbers as zero.
    pub(super) fn compute<const TERMS: usize, const FLUSH: bool>(
        &self,
        pool: &mut ThreadPool,
        x: &Tensor<u16>,
        y: &mut Tensor,
        collect_moments: bool,
    ) -> Option<Moments> {
        let w = &self.weights;
        assert!(cpu::has_fp16(), "this CPU has no half-precision arithmetic");
        assert_eq!((x.channels(), y.channels()), (w.in_channels, w.out_channels), "convolution channels");
        assert!(w.taps > 0 && w.packed.len() >= w.out_channels.next_multiple_of(ROWS) * w.taps * w.in_channels);
        assert_reads_stay_in_halo(x.len(), y.len(), w.taps, self.dilation, self.pad, STEPS);
        let kernel = HalfKernel::<TERMS, FLUSH> { conv: self, x };
        Output { bias: w.bias, epilogue: self.epilogue, collect_moments }.compute(pool, &kernel, y)
    }
}

/// Exists only after `compute` checked the CPU and the reads.
struct HalfKernel<'a, const TERMS: usize, const FLUSH: bool> {
    conv: &'a Conv<'a, HalfWeights<'a>>,
    x: &'a Tensor<u16>,
}

impl<const TERMS: usize, const FLUSH: bool> TileKernel<STEPS> for HalfKernel<'_, TERMS, FLUSH> {
    type TaskGuard = Option<FlushSubnormals>;

    fn enter_task(&self) -> Option<FlushSubnormals> {
        FLUSH.then(FlushSubnormals::enter)
    }

    #[inline(always)]
    fn sums(&self, block: usize, time: usize) -> [[f32; STEPS]; ROWS] {
        let w = &self.conv.weights;
        let size = w.taps * w.in_channels * ROWS;
        let weights = &w.packed[block * size..][..size];
        let start = self.x.element_ptr(time as isize - self.conv.pad as isize);
        // SAFETY: `compute` checked that the CPU has the instructions, and that all reads stay within the
        // tensor's rows and halos.
        unsafe { tile::<TERMS>(weights, start, self.x.stride(), w.in_channels, self.conv.dilation) }
    }
}

/// Makes this thread treat subnormal halves as zero until dropped.
///
/// Halves turn subnormal below 6e-5, which real activations reach, and some cores take a slow path for them.
/// What is lost is smaller than the rounding error of the format. Rust code may run in this mode because it only
/// affects arithmetic on halves, which the compiler never generates here.
struct FlushSubnormals {
    previous: u64,
}

impl FlushSubnormals {
    fn enter() -> Self {
        /// FPCR.FZ16: flush-to-zero for half precision only; other arithmetic is unaffected.
        const FZ16: u64 = 1 << 19;
        let previous: u64;
        // SAFETY: changes only how this thread's half-precision instructions treat subnormals, and `drop`
        // restores the register.
        unsafe {
            std::arch::asm!("mrs {}, fpcr", out(reg) previous, options(nomem, nostack, preserves_flags));
            std::arch::asm!("msr fpcr, {}", in(reg) previous | FZ16, options(nomem, nostack, preserves_flags));
        }
        Self { previous }
    }
}

impl Drop for FlushSubnormals {
    fn drop(&mut self) {
        // SAFETY: restores the value read in `enter`.
        unsafe { std::arch::asm!("msr fpcr, {}", in(reg) self.previous, options(nomem, nostack, preserves_flags)) }
    }
}

/// `sums[row][column] += steps[column] * weights[row]` in half precision, for 8 rows of 3 registers.
///
/// Written as assembly because the intrinsics need the unstable `f16` type. The registers are left to the
/// compiler, except that indexed multiplies can only take the weights from v0-v15.
macro_rules! multiply_add_halves {
    ($sums:ident, $steps:ident, $weights:ident; $($name:ident = $row:literal, $column:literal;)+) => {
        std::arch::asm!(
            $(concat!("fmla {", stringify!($name), ":v}.8h, {x", $column, ":v}.8h, {w:v}.h[", $row, "]"),)+
            $($name = inout(vreg) $sums[$row][$column],)+
            x0 = in(vreg) $steps[0],
            x1 = in(vreg) $steps[1],
            x2 = in(vreg) $steps[2],
            w = in(vreg_low16) $weights,
            // Not `pure`: the result depends on the mode set by `FlushSubnormals`.
            options(nomem, nostack),
        )
    };
}

/// # Safety
/// The CPU must have FEAT_FP16, and every step read, `start + tap * dilation + channel * stride + (0..24)`, must
/// be inside one allocation.
#[target_feature(enable = "neon,fp16")]
pub(super) unsafe fn tile<const TERMS: usize>(
    weights: &[u16],
    start: *const u16,
    stride: usize,
    in_channels: usize,
    dilation: usize,
) -> [[f32; STEPS]; ROWS] {
    use std::arch::aarch64::*;
    let zero = vdupq_n_u16(0);
    let mut totals = [[0.0; STEPS]; ROWS];
    let mut sums = [[zero; STEPS / 8]; ROWS];
    let mut terms = 0;
    for (tap, weights) in weights.chunks_exact(in_channels * ROWS).enumerate() {
        // SAFETY: the caller's promise about reads.
        let mut x = unsafe { start.add(tap * dilation) };
        for w in weights.as_chunks::<ROWS>().0 {
            // SAFETY: input reads are the caller's promise, the weights are eight halves, and the CPU has the
            // instructions.
            unsafe {
                let steps = [vld1q_u16(x), vld1q_u16(x.add(8)), vld1q_u16(x.add(16))];
                let w = vld1q_u16(w.as_ptr());
                multiply_add_halves!(sums, steps, w;
                    a = 0, 0; b = 0, 1; c = 0, 2;
                    d = 1, 0; e = 1, 1; f = 1, 2;
                    g = 2, 0; h = 2, 1; i = 2, 2;
                    j = 3, 0; k = 3, 1; l = 3, 2;
                    m = 4, 0; n = 4, 1; o = 4, 2;
                    p = 5, 0; q = 5, 1; r = 5, 2;
                    s = 6, 0; t = 6, 1; u = 6, 2;
                    v = 7, 0; y = 7, 1; z = 7, 2;
                );
            }
            // Wrapping: after the last channel this points past the window, and is not used.
            x = x.wrapping_add(stride);
            terms += 1;
            if terms == TERMS {
                terms = 0;
                flush(&mut sums, &mut totals);
            }
        }
    }
    if terms > 0 {
        flush(&mut sums, &mut totals);
    }
    totals
}

/// Moves half-precision partial sums into the single-precision totals.
#[inline(always)]
fn flush(sums: &mut [[std::arch::aarch64::uint16x8_t; STEPS / 8]; ROWS], totals: &mut [[f32; STEPS]; ROWS]) {
    use std::arch::aarch64::*;
    for (sums, totals) in sums.iter_mut().zip(totals) {
        for (sum, total) in sums.iter_mut().zip(totals.as_chunks_mut::<8>().0) {
            // SAFETY: baseline ARMv8 instructions on registers and on the eight floats of `total`.
            unsafe {
                let (low, high): (float32x4_t, float32x4_t);
                std::arch::asm!("fcvtl {low:v}.4s, {h:v}.4h", "fcvtl2 {high:v}.4s, {h:v}.8h",
                                h = in(vreg) *sum, low = out(vreg) low, high = lateout(vreg) high,
                                options(pure, nomem, nostack));
                let p = total.as_mut_ptr();
                vst1q_f32(p, vaddq_f32(vld1q_f32(p), low));
                vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), high));
                *sum = vdupq_n_u16(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::conv_f32::tests::{reference, relative_error, Noise};
    use super::super::{half, ConvWeights};
    use super::*;
    use crate::tensor::Scratch;

    #[test]
    fn is_nearly_as_accurate_as_its_inputs() {
        if !cpu::has_fp16() {
            return;
        }
        let scratch = Scratch::new();
        let mut pool = ThreadPool::new(4).unwrap();
        let mut noise = Noise(2);
        for (channels, taps, dilation, len) in [(48, 11, 5, 2000), (48, 3, 1, 2000), (96, 7, 3, 500), (20, 3, 1, 77)] {
            let singles = noise.weights(channels, channels, taps);
            let halves: Vec<u16> = singles.iter().map(|&w| half::from_f32(w)).collect();
            let shape = ConvWeights {
                packed: &singles,
                bias: None,
                out_channels: channels,
                in_channels: channels,
                taps,
                row_major: None,
            };
            let x = noise.tensor(&scratch, channels, len);
            let x_half = Tensor::from_rows(&scratch, channels, len, |c, row| {
                row.iter_mut().zip(x.row(c)).for_each(|(h, &x)| *h = half::from_f32(x));
            });
            let mut y = Tensor::new(&scratch, channels, len);
            let pad = (taps - 1) * dilation / 2;
            let expected = reference(&Conv::new(shape).pad(pad).dilation(dilation), &x, &y);
            let weights =
                HalfWeights { packed: &halves, bias: None, out_channels: channels, in_channels: channels, taps };
            Conv::new(weights).pad(pad).dilation(dilation).run(&mut pool, &x_half, &mut y);
            let error = relative_error(&y, &expected);
            assert!(error < 2e-3, "{channels} channels, {taps} taps: {error:e}");
        }
    }
}
