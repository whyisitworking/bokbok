//! Products with a matrix whose columns of 64 numbers lie one after the other, so that it can grow in place: the memory
//! of an attention, which gains a column with every token.
use super::half;
use crate::cpu;
use crate::simd::F32x4;
use std::arch::aarch64::*;
use std::arch::asm;

/// Numbers in a column.
pub(crate) const COLUMN: usize = 64;

/// How the numbers are stored: as `f32`, or as half-precision bits on CPUs that calculate with them.
pub(crate) trait Cell: Copy + Default + Send + Sync {
    fn round(x: &[f32], out: &mut [Self]);

    /// `y[o] += sum over i of columns[i][o] * x[i]`
    fn add_product(columns: &[[Self; COLUMN]], x: &[Self], y: &mut [f32; COLUMN]);
}

impl Cell for f32 {
    fn round(x: &[f32], out: &mut [Self]) {
        out.copy_from_slice(x);
    }

    fn add_product(columns: &[[Self; COLUMN]], x: &[Self], y: &mut [f32; COLUMN]) {
        assert_eq!(columns.len(), x.len());
        let y = y.as_chunks_mut::<4>().0;
        let mut sums: [F32x4; COLUMN / 4] = std::array::from_fn(|i| F32x4::load(&y[i]));
        for (column, x) in columns.iter().zip(x) {
            let x = F32x4::splat(*x);
            let parts = sums.iter_mut().zip(column.as_chunks::<4>().0);
            parts.for_each(|(sum, w)| *sum = sum.add_mul(F32x4::load(w), x));
        }
        sums.iter().zip(y).for_each(|(sum, y)| sum.store(y));
    }
}

impl Cell for u16 {
    fn round(x: &[f32], out: &mut [Self]) {
        assert_eq!(x.len(), out.len());
        let ((x, rest), (out, out_rest)) = (x.as_chunks::<4>(), out.as_chunks_mut::<4>());
        x.iter().zip(out).for_each(|(x, out)| *out = F32x4::load(x).to_half());
        rest.iter().zip(out_rest).for_each(|(x, out)| *out = half::from_f32(*x));
    }

    fn add_product(columns: &[[Self; COLUMN]], x: &[Self], y: &mut [f32; COLUMN]) {
        assert!(cpu::has_fp16() && columns.len() == x.len());
        // SAFETY: the CPU has the instructions.
        unsafe { add_product_of_halves(columns, x, y) }
    }
}

/// Terms that are added in half precision before the sum moves on to single precision.
const TERMS: usize = 16;

/// # Safety
/// The CPU has FEAT_FP16.
#[target_feature(enable = "neon,fp16")]
unsafe fn add_product_of_halves(columns: &[[u16; COLUMN]], x: &[u16], y: &mut [f32; COLUMN]) {
    for (columns, x) in columns.chunks(TERMS).zip(x.chunks(TERMS)) {
        let mut sums = [vdupq_n_u16(0); COLUMN / 8];
        for (column, x) in columns.iter().zip(x) {
            let x = vdupq_n_u16(*x);
            for (sum, w) in sums.iter_mut().zip(column.as_chunks::<8>().0) {
                // SAFETY: reads the eight numbers of `w`; the rest are registers.
                unsafe {
                    let w = vld1q_u16(w.as_ptr());
                    asm!("fmla {s:v}.8h, {w:v}.8h, {x:v}.8h", s = inout(vreg) *sum, w = in(vreg) w, x = in(vreg) x,
                        options(pure, nomem, nostack));
                }
            }
        }
        for (sum, y) in sums.iter().zip(y.as_chunks_mut::<8>().0) {
            let (low, high): (float32x4_t, float32x4_t);
            let y = y.as_mut_ptr();
            // SAFETY: registers, and the eight numbers of `y`.
            unsafe {
                asm!("fcvtl {l:v}.4s, {s:v}.4h", "fcvtl2 {h:v}.4s, {s:v}.8h", s = in(vreg) *sum, l = out(vreg) low,
                    h = lateout(vreg) high, options(pure, nomem, nostack));
                vst1q_f32(y, vaddq_f32(vld1q_f32(y), low));
                vst1q_f32(y.add(4), vaddq_f32(vld1q_f32(y.add(4)), high));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::conv_f32::tests::Noise;
    use super::*;

    fn largest_error<T: Cell>(count: usize) -> f64 {
        let mut noise = Noise(7);
        let columns: Vec<[f32; COLUMN]> = (0..count).map(|_| std::array::from_fn(|_| noise.next())).collect();
        let x: Vec<f32> = (0..count).map(|_| noise.next()).collect();
        let mut stored = vec![[T::default(); COLUMN]; count];
        stored.iter_mut().zip(&columns).for_each(|(to, from)| T::round(from, to));
        let mut rounded = vec![T::default(); count];
        T::round(&x, &mut rounded);
        let mut y = [1.0; COLUMN];
        T::add_product(&stored, &rounded, &mut y);
        let error = |o: usize| {
            let terms = || columns.iter().zip(&x).map(|(column, x)| f64::from(column[o]) * f64::from(*x));
            (1.0 + terms().sum::<f64>() - f64::from(y[o])).abs() / (1.0 + terms().map(f64::abs).sum::<f64>())
        };
        (0..COLUMN).map(error).fold(0.0, f64::max)
    }

    #[test]
    fn adds_the_product() {
        for count in [0, 1, 7, 16, 17, 64, 100] {
            assert!(largest_error::<f32>(count) < 1e-6, "{count}");
            if cpu::has_fp16() {
                assert!(largest_error::<u16>(count) < 2e-3, "{count}");
            }
        }
    }
}
