//! Softmax with results in half precision, eight at a time.
use super::half;
use crate::cpu;
use crate::simd::F32x4;
use crate::tensor::Tensor;
use std::arch::aarch64::*;

/// Numbers in a register.
const LANES: usize = 8;

/// `out = softmax(x * scale)` down every column. `scale` is positive. Results below 6e-5 become 0.
pub(crate) fn softmax_to_halves(x: &Tensor, scale: f32, out: &mut Tensor<u16>) {
    assert!(cpu::has_fp16(), "this CPU has no half-precision arithmetic");
    assert_eq!((x.channels(), x.len()), (out.channels(), out.len()));
    // SAFETY: the CPU has the instructions.
    unsafe { softmax(x, scale, out) }
}

#[target_feature(enable = "neon,fp16")]
fn softmax(x: &Tensor, scale: f32, out: &mut Tensor<u16>) {
    // Whole registers, so that the end of a row needs no code of its own but for reading and writing it.
    let columns = x.len().next_multiple_of(LANES);
    let mut largest = vec![f32::NEG_INFINITY; columns];
    x.rows().for_each(|row| largest.iter_mut().zip(row).for_each(|(largest, x)| *largest = largest.max(*x)));
    let mut sums = vec![0.0; columns];
    for (row, out) in x.rows().zip(out.rows_mut()) {
        let state = largest.as_chunks::<LANES>().0.iter().zip(sums.as_chunks_mut::<LANES>().0);
        for ((x, out), (largest, sums)) in row.chunks(LANES).zip(out.chunks_mut(LANES)).zip(state) {
            let mut eight = *largest;
            eight[..x.len()].copy_from_slice(x);
            let powers = exp(std::array::from_fn(|i| (eight[i] - largest[i]) * scale));
            let mut singles = [0.0; LANES];
            half::to_singles(&powers, &mut singles);
            sums.iter_mut().zip(&singles).for_each(|(sum, x)| *sum += x);
            out.copy_from_slice(&powers[..out.len()]);
        }
    }
    let mut inverse = vec![0; columns];
    sums.iter_mut().for_each(|sum| *sum = 1.0 / *sum);
    half::from_singles(&sums, &mut inverse);
    for row in out.rows_mut() {
        for (x, inverse) in row.chunks_mut(LANES).zip(inverse.as_chunks::<LANES>().0) {
            let mut eight = [0; LANES];
            eight[..x.len()].copy_from_slice(x);
            x.copy_from_slice(&times(eight, inverse)[..x.len()]);
        }
    }
}

#[inline]
#[target_feature(enable = "neon,fp16")]
fn times(a: [u16; LANES], b: &[u16; LANES]) -> [u16; LANES] {
    let mut out = [0; LANES];
    // SAFETY: loads and stores stay in the arrays, and the CPU has the instruction.
    unsafe {
        let mut a = vld1q_u16(a.as_ptr());
        std::arch::asm!("fmul {a:v}.8h, {a:v}.8h, {b:v}.8h", a = inout(vreg) a, b = in(vreg) vld1q_u16(b.as_ptr()),
                        options(pure, nomem, nostack));
        vst1q_u16(out.as_mut_ptr(), a);
    }
    out
}

/// `e^x` for numbers up to 0, as halves. What is too small for a normal half becomes 0.
#[inline]
#[target_feature(enable = "neon,fp16")]
fn exp(x: [f32; LANES]) -> [u16; LANES] {
    // x / ln 2 = n + f, with f from -0.5 to 0.5: in singles, so that nothing is lost of a large x.
    let [low, high] = [0, 4].map(|first| {
        let x = F32x4::load(&std::array::from_fn(|i| x[first + i]));
        let y = (x * F32x4::splat(std::f32::consts::LOG2_E)).clamp(-24.0, 0.0);
        let whole = y.round();
        (whole, y - whole)
    });
    let mut f = [0; LANES];
    f[..4].copy_from_slice(&low.1.to_half());
    f[4..].copy_from_slice(&high.1.to_half());
    let mut whole = [0.0; LANES];
    let [a, b] = whole.as_chunks_mut::<4>().0 else { unreachable!() };
    low.0.store(a);
    high.0.store(b);
    // 2^n is a half with only an exponent.
    let power = whole.map(|n| ((n as i32 + 15).max(0) as u16) << 10);
    // 2^f as a cubic: 0.0555, 0.2402, 0.6931 and 1.
    const C: [u16; 4] = [0x2b1b, 0x33b0, 0x398b, 0x3c00];
    let mut out = [0; LANES];
    // SAFETY: loads and stores stay in the arrays, and the CPU has the instruction.
    unsafe {
        let mut sum = vdupq_n_u16(C[0]);
        let f = vld1q_u16(f.as_ptr());
        for c in &C[1..] {
            let mut next = vdupq_n_u16(*c);
            std::arch::asm!("fmla {next:v}.8h, {f:v}.8h, {sum:v}.8h", next = inout(vreg) next, f = in(vreg) f,
                            sum = in(vreg) sum, options(pure, nomem, nostack));
            sum = next;
        }
        vst1q_u16(out.as_mut_ptr(), sum);
    }
    times(out, &power)
}

#[cfg(test)]
mod tests {
    use super::super::conv_f32::tests::Noise;
    use super::super::half;
    use super::*;
    use crate::tensor::Scratch;

    #[test]
    fn is_the_softmax_of_every_column() {
        if !cpu::has_fp16() {
            return;
        }
        let (scratch, mut noise) = (Scratch::new(), Noise(9));
        for (rows, columns) in [(1, 1), (5, 7), (300, 96), (40, 33)] {
            let mut x = noise.tensor(&scratch, rows, columns);
            x.rows_mut().flatten().for_each(|x| *x *= 40.0);
            let mut out = Tensor::new(&scratch, rows, columns);
            softmax_to_halves(&x, 0.125, &mut out);
            for t in 0..columns {
                let exact: Vec<f64> = (0..rows).map(|key| (f64::from(x.row(key)[t]) * 0.125).exp()).collect();
                let sum: f64 = exact.iter().sum();
                for (key, exact) in exact.iter().enumerate() {
                    let error = f64::from(half::to_f32(out.row(key)[t])) - exact / sum;
                    // Three roundings with 11 bits, and what is tiny becomes 0.
                    assert!(error.abs() < 2e-3 * exact / sum + 7e-5, "{rows} x {columns}, {key} {t}: {error:e}");
                }
            }
        }
    }

    #[test]
    fn far_apart_scores_do_not_overflow() {
        if !cpu::has_fp16() {
            return;
        }
        let x = Tensor::from_rows(&Scratch::new(), 2, 9, |key, row| row.fill(if key == 0 { 1e6 } else { -1e6 }));
        let mut out = Tensor::new(&Scratch::new(), 2, 9);
        softmax_to_halves(&x, 1.0, &mut out);
        assert!(out.row(0).iter().all(|x| *x == half::from_f32(1.0)) && out.row(1).iter().all(|x| *x == 0));
    }
}
