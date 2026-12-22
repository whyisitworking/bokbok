//! Vectorised `sin`, its square, `exp` and `tanh`.
//!
//! The single-precision versions use Cephes polynomials and are within 1-2 ulp over the ranges the model
//! produces. They serve Snake, GELU and softmax, which tolerate that; where PyTorch's exact rounding matters
//! (the LSTMs behind the durations) the model calls the system's scalar functions instead.
#![expect(clippy::excessive_precision, reason = "constants are quoted as published")]

use crate::simd::{F32x4, F64x2};
use std::f32::consts::{FRAC_1_PI, LOG2_E};

/// Evaluates a polynomial by Horner's rule, highest-order coefficient first.
macro_rules! polynomial {
    ($vector:ident, $x:expr, [$first:expr, $($next:expr),+ $(,)?]) => {{
        let p = $vector::splat($first);
        $(let p = $vector::splat($next).add_mul($x, p);)+
        p
    }};
}

/// `sin(x)^2`, accurate for |x| below about 1e5 and within [0, 1] beyond.
///
/// The square repeats every half turn, so unlike the sine it needs neither the cosine nor the sign.
#[inline(always)]
pub(crate) fn sin_squared(x: F32x4) -> F32x4 {
    // x = half_turns * pi + r, with pi split in three so that the product is exact enough.
    let half_turns = (x * F32x4::splat(FRAC_1_PI)).round();
    let r = x.sub_mul(half_turns, F32x4::splat(3.140625));
    let r = r.sub_mul(half_turns, F32x4::splat(9.67502593994140625e-4));
    let r = r.sub_mul(half_turns, F32x4::splat(1.509957990978376432e-7));
    let z = r * r;
    // Fitted for the smallest largest error over [-pi/2, pi/2], which is 5e-9.
    let p = polynomial!(F32x4, z, [2.6000332e-6, -1.98066056e-4, 8.33301716e-3, -1.66666571e-1]);
    let sin = r.add_mul(r * z, p).clamp(-1.0, 1.0);
    sin * sin
}

/// `exp(x)`, with x clamped to the range of finite, normal results.
#[inline(always)]
pub(crate) fn exp(x: F32x4) -> F32x4 {
    // x = n ln 2 + r
    let x = x.clamp(-87.3, 88.3);
    let n = (x * F32x4::splat(LOG2_E)).round();
    let r = x.sub_mul(n, F32x4::splat(0.693359375)).sub_mul(n, F32x4::splat(-2.12194440e-4));
    let p = polynomial!(
        F32x4,
        r,
        [1.9875691500e-4, 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1]
    );
    (r + F32x4::splat(1.0)).add_mul(r * r, p) * n.exp2_of_integer()
}

/// `tanh(x)`.
#[inline(always)]
pub(crate) fn tanh(x: F32x4) -> F32x4 {
    let (one, two) = (F32x4::splat(1.0), F32x4::splat(2.0));
    let magnitude = x.abs();
    let large = one - two / (exp(magnitude.clamp(0.0, 9.0) * two) + one);
    // Near zero, 1 - 2 / (e + 1) cancels; an odd polynomial keeps the relative accuracy.
    let z = x * x;
    let p = polynomial!(
        F32x4,
        z,
        [-5.70498872745e-3, 2.06390887954e-2, -5.37397155531e-2, 1.33314422036e-1, -3.33332819422e-1]
    );
    let small = magnitude.add_mul(magnitude * z, p);
    magnitude.less_than(F32x4::splat(0.625)).select(small, large).copysign(x)
}

/// `sin(x)` for |x| up to about 1e7, correctly rounded in nearly every case.
///
/// The harmonic source feeds it phases of up to 1e6 radians, where single-precision reduction has no digits
/// left; so this works in double precision, with fdlibm's reduction and polynomials.
#[inline(always)]
pub(crate) fn sin_large(x: F32x4) -> F32x4 {
    F32x4::narrow(x.widen().map(sin_f64))
}

#[inline(always)]
fn sin_f64(x: F64x2) -> F64x2 {
    let quarter = (x * F64x2::splat(std::f64::consts::FRAC_2_PI)).round();
    let r = x.sub_mul(quarter, F64x2::splat(1.57079632673412561417e+00));
    let r = r.sub_mul(quarter, F64x2::splat(6.07710050650619224932e-11));
    let z = r * r;
    let sin = polynomial!(
        F64x2,
        z,
        [
            1.58969099521155010221e-10,
            -2.50507602534068634195e-08,
            2.75573137070700676789e-06,
            -1.98412698298579493134e-04,
            8.33333333332248946124e-03,
            -1.66666666666666324348e-01,
        ]
    );
    let sin = r.add_mul(r * z, sin);
    let cos = polynomial!(
        F64x2,
        z,
        [
            -1.13596475577881948265e-11,
            2.08757232129817482790e-09,
            -2.75573143513906633035e-07,
            2.48015872894767294178e-05,
            -1.38888888888741095749e-03,
            4.16666666666666019037e-02,
            -0.5,
            1.0,
        ]
    );
    quarter.has_bit(0).select(cos, sin).negate_where(quarter.has_bit(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(f: impl Fn(F32x4) -> F32x4, x: [f32; 4]) -> [f32; 4] {
        let mut y = [0.0; 4];
        f(F32x4::load(&x)).store(&mut y);
        y
    }

    /// The largest `error(result, x)` over x in [-200, 200] scaled by `scales`.
    fn worst(f: impl Fn(F32x4) -> F32x4, scales: [f32; 4], error: impl Fn(f32, f32) -> f32) -> f32 {
        (-200_000..200_000)
            .flat_map(|i| {
                let x = scales.map(|s| i as f32 * 1e-3 * s);
                let y = apply(&f, x);
                std::array::from_fn::<_, 4, _>(|k| error(y[k], x[k]))
            })
            .fold(0.0, f32::max)
    }

    #[test]
    fn sin_squared_is_accurate_and_bounded() {
        let reference = |x: f32| f64::from(x).sin().powi(2) as f32;
        assert!(worst(sin_squared, [1.0, 0.5, -0.25, 0.01], |y, x| (y - reference(x)).abs()) < 4e-7);
        assert!(worst(sin_squared, [500.0; 4], |y, x| (y - reference(x)).abs()) < 4e-7);
        assert!(
            worst(sin_squared, [1e6, 1e12, 1e20, 1e30], |y, _| if (0.0..=1.0).contains(&y) { 0.0 } else { 1.0 }) == 0.0
        );
    }

    #[test]
    fn exp_is_accurate() {
        assert!(worst(exp, [0.4, -0.4, 0.01, 0.001], |y, x| (y / x.exp() - 1.0).abs()) < 4e-7);
    }

    #[test]
    fn tanh_is_accurate() {
        assert!(worst(tanh, [0.05, -0.05, 0.001, 1e-5], |y, x| (y - x.tanh()).abs()) < 4e-7);
    }

    #[test]
    fn sin_of_large_phases_is_almost_always_correctly_rounded() {
        let wrong = (0..400_000)
            .flat_map(|i| {
                let x = [i as f32 * 9.7, i as f32 * -0.37, i as f32 * 1e-3, i as f32 * -1e-6];
                let y = apply(sin_large, x);
                std::array::from_fn::<_, 4, _>(|k| y[k] != f64::from(x[k]).sin() as f32)
            })
            .filter(|&wrong| wrong)
            .count();
        assert!(wrong < 200, "{wrong} of 1,600,000");
    }
}
