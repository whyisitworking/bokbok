//! Element-wise functions, applied row by row.
use super::half;
use crate::math;
use crate::pool::ThreadPool;
use crate::simd::{map, map_in_place, F32x4};
use crate::tensor::Tensor;

/// Rows of the text model's wide activations that go to one task.
const ROWS_PER_TASK: usize = 64;

/// `x * gain[c] + offset[c]` for every channel `c`: what a normalisation folds into once its statistics are
/// known.
#[derive(Debug, Clone, Default)]
pub(crate) struct Affine {
    pub gain: Vec<f32>,
    pub offset: Vec<f32>,
}

impl Affine {
    pub fn identity(channels: usize) -> Self {
        Self { gain: vec![1.0; channels], offset: vec![0.0; channels] }
    }
}

/// The nonlinearity after an [`Affine`] step.
#[derive(Clone, Copy)]
pub(crate) enum Activation<'a> {
    /// `x`, scaled by this slope where negative.
    LeakyRelu(f32),
    /// `x + sin(a x)^2 / a`, with one `a` per channel.
    Snake(&'a [f32]),
}

/// `y = activation(affine(x))`.
pub(crate) fn activate(pool: &mut ThreadPool, x: &Tensor, affine: &Affine, activation: Activation, y: &mut Tensor) {
    assert_eq!((x.channels(), x.len()), (y.channels(), y.len()), "activation shape");
    pool.for_each_row(y, |c, y| {
        let (gain, offset) = (affine.gain[c], affine.offset[c]);
        match activation {
            Activation::LeakyRelu(slope) => {
                y.iter_mut().zip(x.row(c)).for_each(|(y, x)| *y = leaky(x * gain + offset, slope));
            }
            Activation::Snake(alpha) => {
                let snake = Snake::new(gain, offset, alpha[c]);
                map(x.row(c), y, |x| snake.wide(x), |x| snake.single(x));
            }
        }
    });
}

/// Like [`activate`], rounding the result to half precision.
pub(crate) fn activate_to_half(
    pool: &mut ThreadPool,
    x: &Tensor,
    affine: &Affine,
    activation: Activation,
    y: &mut Tensor<u16>,
) {
    assert_eq!((x.channels(), x.len()), (y.channels(), y.len()), "activation shape");
    pool.for_each_row(y, |c, y| {
        let (gain, offset) = (affine.gain[c], affine.offset[c]);
        match activation {
            Activation::LeakyRelu(slope) => {
                let (gain_wide, offset_wide, slope_wide) =
                    (F32x4::splat(gain), F32x4::splat(offset), F32x4::splat(slope));
                let zero = F32x4::splat(0.0);
                let wide = |x: F32x4| {
                    let v = x * gain_wide + offset_wide;
                    v.less_than(zero).select(v * slope_wide, v)
                };
                map_to_half(x.row(c), y, wide, |x| leaky(x * gain + offset, slope));
            }
            Activation::Snake(alpha) => {
                let snake = Snake::new(gain, offset, alpha[c]);
                map_to_half(x.row(c), y, |x| snake.wide(x), |x| snake.single(x));
            }
        }
    });
}

#[inline(always)]
fn map_to_half(input: &[f32], output: &mut [u16], wide: impl Fn(F32x4) -> F32x4, single: impl Fn(f32) -> f32) {
    let ((inputs, in_rest), (outputs, out_rest)) = (input.as_chunks::<4>(), output.as_chunks_mut::<4>());
    for (x, y) in inputs.iter().zip(outputs) {
        *y = wide(F32x4::load(x)).to_half();
    }
    for (x, y) in in_rest.iter().zip(out_rest) {
        *y = half::from_f32(single(*x));
    }
}

#[inline(always)]
fn leaky(x: f32, slope: f32) -> f32 {
    if x >= 0.0 {
        x
    } else {
        x * slope
    }
}

struct Snake {
    gain: f32,
    offset: f32,
    alpha: f32,
    inverse_alpha: f32,
}

impl Snake {
    fn new(gain: f32, offset: f32, alpha: f32) -> Self {
        Self { gain, offset, alpha, inverse_alpha: 1.0 / alpha }
    }

    #[inline(always)]
    fn wide(&self, x: F32x4) -> F32x4 {
        let v = x * F32x4::splat(self.gain) + F32x4::splat(self.offset);
        v + F32x4::splat(self.inverse_alpha) * math::sin_squared(F32x4::splat(self.alpha) * v)
    }

    fn single(&self, x: f32) -> f32 {
        let v = x * self.gain + self.offset;
        let s = (self.alpha * v).sin();
        v + self.inverse_alpha * (s * s)
    }
}

/// `x = leaky_relu(x)`.
pub(crate) fn leaky_relu(pool: &mut ThreadPool, x: &mut Tensor, slope: f32) {
    pool.for_each_row(x, |_, row| row.iter_mut().for_each(|x| *x = leaky(*x, slope)));
}

/// `x = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`: the tanh approximation of GELU.
pub(crate) fn gelu(pool: &mut ThreadPool, x: &mut Tensor) {
    const SCALE: f32 = 0.797_884_6; // sqrt(2 / pi)
    const CUBIC: f32 = 0.044_715;
    let wide = |x: F32x4| {
        let inner = x + F32x4::splat(CUBIC) * (x * x * x);
        F32x4::splat(0.5) * x * (F32x4::splat(1.0) + math::tanh(F32x4::splat(SCALE) * inner))
    };
    let single = |x: f32| 0.5 * x * (1.0 + (SCALE * (x + CUBIC * (x * x * x))).tanh());
    let mut groups: Vec<_> = x.row_groups_mut(ROWS_PER_TASK).collect();
    pool.for_each_mut(&mut groups, |_, rows| rows.iter_mut().for_each(|row| map_in_place(row, wide, single)));
}

/// `x = f(x)`, four at a time.
#[cfg(feature = "chatterbox")]
fn each(pool: &mut ThreadPool, x: &mut Tensor, f: impl Fn(F32x4) -> F32x4 + Sync) {
    let single = |x: f32| {
        let mut out = [0.0; 4];
        f(F32x4::splat(x)).store(&mut out);
        out[0]
    };
    let mut groups: Vec<_> = x.row_groups_mut(ROWS_PER_TASK).collect();
    pool.for_each_mut(&mut groups, |_, rows| rows.iter_mut().for_each(|row| map_in_place(row, &f, single)));
}

/// `x = x tanh(ln(1 + e^x))`.
#[cfg(feature = "chatterbox")]
pub(crate) fn mish(pool: &mut ThreadPool, x: &mut Tensor) {
    let two = F32x4::splat(2.0);
    each(pool, x, |x| {
        let e = math::exp(x.clamp(-60.0, 30.0));
        let p = e * (e + two);
        x * (p / (p + two))
    });
}

/// `x = x / (1 + e^-x)`.
#[cfg(feature = "chatterbox")]
pub(crate) fn silu(pool: &mut ThreadPool, x: &mut Tensor) {
    let one = F32x4::splat(1.0);
    each(pool, x, |x| x / (one + math::exp(F32x4::splat(0.0) - x)));
}

/// `x = x Phi(x)`, where `Phi` is the normal distribution: the exact GELU.
#[cfg(feature = "chatterbox")]
pub(crate) fn gelu_exact(pool: &mut ThreadPool, x: &mut Tensor) {
    // Formula 7.1.26 of Abramowitz and Stegun, whose error is below 1.5e-7.
    const P: f32 = 0.327_591_1;
    const A: [f32; 5] = [0.254_829_6, -0.284_496_74, 1.421_413_7, -1.453_152, 1.061_405_4];
    let s = F32x4::splat;
    each(pool, x, |x| {
        let z = x.abs() * s(std::f32::consts::FRAC_1_SQRT_2);
        let t = s(1.0) / s(1.0).add_mul(z, s(P));
        let series = A[..4].iter().rev().fold(s(A[4]), |sum, a| s(*a).add_mul(t, sum));
        let erf = s(1.0) - t * series * math::exp(s(0.0) - z * z);
        s(0.5) * (x + x.abs() * erf)
    });
}

/// `x = e^x - 1` below 0.
#[cfg(feature = "chatterbox")]
pub(crate) fn elu(pool: &mut ThreadPool, x: &mut Tensor) {
    let (zero, one) = (F32x4::splat(0.0), F32x4::splat(1.0));
    each(pool, x, |x| x.less_than(zero).select(math::exp(x) - one, x));
}

#[cfg(all(test, feature = "chatterbox"))]
mod tests {
    use super::*;
    use crate::tensor::Scratch;

    /// The largest difference from the formula between -20 and 20.
    fn error(run: impl Fn(&mut ThreadPool, &mut Tensor), exact: impl Fn(f64) -> f64) -> f64 {
        let input = |c: usize, t: usize| ((c * 1001 + t) as f64 * 0.001 - 20.0) as f32;
        let mut x = Tensor::from_rows(&Scratch::new(), 40, 1001, |c, row| {
            row.iter_mut().enumerate().for_each(|(t, x)| *x = input(c, t));
        });
        run(&mut ThreadPool::new(3).unwrap(), &mut x);
        let rows = x.rows().enumerate().flat_map(|(c, row)| row.iter().enumerate().map(move |(t, y)| (c, t, *y)));
        rows.map(|(c, t, y)| (f64::from(y) - exact(f64::from(input(c, t)))).abs()).fold(0.0, f64::max)
    }

    /// `erf` by its series, or by its continued fraction far from 0.
    fn erf(x: f64) -> f64 {
        if x.abs() > 3.0 {
            let fraction = (1..60).rev().fold(x.abs(), |f, k| x.abs() + f64::from(k) / 2.0 / f);
            return (1.0 - (-x * x).exp() / fraction / std::f64::consts::PI.sqrt()).copysign(x);
        }
        let mut term = x;
        let mut sum = x;
        for n in 1..80 {
            term *= -x * x / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }

    #[test]
    fn follow_their_formulas() {
        // Large values are rounded to 1e-6 already.
        assert!(error(gelu_exact, |x| x * 0.5 * (1.0 + erf(x / 2f64.sqrt()))) < 2e-6);
        assert!(error(mish, |x| x * x.exp().ln_1p().tanh()) < 2e-6);
        assert!(error(silu, |x| x / (1.0 + (-x).exp())) < 2e-6);
        assert!(error(elu, |x| if x < 0.0 { x.exp_m1() } else { x }) < 2e-6);
    }
}
