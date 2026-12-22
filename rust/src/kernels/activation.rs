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
        let s = math::sin(F32x4::splat(self.alpha) * v);
        v + F32x4::splat(self.inverse_alpha) * (s * s)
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
