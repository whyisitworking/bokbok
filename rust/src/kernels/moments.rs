//! Per-channel sums and sums of squares, from which instance normalisation gets its mean and variance.
use crate::pool::ThreadPool;
use crate::simd::{F32x4, F64x2};
use crate::tensor::Tensor;

/// The sum and the sum of squares of every channel of a tensor, in double precision.
#[derive(Debug, Clone, Default)]
pub(crate) struct Moments {
    sums: Vec<[f64; 2]>,
    len: usize,
}

impl Moments {
    /// The moments of an all-zero tensor.
    pub fn zero(channels: usize, len: usize) -> Self {
        Self { sums: vec![[0.0; 2]; channels], len }
    }

    /// Computes the moments of `x`.
    pub fn of(pool: &mut ThreadPool, x: &Tensor) -> Self {
        let mut moments = Self::zero(x.channels(), x.len());
        pool.for_each_mut(&mut moments.sums, |c, sums| *sums = row_sums(x.row(c)));
        moments
    }

    pub fn add_samples(&mut self, channel: usize, samples: &[f32]) {
        let [sum, squares] = &mut self.sums[channel];
        let (mut s, mut q) = (0.0, 0.0);
        for &x in samples {
            let x = f64::from(x);
            s += x;
            q += x * x;
        }
        *sum += s;
        *squares += q;
    }

    pub fn add(&mut self, other: &Self) {
        for (a, b) in self.sums.iter_mut().zip(&other.sums) {
            a[0] += b[0];
            a[1] += b[1];
        }
    }

    /// Mean and `1 / sqrt(variance + eps)` of every channel, with the biased variance PyTorch normalises by.
    pub fn normalizers(&self, eps: f32) -> impl Iterator<Item = (f32, f32)> + '_ {
        let len = self.len as f64;
        self.sums.iter().map(move |&[sum, squares]| {
            let mean = sum / len;
            let variance = (squares / len - mean * mean).max(0.0);
            (mean as f32, (1.0 / (variance + f64::from(eps)).sqrt()) as f32)
        })
    }
}

fn row_sums(row: &[f32]) -> [f64; 2] {
    let (groups, rest) = row.as_chunks::<4>();
    let (pairs, odd) = groups.as_chunks::<2>();
    let mut sums = [F64x2::splat(0.0); 4];
    let mut squares = sums;
    for [a, b] in pairs {
        let ([x0, x1], [x2, x3]) = (F32x4::load(a).widen(), F32x4::load(b).widen());
        for (i, x) in [x0, x1, x2, x3].into_iter().enumerate() {
            sums[i] = sums[i] + x;
            squares[i] = squares[i].add_mul(x, x);
        }
    }
    let total = |[a, b, c, d]: [F64x2; 4]| ((a + b) + (c + d)).sum();
    let mut out = [total(sums), total(squares)];
    for &x in odd.as_flattened().iter().chain(rest) {
        let x = f64::from(x);
        out[0] += x;
        out[1] += x * x;
    }
    out
}
