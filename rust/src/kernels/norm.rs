//! Layer normalisation over channels.
use crate::pool::ThreadPool;
use crate::tensor::Tensor;

/// Time steps normalised together: small enough for their sums to stay in the first-level cache.
const BLOCK: usize = 64;

/// Normalises every time step of `x` to zero mean and unit variance over the channels, in place, and then applies
/// the learned `(gain, bias)` per channel, if any.
pub(crate) fn layer_norm(pool: &mut ThreadPool, x: &mut Tensor, learned: Option<(&[f32], &[f32])>, eps: f32) {
    let channels = x.channels();
    let count = channels as f32;
    let mut blocks: Vec<_> = x.column_groups_mut(BLOCK).collect();
    pool.for_each_mut(&mut blocks, |_, block| {
        let mut mean = [0.0f32; BLOCK];
        for row in block.rows_mut() {
            mean.iter_mut().zip(row).for_each(|(mean, x)| *mean += *x);
        }
        mean.iter_mut().for_each(|mean| *mean /= count);
        let mut scale = [0.0f32; BLOCK];
        for row in block.rows_mut() {
            for ((sum, x), mean) in scale.iter_mut().zip(row).zip(&mean) {
                let deviation = *x - mean;
                *sum += deviation * deviation;
            }
        }
        scale.iter_mut().for_each(|scale| *scale = 1.0 / (*scale / count + eps).sqrt());
        for (c, row) in block.rows_mut().enumerate() {
            let (gain, bias) = learned.map_or((1.0, 0.0), |(gain, bias)| (gain[c], bias[c]));
            for ((x, mean), scale) in row.iter_mut().zip(&mean).zip(&scale) {
                *x = (*x - mean) * scale * gain + bias;
            }
        }
    });
}
