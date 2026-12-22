//! Multi-head self-attention, after the projections.
use crate::math;
use crate::pool::ThreadPool;
use crate::simd::{map_in_place, F32x4};
use crate::tensor::{Scratch, Tensor};

/// Attends with `heads` heads over `projected`, whose rows are all queries, then all keys, then all values.
/// Returns the context vectors.
pub(crate) fn attend(pool: &mut ThreadPool, scratch: &Scratch, projected: &Tensor, heads: usize) -> Tensor {
    let (width, tokens) = (projected.channels() / 3, projected.len());
    let head_width = width / heads;
    let scale = 1.0 / (head_width as f32).sqrt();
    let mut context = Tensor::new(scratch, width, tokens);

    #[cfg(target_vendor = "apple")]
    if super::uses_accelerate() {
        let mut weights = vec![0.0; tokens * tokens];
        for head in 0..heads {
            accelerated_head(projected, head, head_width, scale, &mut weights, &mut context);
        }
        return context;
    }

    // Heads times tokens rows: the attention weights of every token of every head.
    let mut weights = Tensor::new(scratch, heads * tokens, tokens);
    let mut work: Vec<_> = weights.row_groups_mut(tokens).zip(context.row_groups_mut(head_width)).collect();
    pool.for_each_mut(&mut work, |head, (weights, context)| {
        let row = |part: usize, d: usize| projected.row(part * width + head * head_width + d);
        // scores = queries * keys^T, one feature at a time so that the inner loop runs over tokens.
        weights.iter_mut().for_each(|scores| scores.fill(0.0));
        for d in 0..head_width {
            for (scores, q) in weights.iter_mut().zip(row(0, d)) {
                scores.iter_mut().zip(row(1, d)).for_each(|(score, k)| *score += q * k);
            }
        }
        weights.iter_mut().for_each(|scores| softmax(scores, scale));
        for (d, out) in context.iter_mut().enumerate() {
            out.iter_mut().zip(weights.iter_mut()).for_each(|(out, weights)| *out = dot(weights, row(2, d)));
        }
    });
    drop(work);
    context
}

/// One head on the matrix unit.
#[cfg(target_vendor = "apple")]
fn accelerated_head(
    projected: &Tensor,
    head: usize,
    head_width: usize,
    scale: f32,
    weights: &mut [f32],
    context: &mut Tensor,
) {
    use super::accelerate::{multiply, Matrix};
    use crate::tensor::PAD;
    let (width, tokens, stride) = (projected.channels() / 3, projected.len(), projected.stride());
    let part = |part: usize| {
        let first = part * width + head * head_width;
        Matrix::new(&projected.storage()[first * stride + PAD..], head_width, tokens, stride)
    };
    multiply(part(0).transposed(), part(1), 0.0, weights, tokens);
    weights.chunks_exact_mut(tokens).for_each(|scores| softmax(scores, scale));
    let context_stride = context.stride();
    let out = &mut context.storage_mut()[head * head_width * context_stride + PAD..];
    multiply(part(2), Matrix::new(weights, tokens, tokens, tokens).transposed(), 0.0, out, context_stride);
}

/// `x = softmax(x * scale)`.
fn softmax(x: &mut [f32], scale: f32) {
    let mut largest = f32::NEG_INFINITY;
    for x in x.iter_mut() {
        *x *= scale;
        largest = largest.max(*x);
    }
    let offset = F32x4::splat(largest);
    map_in_place(x, |x| math::exp(x - offset), |x| (x - largest).exp());
    let (groups, rest) = x.as_chunks::<4>();
    let sum = groups.iter().fold(F32x4::splat(0.0), |sum, x| sum + F32x4::load(x)).sum();
    let inverse = 1.0 / rest.iter().fold(sum, |sum, x| sum + x);
    x.iter_mut().for_each(|x| *x *= inverse);
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut sums = [F32x4::splat(0.0); 4];
    let (a_blocks, a_odd) = a.as_chunks::<4>();
    let (b_blocks, b_odd) = b.as_chunks::<4>();
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum = sum.add_mul(F32x4::load(a), F32x4::load(b));
        }
    }
    for (a, b) in a_odd.iter().zip(b_odd) {
        sums[0] = sums[0].add_mul(F32x4::load(a), F32x4::load(b));
    }
    let sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])).sum();
    a_rest.iter().zip(b_rest).fold(sum, |sum, (a, b)| sum + a * b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one_and_keeps_order() {
        for len in 1..20 {
            let mut x: Vec<f32> = (0..len).map(|i| i as f32 * 3.0 - 20.0).collect();
            softmax(&mut x, 0.5);
            assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
            assert!(x.is_sorted());
        }
    }

    #[test]
    fn dot_handles_every_remainder() {
        for len in 0..70 {
            let x: Vec<f32> = (0..len).map(|i| i as f32).collect();
            assert_eq!(dot(&x, &x), (0..len).map(|i| i * i).sum::<usize>() as f32);
        }
    }
}
