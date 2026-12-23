//! Multi-head self-attention, after the projections.
use super::conv::ROWS;
use super::conv_f32::multiply;
use crate::math;
use crate::pool::ThreadPool;
use crate::simd::map_in_place;
use crate::tensor::{Rows, RowsMut, Scratch, Tensor};

/// Attends with `heads` heads over `projected`, whose rows are all queries, then all keys, then all values.
/// Returns the context vectors.
///
/// Every head is two matrix products around a softmax:
///
/// ```text
/// weights[key, query] = softmax over keys (scale * sum over features d of  keys[d, key] * queries[d, query])
/// context[d, query]   = sum over keys of  values[d, key] * weights[key, query]
/// ```
///
/// With one row per key, both have the shape of a linear layer, so they run on the convolution kernel.
pub(crate) fn attend(pool: &mut ThreadPool, scratch: &Scratch, projected: &Tensor, heads: usize) -> Tensor {
    let (width, tokens) = (projected.channels() / 3, projected.len());
    let head_width = width / heads;
    let scale = 1.0 / (head_width as f32).sqrt();
    let mut context = Tensor::new(scratch, width, tokens);

    #[cfg(target_vendor = "apple")]
    if super::uses_accelerate() {
        let mut weights = Tensor::new(scratch, tokens, tokens);
        for head in 0..heads {
            accelerated_head(projected, head, head_width, scale, &mut weights, &mut context);
        }
        return context;
    }

    let mut weights = Tensor::new(scratch, heads * tokens, tokens);
    let mut work: Vec<_> = weights.row_groups_mut(tokens).zip(context.row_groups_mut(head_width)).collect();
    pool.for_each_mut(&mut work, |head, (weights, context)| {
        let part = |part: usize| {
            let first = part * width + head * head_width;
            projected.row_range(first..first + head_width)
        };
        let mut packed = Vec::with_capacity(tokens.max(head_width).next_multiple_of(ROWS) * tokens.max(head_width));
        pack_transposed(part(1), &mut packed);
        multiply(&packed, part(0), weights);
        softmax_columns(weights, tokens, scale);
        pack(part(2), &mut packed);
        multiply(&packed, weights.as_rows(), context);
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
    weights: &mut Tensor,
    context: &mut Tensor,
) {
    use super::accelerate::{multiply, Matrix};
    use crate::tensor::PAD;
    let (width, tokens, stride) = (projected.channels() / 3, projected.len(), projected.stride());
    let part = |part: usize| {
        let first = part * width + head * head_width;
        Matrix::new(&projected.storage()[first * stride + PAD..], head_width, tokens, stride)
    };
    let weights_stride = weights.stride();
    multiply(part(1).transposed(), part(0), 0.0, &mut weights.storage_mut()[PAD..], weights_stride);
    weights.row_groups_mut(tokens).for_each(|mut weights| softmax_columns(&mut weights, tokens, scale));
    let context_stride = context.stride();
    let out = &mut context.storage_mut()[head * head_width * context_stride + PAD..];
    let weights = Matrix::new(&weights.storage()[PAD..], tokens, tokens, weights_stride);
    multiply(part(2), weights, 0.0, out, context_stride);
}

/// Packs a matrix for [`multiply`]: `[row / 8][column][8]`.
fn pack(matrix: Rows, packed: &mut Vec<f32>) {
    packed.clear();
    packed.resize(matrix.count().next_multiple_of(ROWS) * matrix.len(), 0.0);
    for (first, block) in packed.chunks_exact_mut(matrix.len() * ROWS).enumerate() {
        for row in 0..ROWS.min(matrix.count() - first * ROWS) {
            let values = matrix.padded_row(first * ROWS + row);
            block.as_chunks_mut::<ROWS>().0.iter_mut().zip(values).for_each(|(packed, x)| packed[row] = *x);
        }
    }
}

/// Packs the transpose of a matrix, `[column / 8][row][8]`, for which it is already in order.
fn pack_transposed(matrix: Rows, packed: &mut Vec<f32>) {
    packed.clear();
    for block in 0..matrix.len().div_ceil(ROWS) {
        // The last block runs into the halo, whose zeros are the padding it needs.
        (0..matrix.count()).for_each(|row| packed.extend_from_slice(&matrix.padded_row(row)[block * ROWS..][..ROWS]));
    }
}

/// `x = softmax(x * scale)` down every column. `scale` is positive.
fn softmax_columns(x: &mut RowsMut, columns: usize, scale: f32) {
    let mut largest = vec![f32::NEG_INFINITY; columns];
    for row in x.iter_mut() {
        largest.iter_mut().zip(row).for_each(|(largest, x)| *largest = largest.max(*x));
    }
    let mut sums = vec![0.0; columns];
    for row in x.iter_mut() {
        row.iter_mut().zip(&largest).for_each(|(x, largest)| *x = (*x - largest) * scale);
        map_in_place(row, math::exp, f32::exp);
        sums.iter_mut().zip(row).for_each(|(sum, x)| *sum += *x);
    }
    sums.iter_mut().for_each(|sum| *sum = 1.0 / *sum);
    for row in x.iter_mut() {
        row.iter_mut().zip(&sums).for_each(|(x, inverse)| *x *= inverse);
    }
}

#[cfg(test)]
mod tests {
    use super::super::conv_f32::tests::Noise;
    use super::*;

    #[test]
    fn softmax_sums_to_one_and_keeps_order() {
        for len in 1..20 {
            let mut x = Tensor::from_rows(&Scratch::new(), len, len, |r, row| {
                row.iter_mut().enumerate().for_each(|(c, x)| *x = (r * (c + 1)) as f32 - 20.0);
            });
            x.row_groups_mut(len).for_each(|mut x| softmax_columns(&mut x, len, 0.5));
            for column in 0..len {
                let column: Vec<f32> = x.rows().map(|row| row[column]).collect();
                assert!((column.iter().sum::<f32>() - 1.0).abs() < 1e-6);
                assert!(column.is_sorted());
            }
        }
    }

    /// Against the definition, written out.
    #[test]
    fn attends_as_defined_for_any_length() {
        const HEADS: usize = 2;
        let scratch = Scratch::new();
        let mut noise = Noise(5);
        for (head_width, tokens) in
            [(16, 1), (16, 5), (16, 7), (16, 8), (16, 9), (16, 12), (16, 13), (12, 40), (16, 97)]
        {
            let width = HEADS * head_width;
            let x = Tensor::from_rows(&scratch, 3 * width, tokens, |_, row| row.fill_with(|| noise.next()));
            for threads in [1, 3] {
                let context = attend(&mut ThreadPool::new(threads).unwrap(), &scratch, &x, HEADS);
                for (head, query) in (0..HEADS).flat_map(|head| (0..tokens).map(move |query| (head, query))) {
                    let at =
                        |part: usize, d: usize, t: usize| f64::from(x.row(part * width + head * head_width + d)[t]);
                    let score = |key| (0..head_width).map(|d| at(0, d, query) * at(1, d, key)).sum::<f64>();
                    let weight = |key| (score(key) / (head_width as f64).sqrt()).exp();
                    let total: f64 = (0..tokens).map(weight).sum();
                    for d in 0..head_width {
                        let expected = (0..tokens).map(|key| weight(key) / total * at(2, d, key)).sum::<f64>();
                        let actual = f64::from(context.row(head * head_width + d)[query]);
                        assert!((actual - expected).abs() < 2e-6, "{tokens} tokens: {actual}, not {expected}");
                    }
                }
            }
        }
    }
}
