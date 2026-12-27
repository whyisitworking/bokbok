//! Attention of the sound part. It is computed for a few steps at a time, so that the scores stay in the cache: a piece
//! has thousands of steps, and all scores together would be most of the memory.
use super::layers::{Context, Past};
use crate::kernels::{half, softmax_to_halves, uses_accelerate, Conv, ConvWeights, HalfMatrix};
use crate::math;
use crate::pool::ThreadPool;
use crate::simd::map_in_place;
use crate::tensor::{Scratch, Tensor, PAD};

pub(super) const HEADS: usize = 8;
pub(super) const HEAD: usize = 64;
/// Queries, keys and values are this wide each.
pub(super) const WIDTH: usize = HEADS * HEAD;
/// Steps computed together.
const QUERIES: usize = 96;

/// What the encoder adds to the scores, depending on how far apart query and key are.
pub(super) struct Relative<'a> {
    /// `[WIDTH][2 * reach + 1]`: what each head looks for at the distances from `reach` down to `-reach`.
    pub distances: &'a Tensor,
    pub reach: usize,
    /// Added to the queries, for the keys and for the distances.
    pub biases: [&'a [f32]; 2],
}

/// The context of every step. `projected` has the queries, then the keys, then the values.
pub(super) fn attend(cx: &mut Context, projected: &Tensor, relative: Option<&Relative>) -> Tensor {
    let len = projected.len();
    let past = cx.past_keys(projected);
    // What can be seen: everything, or if the past is being kept, only what belongs to it, since it must not depend on
    // what follows.
    let (known, first) = past.as_ref().map_or((projected, WIDTH), |known| (known, 0));
    let count = if let Past::Keep { end, .. } = cx.past { end } else { known.len() };
    let before = known.len() - len;
    let halves = cx.halves;
    let scale = 1.0 / (HEAD as f32).sqrt();
    let scratch = &cx.rt.scratch;
    let mut context = Tensor::new(scratch, WIDTH, len);
    let mut heads: Vec<_> = context.row_groups_mut(HEAD).collect();
    cx.rt.pool.for_each_mut(&mut heads, |head, out| {
        let mut solo = ThreadPool::new(1).expect("one thread is the caller's");
        let known_rows = |part: usize| -> Vec<&[f32]> {
            (0..HEAD).map(|d| &known.row(first + part * WIDTH + head * HEAD + d)[..count]).collect()
        };
        let keys = Matrix::new(halves, &known_rows(0), true);
        let values = Matrix::new(halves, &known_rows(1), false);
        let queries: Vec<&[f32]> = (0..HEAD).map(|d| projected.row(head * HEAD + d)).collect();
        let mut out: Vec<&mut [f32]> = out.iter_mut().collect();
        for start in (0..len).step_by(QUERIES) {
            let steps = start..len.min(start + QUERIES);
            let query = Tensor::from_rows(scratch, HEAD, steps.len(), |d, row| {
                let bias = relative.map_or(0.0, |relative| relative.biases[0][head * HEAD + d]);
                row.iter_mut().zip(&queries[d][steps.clone()]).for_each(|(x, query)| *x = query + bias);
            });
            let mut scores = Tensor::new(scratch, count, steps.len());
            match &keys {
                Matrix::Halves(keys) => keys.multiply(&mut solo, &to_halves(scratch, &query), &mut scores),
                Matrix::Singles(keys) => keys.multiply(&mut solo, &query, &mut scores),
            }
            if let Some(relative) = relative {
                let mut line = vec![0.0; count];
                for (i, step) in steps.clone().enumerate() {
                    relative.scores(head, |d| queries[d][step], before + step, &mut line);
                    scores.rows_mut().zip(&line).for_each(|(row, x)| row[i] += x);
                }
            }
            let mut part = Tensor::new(scratch, HEAD, steps.len());
            match &values {
                Matrix::Halves(values) => {
                    let mut weights = Tensor::new(scratch, count, steps.len());
                    softmax_to_halves(&scores, scale, &mut weights);
                    values.multiply(&mut solo, &weights, &mut part);
                }
                Matrix::Singles(values) => {
                    softmax_columns(&mut scores, scale);
                    values.multiply(&mut solo, &scores, &mut part);
                }
            }
            out.iter_mut().zip(part.rows()).for_each(|(out, part)| out[steps.clone()].copy_from_slice(part));
        }
    });
    drop(heads);
    context
}

impl Relative<'_> {
    /// `out[key]` = (query + bias) . distances(step of the query - key)
    fn scores(&self, head: usize, query: impl Fn(usize) -> f32, step: usize, out: &mut [f32]) {
        const LANES: usize = 32;
        const { assert!(LANES <= PAD) };
        let query: [f32; HEAD] = std::array::from_fn(|d| query(d) + self.biases[1][head * HEAD + d]);
        let first = self.reach - step;
        for (start, out) in (first..).step_by(LANES).zip(out.chunks_mut(LANES)) {
            let mut sums = [0.0f32; LANES];
            for (d, query) in query.iter().enumerate() {
                // The end may lie in the halo.
                let row = &self.distances.padded_row(head * HEAD + d)[PAD + start..][..LANES];
                sums.iter_mut().zip(row).for_each(|(sum, x)| *sum = query.mul_add(*x, *sum));
            }
            out.copy_from_slice(&sums[..out.len()]);
        }
    }
}

/// Keys or values of a head as a matrix to multiply with.
enum Matrix {
    Halves(HalfMatrix),
    Singles(SingleMatrix),
}

impl Matrix {
    /// From its rows, or with `transpose` from its columns.
    fn new(halves: bool, rows: &[&[f32]], transpose: bool) -> Self {
        if halves {
            Self::Halves(HalfMatrix::pack(rows, transpose))
        } else {
            Self::Singles(SingleMatrix::new(rows, transpose))
        }
    }
}

struct SingleMatrix {
    /// As the matrix unit takes it, `[out][in]`, or as the kernels do, `[out / 8][in][8]`.
    values: Vec<f32>,
    outputs: usize,
    inputs: usize,
}

impl SingleMatrix {
    fn new(rows: &[&[f32]], transpose: bool) -> Self {
        let (count, len) = (rows.len(), rows[0].len());
        let (outputs, inputs) = if transpose { (len, count) } else { (count, len) };
        let lanes = if uses_accelerate() { 1 } else { 8 };
        let mut values = vec![0.0; outputs.next_multiple_of(lanes) * inputs];
        for (r, row) in rows.iter().enumerate() {
            for (c, x) in row.iter().enumerate() {
                let (o, i) = if transpose { (c, r) } else { (r, c) };
                values[(o / lanes * inputs + i) * lanes + o % lanes] = *x;
            }
        }
        Self { values, outputs, inputs }
    }

    fn multiply(&self, solo: &mut ThreadPool, x: &Tensor, y: &mut Tensor) {
        let row_major = uses_accelerate();
        let weights = ConvWeights {
            packed: if row_major { &[] } else { &self.values },
            bias: None,
            out_channels: self.outputs,
            in_channels: self.inputs,
            taps: 1,
            row_major: row_major.then_some(&self.values),
        };
        Conv::new(weights).run(solo, x, y);
    }
}

fn to_halves(scratch: &Scratch, x: &Tensor) -> Tensor<u16> {
    Tensor::from_rows(scratch, x.channels(), x.len(), |c, row| half::from_singles(x.row(c), row))
}

/// `x = softmax(x * scale)` down every column.
fn softmax_columns(x: &mut Tensor, scale: f32) {
    let mut largest = vec![f32::NEG_INFINITY; x.len()];
    x.rows().for_each(|row| largest.iter_mut().zip(row).for_each(|(largest, x)| *largest = largest.max(*x)));
    let mut sums = vec![0.0; x.len()];
    for row in x.rows_mut() {
        row.iter_mut().zip(&largest).for_each(|(x, largest)| *x = (*x - largest) * scale);
        map_in_place(row, math::exp, f32::exp);
        sums.iter_mut().zip(row).for_each(|(sum, x)| *sum += *x);
    }
    sums.iter_mut().for_each(|sum| *sum = 1.0 / *sum);
    x.rows_mut().for_each(|row| row.iter_mut().zip(&sums).for_each(|(x, inverse)| *x *= inverse));
}
