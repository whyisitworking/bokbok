//! Bidirectional LSTM.
use super::{Conv, ConvWeights};
use crate::pool::ThreadPool;
use crate::tensor::{Scratch, Tensor};

/// One bidirectional LSTM layer.
///
/// The model's durations hang on these: a predicted length close to a half rounds either way. So the gates use
/// the same operations in the same order as PyTorch, scalar `exp` and `tanh` included.
#[derive(Clone, Copy)]
pub(crate) struct BiLstm<'a> {
    /// Input projections of all four gates in both directions, biases folded in: `[8 * hidden, in]`.
    pub input: ConvWeights<'a>,
    /// Recurrent weights, `[direction][from hidden][gate * hidden]`: transposed, so that a step adds up rows.
    pub recurrent: &'a [f32],
    /// Units per direction.
    pub hidden: usize,
}

impl BiLstm<'_> {
    /// Returns the forward units' outputs followed by the backward units', for every time step.
    pub fn run(&self, pool: &mut ThreadPool, scratch: &Scratch, x: &Tensor) -> Tensor {
        let (hidden, len) = (self.hidden, x.len());
        let gates = 4 * hidden;
        assert_eq!((self.input.out_channels, self.recurrent.len()), (2 * gates, 2 * hidden * gates), "LSTM shape");
        let mut projected = Tensor::new(scratch, 2 * gates, len);
        Conv::new(self.input).run(pool, x, &mut projected);

        let mut outputs = [vec![0.0; len * hidden], vec![0.0; len * hidden]];
        pool.for_each_mut(&mut outputs, |direction, outputs| {
            // One time step per row, since that is the order the recurrence visits them in.
            let mut steps = vec![0.0; len * gates];
            for g in 0..gates {
                let row = projected.row(direction * gates + g);
                steps[g..].iter_mut().step_by(gates).zip(row).for_each(|(step, x)| *step = *x);
            }
            let recurrent = &self.recurrent[direction * hidden * gates..][..hidden * gates];
            let steps = steps.chunks_exact_mut(gates).zip(outputs.chunks_exact_mut(hidden));
            if direction == 0 {
                lstm_steps(steps, recurrent, hidden);
            } else {
                lstm_steps(steps.rev(), recurrent, hidden);
            }
        });

        Tensor::from_rows(scratch, 2 * hidden, len, |c, row| {
            let output = &outputs[c / hidden][c % hidden..];
            row.iter_mut().zip(output.iter().step_by(hidden)).for_each(|(y, h)| *y = *h);
        })
    }
}

/// One direction: runs over `(projected input, output)` pairs in the order given. `recurrent` is
/// `[from hidden][gate * hidden]`.
pub(crate) fn lstm_steps<'a>(
    steps: impl Iterator<Item = (&'a mut [f32], &'a mut [f32])>,
    recurrent: &[f32],
    hidden: usize,
) {
    let mut state = vec![0.0; hidden];
    let mut cell = vec![0.0; hidden];
    for (gates, output) in steps {
        for (h, weights) in state.iter().zip(recurrent.chunks_exact(4 * hidden)) {
            gates.iter_mut().zip(weights).for_each(|(gate, w)| *gate += h * w);
        }
        for (i, (state, cell)) in state.iter_mut().zip(&mut cell).enumerate() {
            let [input, forget, update, expose] = std::array::from_fn(|gate| gates[gate * hidden + i]);
            *cell = sigmoid(forget) * *cell + sigmoid(input) * update.tanh();
            *state = sigmoid(expose) * cell.tanh();
        }
        output.copy_from_slice(&state);
    }
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
