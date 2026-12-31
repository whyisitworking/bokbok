//! Layers of the sound part, and what they keep of a voice's clip.
//!
//! Every piece begins with the voice's clip. The convolutions look only back, but for a few steps at the very start, while
//! in attention everything sees everything. A clip computed beforehand does not see what follows. That is not quite the
//! original, but then the clip is the same every time: it is computed once per voice, and later pieces only need each
//! attention's keys and values and the last inputs of each convolution.
use super::attention::{attend, Relative, WIDTH};
use crate::check;
use crate::cpu;
use crate::error::Result;
use crate::kernels::{
    gelu_exact, half, layer_norm, multiply_halves, silu, uses_accelerate, Conv, ConvWeights, HalfWeights, Residual,
};
use crate::runtime::Runtime;
use crate::tensor::{Scratch, Tensor, PAD};
use crate::weights::{View, Weights};

/// What the layers keep of a clip, in the order in which they ask for it.
pub(super) struct Kept {
    /// The last inputs of convolutions.
    tails: Vec<Tensor>,
    /// Keys, then values.
    attention: Vec<Tensor<u16>>,
    /// Apart from everything that lives shortly.
    scratch: Scratch,
}

pub(super) enum Past<'a> {
    /// The piece is all there is.
    None,
    /// The piece is a clip, whose first `end` steps are kept.
    Keep { to: &'a mut Kept, end: usize },
    /// The piece follows a clip.
    Follow { from: &'a Kept, tail: usize, attention: usize },
}

/// What a pass through the layers needs.
pub(super) struct Context<'a> {
    pub rt: &'a mut Runtime,
    pub past: Past<'a>,
    /// Compute with half precision.
    pub halves: bool,
}

impl Kept {
    pub fn new() -> Self {
        Self { tails: Vec::new(), attention: Vec::new(), scratch: Scratch::new() }
    }
}

impl Context<'_> {
    /// From here on there are twice as many steps.
    pub fn double(&mut self) {
        if let Past::Keep { end, .. } = &mut self.past {
            *end *= 2;
        }
    }

    /// Keeps the keys and values of a clip, or returns those of the clip with the ones that follow.
    pub fn past_keys(&mut self, projected: &Tensor) -> Option<Tensor> {
        match &mut self.past {
            Past::None => None,
            Past::Keep { to, end } => {
                let kept = Tensor::from_rows(&to.scratch, 2 * WIDTH, *end, |c, row| {
                    half::from_singles(&projected.row(WIDTH + c)[..*end], row);
                });
                to.attention.push(kept);
                None
            }
            Past::Follow { from, attention, .. } => {
                let kept = &from.attention[*attention];
                *attention += 1;
                let end = kept.len();
                let mut known = Tensor::new(&self.rt.scratch, 2 * WIDTH, end + projected.len());
                self.rt.pool.for_each_row(&mut known, |c, row| {
                    half::to_singles(kept.row(c), &mut row[..end]);
                    row[end..].copy_from_slice(projected.row(WIDTH + c));
                });
                Some(known)
            }
        }
    }

    /// Keeps the last `back` inputs of a clip, or returns those of the clip with the ones that follow.
    fn past_steps(&mut self, x: &Tensor, back: usize) -> Option<Tensor> {
        match &mut self.past {
            Past::None => None,
            Past::Keep { to, end } => {
                // A very short clip has zeros before it.
                let steps = PAD + *end - back..PAD + *end;
                let kept = Tensor::from_rows(&to.scratch, x.channels(), back, |c, row| {
                    row.copy_from_slice(&x.padded_row(c)[steps.clone()]);
                });
                to.tails.push(kept);
                None
            }
            Past::Follow { from, tail, .. } => {
                let kept = &from.tails[*tail];
                *tail += 1;
                Some(Tensor::from_rows(&self.rt.scratch, x.channels(), back + x.len(), |c, row| {
                    row[..back].copy_from_slice(kept.row(c));
                    row[back..].copy_from_slice(x.row(c));
                }))
            }
        }
    }
}

/// A convolution or, with one tap, a linear layer.
pub(super) struct Layer {
    matrix: Matrix,
    bias: Option<View<f32>>,
    outputs: usize,
    inputs: usize,
    taps: usize,
}

/// `[out / 8][tap][in][8]`
enum Matrix {
    /// To compare with PyTorch, and small layers. With `[tap][out][in]` if Apple's matrix unit is in use.
    Singles(View<f32>, Option<Vec<f32>>),
    Halves(View<u16>),
}

impl Layer {
    pub fn new(weights: &Weights, name: &str, [outputs, inputs, taps]: [usize; 3]) -> Result<Self> {
        let (matrix, bias) = (format!("{name}.weight"), format!("{name}.bias"));
        let shape = [outputs, inputs, taps];
        let bias = weights.has(&bias).then(|| weights.f32(&bias, outputs)).transpose()?;
        let matrix = if weights.is_packed_halves(&matrix) {
            check!(uses_accelerate() || cpu::has_fp16(), "Chatterbox Nano needs a CPU with half precision (ARMv8.2)");
            Matrix::Halves(weights.packed_halves(&matrix, shape)?)
        } else {
            let (packed, actual) = weights.packed(&matrix)?;
            check!(actual == shape, "{matrix} has the shape {actual:?}, not {shape:?}");
            let all = ConvWeights {
                packed: &packed,
                bias: None,
                out_channels: outputs,
                in_channels: inputs,
                taps,
                row_major: None,
            };
            let row_major = uses_accelerate().then(|| all.to_row_major());
            Matrix::Singles(packed, row_major)
        };
        Ok(Self { matrix, bias, outputs, inputs, taps })
    }

    pub fn taps(&self) -> usize {
        self.taps
    }

    /// Outputs, inputs and taps.
    pub fn shape(&self) -> [usize; 3] {
        [self.outputs, self.inputs, self.taps]
    }

    #[cfg(vulkan)]
    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    /// `[out][in][tap]`, from whatever the file holds.
    #[cfg(any(test, vulkan))]
    pub fn plain_weights(&self) -> Vec<f32> {
        let singles;
        let packed: &[f32] = match &self.matrix {
            Matrix::Singles(packed, _) => packed,
            Matrix::Halves(packed) => {
                let mut wide = vec![0.0; packed.len()];
                half::to_singles(packed, &mut wide);
                singles = wide;
                &singles
            }
        };
        let [outputs, inputs, taps] = self.shape();
        let mut plain = vec![0.0; outputs * inputs * taps];
        for (o, row) in plain.chunks_exact_mut(inputs * taps).enumerate() {
            let block = &packed[o / 8 * taps * inputs * 8..];
            for (i, row) in row.chunks_exact_mut(taps).enumerate() {
                row.iter_mut().enumerate().for_each(|(tap, x)| *x = block[(tap * inputs + i) * 8 + o % 8]);
            }
        }
        plain
    }

    /// `y = layer(x) + residual`. `pad` zeros precede `x`.
    pub fn run(&self, rt: &mut Runtime, x: &Tensor, y: &mut Tensor, dilation: usize, pad: usize, residual: Residual) {
        match &self.matrix {
            Matrix::Singles(packed, row_major) => {
                self.run_singles(rt, packed, row_major.as_deref(), x, y, dilation, pad, residual);
            }
            Matrix::Halves(packed) if uses_accelerate() => {
                let row_major = self.widened(rt, packed);
                self.run_singles(rt, &[], Some(row_major.row(0)), x, y, dilation, pad, residual);
            }
            Matrix::Halves(_) => {
                let mut halves = Tensor::new(&rt.scratch, x.channels(), x.len());
                rt.pool.for_each_row(&mut halves, |c, row| half::from_singles(x.row(c), row));
                self.run_halves(rt, &halves, y, dilation, pad, residual);
            }
        }
    }

    /// Whether the input is best given in half precision, to [`run_halves`](Self::run_halves).
    pub fn takes_halves(&self) -> bool {
        matches!(self.matrix, Matrix::Halves(_)) && !uses_accelerate()
    }

    pub fn halves(&self) -> HalfWeights<'_> {
        let Matrix::Halves(packed) = &self.matrix else { panic!("the layer has no half-precision weights") };
        let bias = self.bias.as_deref();
        HalfWeights { packed, bias, out_channels: self.outputs, in_channels: self.inputs, taps: self.taps }
    }

    /// As [`run`](Self::run).
    pub fn run_halves(
        &self,
        rt: &mut Runtime,
        x: &Tensor<u16>,
        y: &mut Tensor,
        dilation: usize,
        pad: usize,
        residual: Residual,
    ) {
        let weights = self.halves();
        if self.taps == 1 {
            multiply_halves(&mut rt.pool, weights, residual, x, y);
        } else {
            Conv::new(weights).dilation(dilation).pad(pad).residual(residual).run_precisely(&mut rt.pool, x, y);
        }
    }

    #[expect(clippy::too_many_arguments, reason = "those of `run`, and the weights in both orders")]
    fn run_singles(
        &self,
        rt: &mut Runtime,
        packed: &[f32],
        row_major: Option<&[f32]>,
        x: &Tensor,
        y: &mut Tensor,
        dilation: usize,
        pad: usize,
        residual: Residual,
    ) {
        let weights = ConvWeights {
            packed,
            bias: self.bias.as_deref(),
            out_channels: self.outputs,
            in_channels: self.inputs,
            taps: self.taps,
            row_major,
        };
        Conv::new(weights).dilation(dilation).pad(pad).residual(residual).run(&mut rt.pool, x, y);
    }

    /// The weights in single precision as `[tap][out][in]`, for Apple's matrix unit. Made for every use: that takes little
    /// of the time, and keeping them would take twice the memory of the file.
    fn widened(&self, rt: &mut Runtime, packed: &[u16]) -> Tensor {
        let (outputs, inputs, taps) = (self.outputs, self.inputs, self.taps);
        let mut all = Tensor::new(&rt.scratch, 1, taps * outputs * inputs);
        // Eight outputs at a time, which lie side by side in the file.
        let mut blocks: Vec<_> = all.row_mut(0).chunks_mut(8 * inputs).enumerate().collect();
        assert!(outputs % 8 == 0 || taps == 1, "blocks of eight outputs");
        rt.pool.for_each_mut(&mut blocks, |_, (i, out)| {
            let (tap, block) = (*i / outputs.div_ceil(8), *i % outputs.div_ceil(8));
            let packed = &packed[(block * taps + tap) * inputs * 8..][..inputs * 8];
            let mut rows: Vec<_> = out.chunks_exact_mut(inputs).collect();
            for (i, eight) in packed.as_chunks::<8>().0.iter().enumerate() {
                let mut singles = [0.0; 8];
                half::to_singles(eight, &mut singles);
                rows.iter_mut().zip(singles).for_each(|(row, x)| row[i] = x);
            }
        });
        drop(blocks);
        all
    }

    /// What a layer that looks as far ahead as back makes of every second step. It computes the others too: such layers
    /// are few.
    pub fn every_second(&self, rt: &mut Runtime, x: &Tensor) -> Tensor {
        let mut all = Tensor::new(&rt.scratch, self.outputs, x.len());
        self.run(rt, x, &mut all, 1, self.taps / 2, Residual::None);
        Tensor::from_rows(&rt.scratch, self.outputs, x.len().div_ceil(2), |c, row| {
            row.iter_mut().zip(all.row(c).iter().step_by(2)).for_each(|(y, x)| *y = *x);
        })
    }

    /// `layer(x) + residual` for a layer that looks only back.
    pub fn causal(&self, cx: &mut Context, x: &Tensor, residual: Residual) -> Tensor {
        let back = self.taps - 1;
        let mut y = Tensor::new(&cx.rt.scratch, self.outputs, x.len());
        match if back > 0 { cx.past_steps(x, back) } else { None } {
            Some(all) => self.run(cx.rt, &all, &mut y, 1, 0, residual),
            None => self.run(cx.rt, x, &mut y, 1, back, residual),
        }
        y
    }
}

/// Layer normalisation.
pub(super) struct Norm {
    gain: View<f32>,
    bias: View<f32>,
    /// Keeps the variance above 0.
    least: f32,
}

impl Norm {
    pub fn new(weights: &Weights, name: &str, channels: usize, least: f32) -> Result<Self> {
        let part = |part: &str| weights.f32(&format!("{name}.{part}"), channels);
        Ok(Self { gain: part("weight")?, bias: part("bias")?, least })
    }

    /// Gain, bias, and what is added to the variance.
    #[cfg(vulkan)]
    pub fn parts(&self) -> (&[f32], &[f32], f32) {
        (&self.gain, &self.bias, self.least)
    }

    pub fn run(&self, rt: &mut Runtime, x: &mut Tensor) {
        layer_norm(&mut rt.pool, x, Some((&self.gain, &self.bias)), self.least);
    }

    /// As [`run`](Self::run), but leaves `x` as it is.
    pub fn of(&self, rt: &mut Runtime, x: &Tensor) -> Tensor {
        let mut y = Tensor::new(&rt.scratch, x.channels(), x.len());
        rt.pool.for_each_row(&mut y, |c, row| row.copy_from_slice(x.row(c)));
        self.run(rt, &mut y);
        y
    }
}

/// Attention, and then two linear layers.
pub(super) struct Transformer {
    pub norm: Norm,
    /// To queries, keys and values.
    pub projections: Layer,
    pub out: Layer,
    pub inner_norm: Norm,
    pub inner: Layer,
    pub inner_out: Layer,
}

impl Transformer {
    /// `relative` is the encoder's; the decoder has none, and another activation.
    pub fn run(&self, cx: &mut Context, x: &Tensor, relative: Option<&Relative>) -> Tensor {
        let normed = self.norm.of(cx.rt, x);
        let projected = self.projections.causal(cx, &normed, Residual::None);
        drop(normed);
        let context = attend(cx, &projected, relative);
        drop(projected);
        let x = self.out.causal(cx, &context, Residual::Add(x));
        drop(context);
        let normed = self.inner_norm.of(cx.rt, &x);
        let mut inner = self.inner.causal(cx, &normed, Residual::None);
        drop(normed);
        match relative {
            Some(_) => silu(&mut cx.rt.pool, &mut inner),
            None => gelu_exact(&mut cx.rt.pool, &mut inner),
        }
        self.inner_out.causal(cx, &inner, Residual::Add(&x))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::model;
    use super::*;

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn plain_weights_are_the_files() {
        let files = ["chatterbox_nano_fp32.ktw", "chatterbox_nano.ktw"].map(|file| Weights::open(model(file)).unwrap());
        for (name, shape) in [
            ("flow.encoder.encoders.0.self_attn.qkv", [3 * WIDTH, WIDTH, 1]),
            ("flow.encoder.pre_lookahead_layer.conv1", [WIDTH, WIDTH, 4]),
            ("flow.encoder.up_layer.conv", [WIDTH, WIDTH, 5]),
            ("flow.encoder_proj", [80, WIDTH, 1]),
        ] {
            let [singles, halves] = files.each_ref().map(|file| Layer::new(file, name, shape).unwrap());
            let plain = singles.plain_weights();
            assert_eq!(plain.len(), shape.iter().product());
            // The same numbers as the matrix unit gets, `[tap][out][in]`.
            let all = ConvWeights {
                packed: match &singles.matrix {
                    Matrix::Singles(packed, _) => packed,
                    Matrix::Halves(_) => panic!("{name}: not in single precision"),
                },
                bias: None,
                out_channels: shape[0],
                in_channels: shape[1],
                taps: shape[2],
                row_major: None,
            };
            let [outputs, inputs, taps] = shape;
            for (i, x) in all.to_row_major().iter().enumerate() {
                let (tap, o, i) = (i / (outputs * inputs), i / inputs % outputs, i % inputs);
                assert_eq!(*x, plain[(o * inputs + i) * taps + tap], "{name}: {o}, {i}, {tap}");
            }
            let mut rounded = vec![0; plain.len()];
            half::from_singles(&plain, &mut rounded);
            let mut back = vec![0.0; plain.len()];
            half::to_singles(&rounded, &mut back);
            let is_half = matches!(halves.matrix, Matrix::Halves(_));
            assert_eq!(halves.plain_weights(), if is_half { back } else { plain }, "{name}");
        }
    }
}
