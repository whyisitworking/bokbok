//! The layers of the text model, a [`Bert`], on the GPU.
//!
//! In half precision, except for the sums, the attention's scores and what goes into the normalisations. A text is
//! one submission with nine steps per layer. The memory layout is in `shaders/text.glsl`.
use super::device::{Binding, Buffer, Dispatch, Gpu, Kernel, Kind, Placement, Push, Texels, MAX_DISPATCHES};
use super::{interleaved, Packed, WORKGROUP};
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::half;
use crate::model::{Bert, ConvLayer, Runtime};
use crate::tensor::Tensor;
use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::Arc;
use std::time::Duration;

const STEPS_PER_LAYER: usize = 9;
/// `TOKENS` in `linear.comp`.
const LINEAR_TOKENS: usize = 2;
/// The strides' divisor, and how many tokens an invocation of the attention computes.
const TOKEN_GROUP: usize = 4;
/// The length from which a text is done sooner on the GPU than in int8 on the CPU. That may depend on nothing but the
/// text: the results differ a little, and the same text should always sound the same.
///
/// Measured on a Snapdragon 8 Elite at full speed, with two threads and one text at a time, where the GPU goes to sleep
/// in between and needs 10 to 15 ms to wake up. Both nano and pico break even at about this length. When the GPU is
/// awake or the CPU throttled, shorter texts would gain too.
pub(super) const MIN_TOKENS: usize = 100;

struct Kernels {
    linear: Kernel,
    linear_gelu: Kernel,
    linear_residual: Kernel,
    scores: Kernel,
    softmax: Kernel,
    context: Kernel,
    norm: Kernel,
    norm_single: Kernel,
}

pub(super) struct TextModel {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    projections: Linear,
    attention_out: Linear,
    attention_norm: Norm,
    ffn_in: Linear,
    ffn_out: Linear,
    ffn_norm: Norm,
    /// The half-precision weights, which the layers have views of.
    _weights: Buffer,
    /// Biases and normalisations.
    singles: Buffer,
    size: Size,
    work: Option<Work>,
    pending: Option<Pending>,
}

/// Groups of four channels where nothing else is said.
#[derive(Clone, Copy)]
struct Size {
    hidden: usize,
    ffn: usize,
    heads: usize,
    layers: usize,
}

struct Linear {
    weights: Texels,
    /// Bytes in [`TextModel::singles`].
    bias: Range<usize>,
    outputs: usize,
    inputs: usize,
}

/// Bytes in [`TextModel::singles`].
struct Norm {
    gain: Range<usize>,
    offset: Range<usize>,
}

enum Pending {
    /// The GPU is at work on this many tokens.
    Started(usize),
    /// Read out early, to free the GPU for something else.
    Done(Result<Tensor>),
}

/// Buffers sized for the longest text so far.
struct Work {
    stride: usize,
    input: Buffer,
    /// What goes from layer to layer.
    hidden: Buffer,
    projected: Buffer,
    scores: Buffer,
    attention: Buffer,
    /// The context, or later the inner activations' result.
    context: Buffer,
    attended: Buffer,
    inner: Buffer,
    /// What is about to be normalised.
    sum: Buffer,
    output: Buffer,
}

impl TextModel {
    pub fn new(gpu: &Arc<Gpu>, bert: &Bert) -> Result<Self> {
        let config = &bert.config;
        let size = Size {
            hidden: config.bert_hidden / 4,
            ffn: config.bert_ffn / 4,
            heads: config.bert_heads,
            layers: config.bert_layers,
        };
        check!(
            size.hidden.is_multiple_of(size.heads) && size.layers * STEPS_PER_LAYER <= MAX_DISPATCHES as usize,
            "the text model has an unsuitable shape for the GPU"
        );
        let longest = config.max_tokens.next_multiple_of(TOKEN_GROUP);
        check!(gpu.fits(size.most_texels(longest)), "this GPU's buffers are too small");

        let mut halves = Packed::<u16>::default();
        let mut singles = Packed::<f32>::default();
        let layers = [&bert.projections, &bert.attention_out, &bert.ffn_in, &bert.ffn_out];
        let parts = layers.map(|layer| halves.push(interleaved(layer).map(half::from_f32)));
        let mut weights = gpu.buffer(2 * halves.data.len(), Placement::Upload, true)?;
        weights.halves_mut()[..halves.data.len()].copy_from_slice(&halves.data);
        let mut linear = |i: usize| Linear::new(gpu, layers[i], &weights, parts[i].clone(), &mut singles);
        let (projections, attention_out, ffn_in, ffn_out) = (linear(0)?, linear(1)?, linear(2)?, linear(3)?);
        let mut norm = |(gain, offset): (&[f32], &[f32])| Norm {
            gain: singles.push_channels(gain),
            offset: singles.push_channels(offset),
        };
        Ok(Self {
            kernels: Kernels::new(gpu)?,
            projections,
            attention_out,
            attention_norm: norm((&bert.attention_norm.0, &bert.attention_norm.1)),
            ffn_in,
            ffn_out,
            ffn_norm: norm((&bert.ffn_norm.0, &bert.ffn_norm.1)),
            _weights: weights,
            singles: singles.upload(gpu)?,
            size,
            work: None,
            pending: None,
            gpu: Arc::clone(gpu),
        })
    }

    /// Starts to do what [`Bert::layers`] does.
    pub fn start(&mut self, rt: &mut Runtime, x: &Tensor) -> Result<()> {
        self.pending = None;
        let stride = x.len().next_multiple_of(TOKEN_GROUP);
        let mut work = match self.work.take().filter(|work| work.stride >= stride) {
            Some(work) => work,
            None => Work::new(&self.gpu, self.size, stride)?,
        };
        write(rt, x, stride, &mut work.input);
        self.gpu.submit(&self.steps(&work, x.len(), stride), patience(x.len()))?;
        self.work = Some(work);
        self.pending = Some(Pending::Started(x.len()));
        Ok(())
    }

    /// Reads the result as soon as it is there, if one is being computed. Does not use the GPU after that.
    pub fn collect(&mut self, rt: &mut Runtime) {
        if let Some(Pending::Started(tokens)) = self.pending {
            self.pending = Some(Pending::Done(self.read(rt, tokens)));
        }
    }

    pub fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.collect(rt);
        match self.pending.take() {
            Some(Pending::Done(result)) => result,
            _ => Err(Error::new("no text was started on the GPU")),
        }
    }

    fn read(&mut self, rt: &mut Runtime, tokens: usize) -> Result<Tensor> {
        self.gpu.wait()?;
        let work = self.work.as_mut().ok_or_else(|| Error::new("no text was started on the GPU"))?;
        let mut hidden = Tensor::new(&rt.scratch, 4 * self.size.hidden, tokens);
        let (from, stride) = (work.output.singles(), tokens.next_multiple_of(TOKEN_GROUP));
        rt.pool.for_each_row(&mut hidden, |c, row| {
            let group = from[4 * (c / 4 * stride)..].as_chunks::<4>().0;
            row.iter_mut().zip(group).for_each(|(x, group)| *x = group[c % 4]);
        });
        check!(hidden.rows().flatten().all(|x| x.is_finite()), "the GPU's result is not finite");
        Ok(hidden)
    }

    pub fn working_bytes(&self) -> usize {
        self.work.as_ref().map_or(0, Work::bytes)
    }

    pub fn trim(&mut self) {
        self.pending = None;
        self.work = None;
    }

    /// See `Bert::layer`.
    fn steps<'a>(&'a self, work: &'a Work, len: usize, stride: usize) -> Vec<Dispatch<'a>> {
        use Binding::{AllStorage, AllTexels, Storage};
        let (kernels, Size { hidden, heads, layers, .. }) = (&self.kernels, self.size);
        let step = |kernel, bindings, outputs: usize, inputs: usize, invocations: usize| Dispatch {
            kernel,
            bindings,
            push: Push {
                len: len as i32,
                stride: stride as i32,
                outputs: outputs as i32,
                inputs: inputs as i32,
                heads: heads as i32,
                scale: 1.0 / ((4 * hidden / heads) as f32).sqrt(),
                ..Push::default()
            },
            workgroups: [invocations.div_ceil(WORKGROUP) as u32, 1, 1],
        };
        let linear = |kernel, layer: &'a Linear, from, to, residual: Option<&'a Buffer>| {
            let bias = Storage(&self.singles, layer.bias.clone());
            let mut bindings = vec![AllTexels(from), Binding::Texels(&layer.weights), bias, AllStorage(to)];
            bindings.extend(residual.map(AllTexels));
            step(kernel, bindings, layer.outputs, layer.inputs, stride / LINEAR_TOKENS * layer.outputs)
        };
        let normalize = |kernel, norm: &'a Norm, to| {
            let affine = [&norm.gain, &norm.offset].map(|part| Storage(&self.singles, part.clone()));
            let [gain, offset] = affine;
            step(kernel, vec![AllStorage(&work.sum), gain, offset, AllStorage(to)], hidden, hidden, stride)
        };
        let (projected, attention) = (|| AllTexels(&work.projected), &work.attention);
        let rows = stride / TOKEN_GROUP;
        let layer = |i: usize| {
            let from = if i == 0 { &work.input } else { &work.hidden };
            let last = if i + 1 == layers {
                normalize(&kernels.norm_single, &self.ffn_norm, &work.output)
            } else {
                normalize(&kernels.norm, &self.ffn_norm, &work.hidden)
            };
            let attend = |kernel, bindings, invocations| step(kernel, bindings, hidden, hidden, invocations);
            [
                linear(&kernels.linear, &self.projections, from, &work.projected, None),
                attend(&kernels.scores, vec![projected(), AllStorage(&work.scores)], rows * rows * heads),
                attend(&kernels.softmax, vec![AllStorage(&work.scores), AllStorage(attention)], stride * heads),
                attend(
                    &kernels.context,
                    vec![projected(), AllTexels(attention), AllStorage(&work.context)],
                    rows * hidden,
                ),
                linear(&kernels.linear_residual, &self.attention_out, &work.context, &work.sum, Some(from)),
                normalize(&kernels.norm, &self.attention_norm, &work.attended),
                linear(&kernels.linear_gelu, &self.ffn_in, &work.attended, &work.inner, None),
                linear(&kernels.linear_residual, &self.ffn_out, &work.inner, &work.sum, Some(&work.attended)),
                last,
            ]
        };
        let steps: Vec<_> = (0..layers).flat_map(layer).collect();
        debug_assert_eq!(steps.len(), layers * STEPS_PER_LAYER);
        steps
    }
}

impl Size {
    /// The size of the largest buffer that shaders read as texels. See [`Work`].
    fn most_texels(self, stride: usize) -> usize {
        stride * (3 * self.hidden).max(self.ffn).max(self.heads * stride / 4)
    }
}

impl Linear {
    fn new(
        gpu: &Arc<Gpu>,
        layer: &ConvLayer,
        weights: &Buffer,
        part: Range<usize>,
        singles: &mut Packed<f32>,
    ) -> Result<Self> {
        let layer = layer.singles();
        Ok(Self {
            weights: gpu.texels(weights, part)?,
            bias: singles.push_channels(layer.bias.unwrap_or(&vec![0.0; layer.out_channels])),
            outputs: layer.out_channels / 4,
            inputs: layer.in_channels / 4,
        })
    }
}

impl Kernels {
    /// One thread each, as compiling is slow, and the driver does it on the calling thread.
    fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        use Kind::{Storage as S, Texels as T};
        type Source = (&'static [u8], &'static [Kind], &'static [i32]);
        const SOURCES: [Source; 8] = [
            (include_bytes!("shaders/linear.spv"), &[T, T, S, S], &[0]),
            (include_bytes!("shaders/linear.spv"), &[T, T, S, S], &[1]),
            (include_bytes!("shaders/linear_residual.spv"), &[T, T, S, S, T], &[]),
            (include_bytes!("shaders/scores.spv"), &[T, S], &[]),
            (include_bytes!("shaders/softmax.spv"), &[S, S], &[]),
            (include_bytes!("shaders/context.spv"), &[T, T, S], &[]),
            (include_bytes!("shaders/layer_norm.spv"), &[S, S, S, S], &[]),
            (include_bytes!("shaders/layer_norm_single.spv"), &[S, S, S, S], &[]),
        ];
        std::thread::scope(|scope| {
            let compile = |(spirv, kinds, constants): Source| {
                let compile = move || gpu.kernel(spirv, kinds, constants);
                let thread = std::thread::Builder::new().spawn_scoped(scope, compile);
                thread.map_err(|e| Error::new(format!("cannot start a thread: {e}")))
            };
            let threads = SOURCES.map(compile);
            let kernels = threads.map(|thread| thread?.join().unwrap_or_else(|panic| resume_unwind(panic)));
            let [linear, linear_gelu, linear_residual, scores, softmax, context, norm, norm_single] = kernels;
            Ok(Self {
                linear: linear?,
                linear_gelu: linear_gelu?,
                linear_residual: linear_residual?,
                scores: scores?,
                softmax: softmax?,
                context: context?,
                norm: norm?,
                norm_single: norm_single?,
            })
        })
    }
}

impl Work {
    fn new(gpu: &Arc<Gpu>, size: Size, stride: usize) -> Result<Self> {
        let Size { hidden, ffn, heads, .. } = size;
        let scores = heads * stride / 4;
        let halves = |channels: usize, placement| gpu.buffer(8 * channels * stride, placement, true);
        let singles = |channels: usize, placement| gpu.buffer(16 * channels * stride, placement, false);
        Ok(Self {
            stride,
            input: halves(hidden, Placement::Upload)?,
            hidden: halves(hidden, Placement::Device)?,
            projected: halves(3 * hidden, Placement::Device)?,
            scores: singles(scores, Placement::Device)?,
            attention: halves(scores, Placement::Device)?,
            context: halves(hidden, Placement::Device)?,
            attended: halves(hidden, Placement::Device)?,
            inner: halves(ffn, Placement::Device)?,
            sum: singles(hidden, Placement::Device)?,
            output: singles(hidden, Placement::Readback)?,
        })
    }

    fn bytes(&self) -> usize {
        let all = [
            &self.input,
            &self.hidden,
            &self.projected,
            &self.scores,
            &self.attention,
            &self.context,
            &self.attended,
            &self.inner,
            &self.sum,
            &self.output,
        ];
        all.into_iter().map(Buffer::size).sum()
    }
}

/// How long a text of this many tokens may take. Like `patience` in the parent module, about a tenth of the time that
/// speaking it takes, and a second for whatever else the GPU is busy with.
fn patience(tokens: usize) -> Duration {
    Duration::from_secs(1) + tokens as u32 * Duration::from_millis(5)
}

/// Copies a tensor into the shaders' layout, with zeros past its end.
fn write(rt: &mut Runtime, x: &Tensor, stride: usize, buffer: &mut Buffer) {
    let mut groups: Vec<_> = buffer.halves_mut().chunks_exact_mut(4 * stride).take(x.channels() / 4).collect();
    rt.pool.for_each_mut(&mut groups, |group, out| {
        let rows: [&[f32]; 4] = std::array::from_fn(|c| x.row(4 * group + c));
        for (t, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *out = rows.map(|row| row.get(t).map_or(0, |&x| half::from_f32(x)));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_and_library_agree_on_the_layout() {
        let layout = include_str!("shaders/text.glsl");
        assert!(layout.contains(&format!("local_size_x = {WORKGROUP})")));
        assert!(include_str!("shaders/linear.comp").contains(&format!("#define TOKENS {LINEAR_TOKENS}\n")));
        assert!(layout.contains(&format!("offset = {})", std::mem::offset_of!(Push, heads))));
    }
}
