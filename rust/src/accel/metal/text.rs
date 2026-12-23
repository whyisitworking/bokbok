//! The layers of the text model, a [`Bert`], on the GPU.
//!
//! In half precision, except for the sums, the attention's scores and what goes into the normalisations. A text is
//! one submission with seven steps per layer. The kernels and the memory layout are in `text.metal`.
//!
//! Unlike the Adreno's, this GPU is sooner done than the CPU with texts of any length, even if it has to wake up first.
use super::device::{Buffer, Dispatch, Gpu, Grid, Kernel, Push, ALIGNMENT};
use super::{compile, instantiate, GpuConv, Packer};
use crate::accel::common::text_patience;
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::half;
use crate::model::{Bert, Runtime};
use crate::tensor::Tensor;
use std::sync::Arc;

/// Tokens that one invocation of a kernel computes, other than of the normalisations.
const TILE: usize = 16;
/// Tokens that the attention takes in at a time. Texts are padded to a multiple of this.
const KEYS: usize = 32;

struct Kernels {
    projections: Kernel,
    attend: Kernel,
    attention_out: Kernel,
    ffn_in: Kernel,
    ffn_out: Kernel,
    norm: Kernel,
    norm_single: Kernel,
}

pub(super) struct TextModel {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    projections: GpuConv,
    attention_out: GpuConv,
    attention_norm: Norm,
    ffn_in: GpuConv,
    ffn_out: GpuConv,
    ffn_norm: Norm,
    /// In half precision.
    weights: Buffer,
    /// Biases and normalisations.
    params: Buffer,
    size: Size,
    work: Option<Work>,
    pending: Option<Pending>,
}

#[derive(Clone, Copy)]
struct Size {
    hidden: usize,
    ffn: usize,
    heads: usize,
    layers: usize,
    /// The longest text, with padding.
    tokens: usize,
}

/// Bytes in [`TextModel::params`].
struct Norm {
    gain: usize,
    offset: usize,
}

enum Pending {
    /// The GPU is at work on this many tokens.
    Started(usize),
    /// Read out early, to free the GPU for something else.
    Done(Result<Tensor>),
}

/// Buffers sized for the longest text so far.
struct Work {
    /// Tokens that fit.
    tokens: usize,
    input: Buffer,
    /// What goes from layer to layer.
    hidden: Buffer,
    projected: Buffer,
    scores: Buffer,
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
            hidden: config.bert_hidden,
            ffn: config.bert_ffn,
            heads: config.bert_heads,
            layers: config.bert_layers,
            tokens: config.max_tokens.next_multiple_of(KEYS),
        };
        let mut packer = Packer::default();
        // All at once: a copy that grows leaves its old buffers with the system's allocator, see `tests/memory.rs`.
        let weights = size.hidden * (4 * size.hidden + 2 * size.ffn);
        packer.weights.reserve_exact(weights + 4 * ALIGNMENT);
        let mut linear = |layer| packer.conv(layer, layer.singles().bias);
        let (projections, attention_out) = (linear(&bert.projections), linear(&bert.attention_out));
        let (ffn_in, ffn_out) = (linear(&bert.ffn_in), linear(&bert.ffn_out));
        // Channels that had to be padded would end up in the normalisations.
        let sizes = [projections.shape.outputs / 3, ffn_out.shape.outputs, ffn_in.shape.outputs];
        check!(
            sizes == [size.hidden, size.hidden, size.ffn] && size.hidden.is_multiple_of(size.heads),
            "the text model has an unsuitable shape for the GPU"
        );
        let mut row = |values: &[f32]| {
            let at = Packer::align(&mut packer.params);
            packer.params.extend(values);
            at
        };
        let mut norm = |gain: &[f32], offset: &[f32]| Norm { gain: row(gain), offset: row(offset) };
        let attention_norm = norm(&bert.attention_norm.0, &bert.attention_norm.1);
        let ffn_norm = norm(&bert.ffn_norm.0, &bert.ffn_norm.1);
        let (weights, params) = packer.upload(gpu)?;
        let kernels = Kernels::new(gpu, size, [&projections, &attention_out, &ffn_in, &ffn_out])?;
        Ok(Self {
            gpu: Arc::clone(gpu),
            kernels,
            projections,
            attention_out,
            attention_norm,
            ffn_in,
            ffn_out,
            ffn_norm,
            weights,
            params,
            size,
            work: None,
            pending: None,
        })
    }

    /// Starts to do what [`Bert::layers`] does.
    pub fn start(&mut self, rt: &mut Runtime, x: &Tensor) -> Result<()> {
        self.pending = None;
        // The buffers cannot be written before.
        self.gpu.wait()?;
        let tokens = x.len().next_multiple_of(KEYS);
        check!((1..=self.size.tokens).contains(&tokens), "a text of a length that the GPU cannot do");
        let mut work = match self.work.take().filter(|work| work.tokens >= tokens) {
            Some(work) => work,
            None => Work::new(&self.gpu, self.size, tokens)?,
        };
        write(rt, x, &mut work.input);
        self.gpu.submit(&self.steps(&work, x.len()), text_patience(x.len()))?;
        self.work = Some(work);
        self.pending = Some(Pending::Started(x.len()));
        Ok(())
    }

    /// Reads the result as soon as it is there, if one is being computed. Does not use the GPU after that.
    pub fn collect(&mut self, rt: &mut Runtime) {
        if let Some(Pending::Started(len)) = self.pending {
            self.pending = Some(Pending::Done(self.read(rt, len)));
        }
    }

    pub fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.collect(rt);
        match self.pending.take() {
            Some(Pending::Done(result)) => result,
            _ => Err(Error::new("no text was started on the GPU")),
        }
    }

    fn read(&mut self, rt: &mut Runtime, len: usize) -> Result<Tensor> {
        self.gpu.wait()?;
        let work = self.work.as_mut().ok_or_else(|| Error::new("no text was started on the GPU"))?;
        let mut hidden = Tensor::new(&rt.scratch, self.size.hidden, len);
        let from = work.output.singles();
        rt.pool.for_each_row(&mut hidden, |c, row| {
            row.iter_mut().zip(from[c..].iter().step_by(self.size.hidden)).for_each(|(to, from)| *to = *from);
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

    /// See `Bert::layer`. One dispatch after another.
    fn steps<'a>(&'a self, work: &'a Work, len: usize) -> Vec<Vec<Dispatch<'a>>> {
        let (kernels, Size { hidden, heads, layers, .. }) = (&self.kernels, self.size);
        let tokens = len.next_multiple_of(KEYS);
        let step = |kernel, bindings, groups| {
            let scale = 1.0 / ((hidden / heads) as f32).sqrt();
            let push = Push { len: len as i32, stride: tokens as i32, scale, ..Push::default() };
            vec![Dispatch { kernel, bindings, push, grid: Grid::SimdGroups(groups) }]
        };
        let linear = |kernel, layer: &GpuConv, from, residual: Option<&'a Buffer>, to| {
            let mut bindings = vec![(from, 0), (&self.weights, layer.weights), (&self.params, layer.params)];
            bindings.extend(residual.into_iter().chain([to]).map(|buffer| (buffer, 0)));
            step(kernel, bindings, tokens / TILE * layer.shape.outputs / layer.shape.width())
        };
        let normalize = |kernel, norm: &Norm, to| {
            let bindings = vec![(&work.sum, 0), (&self.params, norm.gain), (&self.params, norm.offset), (to, 0)];
            step(kernel, bindings, tokens)
        };
        let layer = |i: usize| {
            let from = if i == 0 { &work.input } else { &work.hidden };
            let last = if i + 1 == layers {
                normalize(&kernels.norm_single, &self.ffn_norm, &work.output)
            } else {
                normalize(&kernels.norm, &self.ffn_norm, &work.hidden)
            };
            let attention = vec![(&work.projected, 0), (&work.scores, 0), (&work.context, 0)];
            [
                linear(&kernels.projections, &self.projections, from, None, &work.projected),
                step(&kernels.attend, attention, tokens / TILE * heads),
                linear(&kernels.attention_out, &self.attention_out, &work.context, Some(from), &work.sum),
                normalize(&kernels.norm, &self.attention_norm, &work.attended),
                linear(&kernels.ffn_in, &self.ffn_in, &work.attended, None, &work.inner),
                linear(&kernels.ffn_out, &self.ffn_out, &work.inner, Some(&work.attended), &work.sum),
                last,
            ]
        };
        (0..layers).flat_map(layer).collect()
    }
}

impl Kernels {
    /// `layers` are the projections, the attention's output, and the two of the feed-forward network.
    fn new(gpu: &Gpu, size: Size, layers: [&GpuConv; 4]) -> Result<Self> {
        let Size { hidden, heads, tokens, .. } = size;
        let mut source = constants(tokens);
        source += include_str!("common.metal");
        source += include_str!("text.metal");
        let [projections, attention_out, ffn_in, ffn_out] =
            layers.map(|layer| format!("{}, {}, {}", layer.shape.inputs, layer.shape.outputs, layer.shape.width()));
        let kernels = [
            ("projections", format!("linear<{projections}, false>")),
            ("attention", format!("attend<{hidden}, {}>", hidden / heads)),
            ("attention_out", format!("linear_residual<{attention_out}>")),
            ("ffn_in", format!("linear<{ffn_in}, true>")),
            ("ffn_out", format!("linear_residual<{ffn_out}>")),
            ("norm", format!("layer_norm<{hidden}, half4>")),
            ("norm_single", format!("layer_norm<{hidden}, float4>")),
        ];
        kernels.iter().for_each(|(name, instance)| instantiate(&mut source, name, instance));
        let library = gpu.library(&source)?;
        let [projections, attend, attention_out, ffn_in, ffn_out, norm, norm_single] =
            compile(&library, kernels.map(|(name, _)| name))?;
        Ok(Self { projections, attend, attention_out, ffn_in, ffn_out, norm, norm_single })
    }
}

fn constants(longest: usize) -> String {
    format!("constant int TILE = {TILE}, KEYS = {KEYS}, MAX_TOKENS = {longest};\n")
}

impl Work {
    fn new(gpu: &Arc<Gpu>, size: Size, tokens: usize) -> Result<Self> {
        let Size { hidden, ffn, heads, .. } = size;
        let halves = |channels: usize| gpu.buffer(2 * channels * tokens);
        let singles = |channels: usize| gpu.buffer(4 * channels * tokens);
        Ok(Self {
            tokens,
            input: halves(hidden)?,
            hidden: halves(hidden)?,
            projected: halves(3 * hidden)?,
            scores: singles(heads * tokens)?,
            context: halves(hidden)?,
            attended: halves(hidden)?,
            inner: halves(ffn)?,
            sum: singles(hidden)?,
            output: singles(hidden)?,
        })
    }

    fn bytes(&self) -> usize {
        let Self { tokens: _, input, hidden, projected, scores, context, attended, inner, sum, output } = self;
        let all = [input, hidden, projected, scores, context, attended, inner, sum, output];
        all.into_iter().map(Buffer::size).sum()
    }
}

/// Copies a tensor into the kernels' layout, with zeros past its end.
fn write(rt: &mut Runtime, x: &Tensor, buffer: &mut Buffer) {
    let channels = x.channels();
    let rows = &mut buffer.halves_mut()[..channels * x.len().next_multiple_of(KEYS)];
    let mut parts: Vec<_> = rows.chunks_exact_mut(channels * KEYS).collect();
    rt.pool.for_each_mut(&mut parts, |i, out| {
        out.fill(0);
        for c in 0..channels {
            let to = out[c..].iter_mut().step_by(channels);
            to.zip(&x.row(c)[i * KEYS..]).for_each(|(to, from)| *to = half::from_f32(*from));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::device::tests::hang;
    use super::super::tests::assert_steps_are_sound;
    use super::*;
    use crate::accel::tests::model;

    /// Like its namesake for the vocoder.
    fn extents(text: &TextModel, dispatch: &Dispatch) -> (Vec<usize>, Vec<usize>) {
        let (kernels, Size { hidden, heads, tokens: most, .. }) = (&text.kernels, text.size);
        let Grid::SimdGroups(groups) = dispatch.grid else { panic!("every kernel runs in SIMD groups") };
        let (len, tokens) = (dispatch.push.len as usize, dispatch.push.stride as usize);
        assert!(len <= tokens && tokens <= most && tokens.is_multiple_of(KEYS));
        let is = |kernel| std::ptr::eq(dispatch.kernel, kernel);
        let covered = |parts: usize| {
            assert!(groups.is_multiple_of(parts) && groups / parts * TILE == tokens);
        };
        for (kernel, layer, residual) in [
            (&kernels.projections, &text.projections, false),
            (&kernels.attention_out, &text.attention_out, true),
            (&kernels.ffn_in, &text.ffn_in, false),
            (&kernels.ffn_out, &text.ffn_out, true),
        ] {
            if is(kernel) {
                let (inputs, outputs) = (layer.shape.inputs, layer.shape.outputs);
                covered(outputs / layer.shape.width());
                let mut reads = vec![2 * inputs * tokens, 2 * inputs * outputs, 4 * outputs];
                reads.extend(residual.then_some(2 * outputs * tokens));
                return (reads, vec![if residual { 4 } else { 2 } * outputs * tokens]);
            }
        }
        if is(&kernels.attend) {
            covered(heads);
            return (vec![2 * 3 * hidden * tokens], vec![4 * heads * tokens * tokens, 2 * hidden * tokens]);
        }
        assert!(groups == tokens && (is(&kernels.norm) || is(&kernels.norm_single)));
        let size = if is(&kernels.norm) { 2 } else { 4 };
        (vec![4 * hidden * tokens, 4 * hidden, 4 * hidden], vec![size * hidden * tokens])
    }

    #[test]
    fn nothing_reaches_past_a_buffer_or_races() {
        for name in ["nano.ktw", "pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let Ok(gpu) = Gpu::open() else {
                assert!(std::env::var_os("KT_REQUIRE_GPU").is_none());
                return;
            };
            let text = TextModel::new(&gpu, model.text_model()).unwrap();
            assert!(constants(text.size.tokens).ends_with("MAX_TOKENS = 512;\n"), "room for the attention's weights");
            for len in 1..=512usize {
                let work = Work::new(&gpu, text.size, len.next_multiple_of(KEYS)).unwrap();
                let steps = text.steps(&work, len);
                assert_eq!(steps.len(), 7 * text.size.layers);
                assert_steps_are_sound(&steps, |dispatch| extents(&text, dispatch), &format!("{name}, {len} tokens"));
            }
        }
    }

    #[test]
    fn lengths_out_of_range_are_errors() {
        let Some(model) = model("pico.ktw") else { return };
        let Ok(gpu) = Gpu::open() else { return };
        let mut text = TextModel::new(&gpu, model.text_model()).unwrap();
        let rt = &mut Runtime::new(1).unwrap();
        for len in [0, 513, 2000] {
            let x = Tensor::new(&rt.scratch, text.size.hidden, len);
            assert!(text.start(rt, &x).is_err() && text.finish(rt).is_err(), "{len}");
        }
    }

    #[test]
    fn a_gpu_that_hangs_is_an_error_and_not_a_panic() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let Ok(gpu) = Gpu::open() else { return };
        let mut text = TextModel::new(&gpu, model.text_model()).unwrap();
        let rt = &mut Runtime::new(1).unwrap();
        let x = Tensor::new(&rt.scratch, text.size.hidden, 20);
        text.start(rt, &x).unwrap();
        gpu.wait().unwrap();
        let _never = hang(&gpu, std::time::Duration::from_millis(200));
        assert!(text.start(rt, &x).is_err() && text.finish(rt).is_err());
    }
}
