//! The vocoder core on a GPU, through Vulkan 1.1 with half-precision arithmetic.
//!
//! The big convolutions take their inputs and weights in half precision, sum over the taps in half precision, and
//! over the channels in single precision, as does everything between them. The shaders are in `shaders`, with their memory layout in
//! `common.glsl`; `shaders/build.sh` compiles them.
//!
//! The text model has its own shaders, in the same folder, and its own file: [`text`].
//!
//! An utterance is one submission of about 120 steps, or 160 for the big models. It cannot be cut up along time,
//! because the normalisations look at all of it.
mod device;
mod text;

use super::Backend;
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::half;
use crate::model::{
    Bert, ConvLayer, CoreInputs, Runtime, SnakeBlock, SnakeConv, Stage, VocoderCore, BINS, OUTPUT_SLOPE, UPSAMPLE_SLOPE,
};
use crate::tensor::Tensor;
use device::{Binding, Buffer, Dispatch, Gpu, Kernel, Kind, Placement, Push, Texels, ALIGNMENT};
use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::Arc;
use std::time::Duration;
use text::TextModel;

/// Zeros on both sides of each row: `HALO` in the shaders. More than the longest reach of a convolution.
const HALO: usize = 32;
/// Invocations per workgroup, `WIDTH` in the shaders, and time steps for those that compute `STEPS` each.
const WORKGROUP: usize = 64;
const GROUP_STEPS: usize = 4 * WORKGROUP;
/// Working memory for texts up to this many time steps (of the last stage, 30 s) is kept for the next one.
const KEEP_STEPS: usize = 30 * STEPS_PER_SECOND;
const STEPS_PER_SECOND: usize = 4800;
/// The GPU must be able to take on texts of this many seconds. Pieces are rarely longer.
const MIN_SECONDS: usize = 20;

struct Kernels {
    /// Specialised for the [`SnakeShape`]s in use.
    snake_convs: Vec<(SnakeShape, Kernel)>,
    moments: Kernel,
    affine: Kernel,
    snake: Kernel,
    /// Of the features and what the residual blocks made, before the upsampling and before the last convolution.
    average: Kernel,
    average_half: Kernel,
    upsample: Kernel,
    conv: Kernel,
}

pub(super) struct VulkanBackend {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    stages: [GpuStage; 2],
    spectrum: GpuConv,
    /// The half-precision weights, which the stages have views of.
    _halves: Buffer,
    /// Weights in single precision, and biases.
    singles: Buffer,
    /// Bias, alpha, gain and offset of every snake convolution. The last two depend on the style.
    params: Buffer,
    work: Option<Work>,
    /// Time steps of the text that the GPU is working on.
    started: Option<usize>,
    text: Option<TextModel>,
}

/// A small convolution in single precision. Ranges are bytes in [`VulkanBackend::singles`].
struct GpuConv {
    weights: Range<usize>,
    bias: Range<usize>,
    /// Groups of four channels.
    outputs: usize,
    inputs: usize,
    taps: usize,
}

struct GpuStage {
    /// Groups of four channels.
    channels: usize,
    inputs: usize,
    rate: usize,
    excitation: GpuConv,
    excitation_block: GpuBlock,
    upsample: Texels,
    upsample_bias: Range<usize>,
    blocks: Vec<GpuBlock>,
}

/// Groups of four channels, and taps.
type SnakeShape = [usize; 2];

struct GpuBlock {
    /// Which of [`Kernels::snake_convs`].
    conv: usize,
    taps: usize,
    /// In the order they run: dilated, plain, dilated, ...
    layers: Vec<GpuLayer>,
}

struct GpuLayer {
    weights: Texels,
    /// Bytes in [`VulkanBackend::params`].
    params: Range<usize>,
    dilation: usize,
}

/// Buffers sized for the longest text so far.
struct Work {
    /// Time steps of the last stage that fit.
    steps: usize,
    features: Buffer,
    coarse: Buffer,
    excitation: Buffer,
    /// The input of the upsampling, activated.
    activated_features: Buffer,
    /// The input of a snake convolution, activated.
    activated: Buffer,
    /// The copies of the signal that go through the residual blocks: two or three.
    streams: Vec<Buffer>,
    middle: Buffer,
    moments: Buffer,
    affine: Buffer,
    spectrum: Buffer,
}

impl VulkanBackend {
    pub fn new(core: &VocoderCore) -> Result<Self> {
        let gpu = Gpu::open()?;
        let mut halves = Packed::<u16>::default();
        let mut singles = Packed::<f32>::default();
        let plans = core.stages.each_ref().map(|stage| StagePlan::new(stage, &mut halves));
        let mut params = Packed::<f32>::default();

        let mut weights = gpu.buffer(2 * halves.data.len(), Placement::Upload, true)?;
        weights.halves_mut()[..halves.data.len()].copy_from_slice(&halves.data);
        let kernels = Kernels::new(&gpu, core)?;
        let mut stage =
            |i: usize| GpuStage::new(&gpu, &kernels, &core.stages[i], &plans[i], &weights, &mut singles, &mut params);
        let stages = [stage(0)?, stage(1)?];
        let steps = MIN_SECONDS * STEPS_PER_SECOND;
        check!(can_hold(&gpu, most_elements(&stages, steps / 60, steps)), "this GPU's buffers are too small");
        let spectrum = GpuConv::new(&core.spectrum, &mut singles);
        Ok(Self {
            kernels,
            stages,
            spectrum,
            _halves: weights,
            singles: singles.upload(&gpu)?,
            params: params.upload(&gpu)?,
            work: None,
            started: None,
            text: None,
            gpu,
        })
    }

    /// Writes the part of the parameters that depends on the style.
    fn set_style(&mut self, core: &VocoderCore, style: &[f32]) {
        let params = self.params.singles_mut();
        for (gpu, stage) in self.stages.iter().zip(&core.stages) {
            for (gpu, block) in gpu.blocks().zip(blocks(stage)) {
                for (gpu, layer) in gpu.layers.iter().zip(layers(block)) {
                    let affine = layer.0.norm.after_normalizing(style);
                    let own = &mut params[gpu.params.start / 4..gpu.params.end / 4];
                    let (_, dynamic) = own.split_at_mut(own.len() / 2);
                    let (gain, offset) = dynamic.split_at_mut(dynamic.len() / 2);
                    gain[..affine.gain.len()].copy_from_slice(&affine.gain);
                    offset[..affine.offset.len()].copy_from_slice(&affine.offset);
                }
            }
        }
    }
}

impl Backend for VulkanBackend {
    fn fits(&self, inputs: &CoreInputs) -> bool {
        can_hold(&self.gpu, most_elements(&self.stages, inputs.features.len(), inputs.excitation.len()))
    }

    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()> {
        self.started = None;
        // The GPU does one thing at a time, and whoever wants the text later should not have to wait for this.
        if let Some(text) = &mut self.text {
            text.collect(rt);
        }
        self.gpu.wait()?;
        self.set_style(core, style);
        let steps = inputs.excitation.len();
        let mut work = match self.work.take().filter(|work| work.steps >= steps) {
            Some(work) => work,
            None => Work::new(&self.gpu, &self.stages, &self.spectrum, inputs)?,
        };
        write(rt, &inputs.features, &mut work.features);
        write(rt, &inputs.coarse, &mut work.coarse);
        write(rt, &inputs.excitation, &mut work.excitation);

        let mut recorder = Recorder { core: self, work: &work, steps: Vec::new() };
        let len = inputs.features.len() * self.stages[0].rate;
        let features = vec![&work.features; work.streams.len()];
        let from = (inputs.features.len(), &features[..]);
        recorder.stage(&self.stages[0], from, (&work.coarse, inputs.coarse.len()), len, false);
        let streams: Vec<_> = work.streams.iter().collect();
        let from = (len, &streams[..]);
        recorder.stage(&self.stages[1], from, (&work.excitation, steps), steps, true);
        recorder.output(steps);
        self.gpu.submit(&recorder.steps, patience(steps))?;
        self.work = Some(work);
        self.started = Some(steps);
        Ok(())
    }

    fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        let (Some(steps), Some(work)) = (self.started.take(), &mut self.work) else {
            return Err(Error::new("nothing was started on the GPU"));
        };
        self.gpu.wait()?;
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, steps);
        read(rt, &mut work.spectrum, &mut spectrum);
        self.work.take_if(|work| work.steps > KEEP_STEPS);
        check!(spectrum.rows().flatten().all(|x| x.is_finite()), "the GPU's result is not finite");
        Ok(spectrum)
    }

    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        self.text = None;
        self.gpu.wait()?;
        self.text = bert.map(|bert| TextModel::new(&self.gpu, bert)).transpose()?;
        Ok(())
    }

    fn takes_text(&self, tokens: usize) -> bool {
        self.text.is_some() && tokens >= text::MIN_TOKENS
    }

    fn start_text(&mut self, rt: &mut Runtime, _bert: &Bert, x: &Tensor) -> Result<()> {
        self.text.as_mut().ok_or_else(|| Error::new("the GPU has no text model"))?.start(rt, x)
    }

    fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.text.as_mut().ok_or_else(|| Error::new("the GPU has no text model"))?.finish(rt)
    }

    fn working_bytes(&self) -> usize {
        self.work.as_ref().map_or(0, Work::bytes) + self.text.as_ref().map_or(0, TextModel::working_bytes)
    }

    fn trim(&mut self) {
        self.started = None;
        self.work = None;
        if let Some(text) = &mut self.text {
            text.trim();
        }
    }
}

/// Lists the steps of one run.
struct Recorder<'a> {
    core: &'a VulkanBackend,
    work: &'a Work,
    steps: Vec<Dispatch<'a>>,
}

impl<'a> Recorder<'a> {
    /// See [`Stage`]. `from` is the length of the input and as many buffers as there are streams, whose average it is.
    fn stage(
        &mut self,
        stage: &'a GpuStage,
        (input_len, from): (usize, &[&'a Buffer]),
        (excitation, excitation_len): (&'a Buffer, usize),
        len: usize,
        mirror: bool,
    ) {
        let (kernels, work) = (&self.core.kernels, self.work);
        let (stream, other) = (&work.streams[0], &work.streams[1]);
        self.average(&kernels.average_half, from, &work.activated_features, stage.inputs, input_len, UPSAMPLE_SLOPE);

        // The steering signal is made where the upsampled signal is added to it.
        self.conv(&stage.excitation, (excitation, excitation_len), stream, len, 0);
        self.block(&stage.excitation_block, stream, stage.channels, len);
        self.steps.push(Dispatch {
            kernel: &kernels.upsample,
            bindings: vec![
                Binding::AllTexels(&work.activated_features),
                Binding::Texels(&stage.upsample),
                Binding::Storage(&self.core.singles, stage.upsample_bias.clone()),
                Binding::AllStorage(stream),
                Binding::AllStorage(other),
            ],
            push: Push {
                inputs: stage.inputs as i32,
                input_stride: stride(input_len) as i32,
                taps: stage.rate as i32,
                pad: (stage.rate / 2) as i32,
                flag: mirror.into(),
                ..shape(len, stage.channels)
            },
            // One more step of the input than there is: the second half of its last filter.
            workgroups: [(input_len + 1).div_ceil(GROUP_STEPS) as u32, stage.channels as u32, stage.rate as u32],
        });
        for copy in &work.streams[2..] {
            // The average of a signal with itself, and a leaky ReLU that does nothing.
            let same = vec![stream; work.streams.len()];
            self.average(&kernels.average, &same, copy, stage.channels, len, 1.0);
        }
        for (block, stream) in stage.blocks.iter().zip(&work.streams) {
            self.block(block, stream, stage.channels, len);
        }
    }

    /// The last convolution, from the streams to the spectrum.
    fn output(&mut self, len: usize) {
        let (work, conv) = (self.work, &self.core.spectrum);
        let average = &self.core.kernels.average;
        let streams: Vec<_> = work.streams.iter().collect();
        self.average(average, &streams, &work.middle, conv.inputs, len, OUTPUT_SLOPE);
        self.conv(conv, (&work.middle, len), &work.spectrum, len, conv.taps / 2);
    }

    /// See [`SnakeBlock`]. Works in place.
    fn block(&mut self, block: &'a GpuBlock, stream: &'a Buffer, channels: usize, len: usize) {
        let (work, kernels) = (self.work, &self.core.kernels);
        let groups = len.div_ceil(GROUP_STEPS);
        let push = Push { groups: groups as i32, ..shape(len, channels) };
        self.steps.push(Dispatch {
            kernel: &kernels.moments,
            bindings: vec![Binding::AllStorage(stream), Binding::AllStorage(&work.moments)],
            push,
            workgroups: [groups as u32, channels as u32, 1],
        });
        for (i, layer) in block.layers.iter().enumerate() {
            let residual = i % 2 == 1;
            let (from, to) = if residual { (&work.middle, stream) } else { (stream, &work.middle) };
            let params = || Binding::Storage(&self.core.params, layer.params.clone());
            self.steps.push(Dispatch {
                kernel: &kernels.affine,
                bindings: vec![params(), Binding::AllStorage(&work.moments), Binding::AllStorage(&work.affine)],
                push,
                workgroups: [channels.div_ceil(WORKGROUP) as u32, 1, 1],
            });
            self.steps.push(Dispatch {
                kernel: &kernels.snake,
                bindings: vec![
                    Binding::AllStorage(from),
                    params(),
                    Binding::AllStorage(&work.affine),
                    Binding::AllStorage(&work.activated),
                ],
                push,
                workgroups: workgroups(stride(len), channels),
            });
            self.steps.push(Dispatch {
                kernel: &kernels.snake_convs[block.conv].1,
                bindings: vec![
                    Binding::AllTexels(&work.activated),
                    Binding::Texels(&layer.weights),
                    Binding::AllStorage(to),
                    params(),
                    Binding::AllStorage(&work.moments),
                ],
                push: Push {
                    dilation: layer.dilation as i32,
                    pad: ((block.taps - 1) * layer.dilation / 2) as i32,
                    flag: residual.into(),
                    ..push
                },
                workgroups: [groups as u32, channels as u32, 1],
            });
        }
    }

    fn average(
        &mut self,
        kernel: &'a Kernel,
        from: &[&'a Buffer],
        to: &'a Buffer,
        channels: usize,
        len: usize,
        slope: f32,
    ) {
        self.steps.push(Dispatch {
            kernel,
            // The shader has room for three, and does not look at the last if there are only two.
            bindings: vec![
                Binding::AllStorage(from[0]),
                Binding::AllStorage(from[1]),
                Binding::AllStorage(from[from.len() - 1]),
                Binding::AllStorage(to),
            ],
            push: Push { slope, ..shape(len, channels) },
            workgroups: workgroups(stride(len), channels),
        });
    }

    fn conv(&mut self, conv: &GpuConv, (from, input_len): (&'a Buffer, usize), to: &'a Buffer, len: usize, pad: usize) {
        let singles = &self.core.singles;
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.conv,
            bindings: vec![
                Binding::AllStorage(from),
                Binding::Storage(singles, conv.weights.clone()),
                Binding::Storage(singles, conv.bias.clone()),
                Binding::AllStorage(to),
            ],
            push: Push {
                inputs: conv.inputs as i32,
                input_stride: stride(input_len) as i32,
                taps: conv.taps as i32,
                pad: pad as i32,
                ..shape(len, conv.outputs)
            },
            workgroups: [len.div_ceil(GROUP_STEPS) as u32, conv.outputs as u32, 1],
        });
    }
}

/// How long to wait for a text before the CPU does it instead. A GPU this slow would be of no use, and nobody
/// should wait longer than necessary if it hangs.
fn patience(steps: usize) -> Duration {
    Duration::from_secs(1) + Duration::from_secs_f64(steps as f64 / STEPS_PER_SECOND as f64 / 10.0)
}

/// Whether the working memory can have buffers of this many elements, in halves that shaders read as texels and in
/// singles.
fn can_hold(gpu: &Gpu, elements: usize) -> bool {
    gpu.fits(elements) && gpu.fits_singles(elements)
}

/// The elements of the largest buffer. See [`Work`].
fn most_elements(stages: &[GpuStage; 2], frames: usize, steps: usize) -> usize {
    let middle = frames * stages[0].rate;
    let inputs = [(stages[0].inputs, frames), (stages[1].inputs, middle)];
    let signals = [(stages[0].channels, middle), (stages[1].channels, steps)];
    let sizes = inputs.into_iter().chain(signals).map(|(channels, len)| channels * stride(len));
    sizes.max().unwrap_or(0) + GROUP_STEPS
}

/// Elements between two groups of channels.
fn stride(len: usize) -> usize {
    len + 2 * HALO
}

fn shape(len: usize, channels: usize) -> Push {
    Push { len: len as i32, stride: stride(len) as i32, outputs: channels as i32, ..Push::default() }
}

/// For shaders that compute one element per invocation.
fn workgroups(elements: usize, channels: usize) -> [u32; 3] {
    [elements.div_ceil(WORKGROUP) as u32, channels as u32, 1]
}

fn blocks(stage: &Stage) -> impl Iterator<Item = &SnakeBlock> {
    [&stage.excitation_block].into_iter().chain(&stage.blocks)
}

fn snake_shape(block: &SnakeBlock) -> SnakeShape {
    [block.rounds[0].plain.conv.singles().out_channels.div_ceil(4), block.kernel]
}

/// A block's convolutions with their dilations, in the order they run.
fn layers(block: &SnakeBlock) -> impl Iterator<Item = (&SnakeConv, usize)> {
    block.rounds.iter().flat_map(|round| [(&round.dilated, round.dilation), (&round.plain, 1)])
}

/// Data gathered for one buffer, in parts that shaders can bind by themselves.
struct Packed<T> {
    data: Vec<T>,
}

impl<T> Default for Packed<T> {
    fn default() -> Self {
        Self { data: Vec::new() }
    }
}

impl<T: Copy + Default> Packed<T> {
    /// Appends a part and returns where it is, in bytes.
    fn push(&mut self, part: impl IntoIterator<Item = T>) -> Range<usize> {
        self.data.resize(self.data.len().next_multiple_of(ALIGNMENT / size_of::<T>()), T::default());
        let start = self.data.len();
        self.data.extend(part);
        start * size_of::<T>()..self.data.len() * size_of::<T>()
    }
}

impl Packed<f32> {
    /// Appends one value per channel, filled up to groups of four.
    fn push_channels(&mut self, values: &[f32]) -> Range<usize> {
        self.push(padded(values))
    }

    fn upload(&self, gpu: &Arc<Gpu>) -> Result<Buffer> {
        let mut buffer = gpu.buffer(size_of_val(&*self.data), Placement::Upload, false)?;
        buffer.singles_mut()[..self.data.len()].copy_from_slice(&self.data);
        Ok(buffer)
    }
}

fn padded(values: &[f32]) -> impl Iterator<Item = f32> + '_ {
    values.iter().copied().chain(std::iter::repeat(0.0)).take(values.len().next_multiple_of(4))
}

/// A convolution's weights in the shaders' order: `[out / 4][in / 4][tap][in % 4][out % 4]`.
fn interleaved(conv: &ConvLayer) -> impl Iterator<Item = f32> + '_ {
    let weights = conv.singles();
    let (outputs, inputs, taps) = (weights.out_channels, weights.in_channels, weights.taps);
    (0..outputs.div_ceil(4)).flat_map(move |o| {
        (0..inputs.div_ceil(4) * taps * 16).map(move |at| {
            let (i, k, i4, o4) = (at / (taps * 16), at / 16 % taps, at / 4 % 4, at % 4);
            let (o, i) = (4 * o + o4, 4 * i + i4);
            if o < outputs && i < inputs {
                weights.at(o, i, k)
            } else {
                0.0
            }
        })
    })
}

/// Where a stage's half-precision weights are. They come first, since views of them need the finished buffer.
struct StagePlan {
    upsample: Range<usize>,
    blocks: Vec<Vec<Range<usize>>>,
}

impl StagePlan {
    fn new(stage: &Stage, halves: &mut Packed<u16>) -> Self {
        let block = |halves: &mut Packed<u16>, block| {
            layers(block).map(|(layer, _)| halves.push(interleaved(&layer.conv).map(half::from_f32))).collect()
        };
        Self {
            blocks: blocks(stage).map(|snakes| block(halves, snakes)).collect(),
            upsample: halves.push(stage.upsample.phases.iter().flat_map(interleaved).map(half::from_f32)),
        }
    }
}

impl GpuStage {
    fn new(
        gpu: &Arc<Gpu>,
        kernels: &Kernels,
        stage: &Stage,
        plan: &StagePlan,
        weights: &Buffer,
        singles: &mut Packed<f32>,
        params: &mut Packed<f32>,
    ) -> Result<Self> {
        let phase = stage.upsample.phases[0].singles();
        let mut block = |i: usize, block| GpuBlock::new(gpu, kernels, block, &plan.blocks[i], weights, params);
        Ok(Self {
            channels: phase.out_channels.div_ceil(4),
            inputs: phase.in_channels.div_ceil(4),
            rate: stage.upsample.phases.len(),
            excitation: GpuConv::new(&stage.excitation, singles),
            excitation_block: block(0, &stage.excitation_block)?,
            blocks: stage.blocks.iter().enumerate().map(|(i, snakes)| block(i + 1, snakes)).collect::<Result<_>>()?,
            upsample: gpu.texels(weights, plan.upsample.clone())?,
            upsample_bias: singles.push_channels(&stage.upsample.bias),
        })
    }

    /// In the same order as [`blocks`].
    fn blocks(&self) -> impl Iterator<Item = &GpuBlock> {
        [&self.excitation_block].into_iter().chain(&self.blocks)
    }
}

impl GpuBlock {
    fn new(
        gpu: &Arc<Gpu>,
        kernels: &Kernels,
        block: &SnakeBlock,
        weights: &[Range<usize>],
        buffer: &Buffer,
        params: &mut Packed<f32>,
    ) -> Result<Self> {
        let channels = block.rounds[0].plain.conv.singles().out_channels;
        let reach = (block.kernel - 1) * block.rounds.iter().map(|round| round.dilation).max().unwrap_or(1) / 2;
        check!(reach <= HALO, "a convolution reaches too far for the GPU");
        let layers = layers(block).zip(weights).map(|((layer, dilation), weights)| {
            let bias = layer.conv.singles().bias.unwrap_or_default();
            // The gain and offset come later, with the style.
            let unset = vec![0.0; 2 * channels.next_multiple_of(4)];
            let params = params.push(padded(bias).chain(padded(&layer.alpha)).chain(unset));
            check!(params.len() == 16 * channels.next_multiple_of(4), "a convolution without a bias");
            Ok(GpuLayer { weights: gpu.texels(buffer, weights.clone())?, params, dilation })
        });
        Ok(Self {
            layers: layers.collect::<Result<_>>()?,
            conv: kernels.snake_convs.iter().position(|(shape, _)| *shape == snake_shape(block)).unwrap_or_default(),
            taps: block.kernel,
        })
    }
}

impl GpuConv {
    fn new(conv: &ConvLayer, singles: &mut Packed<f32>) -> Self {
        let weights = conv.singles();
        Self {
            weights: singles.push(interleaved(conv)),
            bias: singles.push_channels(weights.bias.unwrap_or(&vec![0.0; weights.out_channels])),
            outputs: weights.out_channels.div_ceil(4),
            inputs: weights.in_channels.div_ceil(4),
            taps: weights.taps,
        }
    }
}

impl Kernels {
    /// Compiling is slow, and the driver does it on the calling thread, so the big shaders get one each.
    fn new(gpu: &Arc<Gpu>, core: &VocoderCore) -> Result<Self> {
        const STORAGE: [Kind; 4] = [Kind::Storage; 4];
        const TEXELS: [Kind; 5] = [Kind::Texels, Kind::Texels, Kind::Storage, Kind::Storage, Kind::Storage];
        let streams = core.stages[0].blocks.len();
        check!(matches!(streams, 2 | 3) && core.stages[1].blocks.len() == streams, "no shader for this vocoder");
        let mut shapes: Vec<SnakeShape> = core.stages.iter().flat_map(blocks).map(snake_shape).collect();
        shapes.sort_unstable();
        shapes.dedup();
        let snake_conv = |shape: SnakeShape| {
            let constants = shape.map(|size| size as i32);
            Ok((shape, gpu.kernel(include_bytes!("shaders/snake_conv.spv"), &TEXELS, &constants)?))
        };
        std::thread::scope(|scope| {
            let spawn = |shape| std::thread::Builder::new().spawn_scoped(scope, move || snake_conv(shape));
            let compiling: std::io::Result<Vec<_>> = shapes.into_iter().map(spawn).collect();
            let compiling = compiling.map_err(|e| Error::new(format!("cannot start a thread: {e}")))?;
            let small = Self {
                snake_convs: Vec::new(),
                moments: gpu.kernel(include_bytes!("shaders/moments.spv"), &STORAGE[..2], &[])?,
                affine: gpu.kernel(include_bytes!("shaders/affine.spv"), &STORAGE[..3], &[])?,
                snake: gpu.kernel(include_bytes!("shaders/snake.spv"), &STORAGE, &[])?,
                average: gpu.kernel(include_bytes!("shaders/average.spv"), &STORAGE, &[streams as i32])?,
                average_half: gpu.kernel(include_bytes!("shaders/average_half.spv"), &STORAGE, &[streams as i32])?,
                upsample: gpu.kernel(include_bytes!("shaders/upsample.spv"), &TEXELS, &[])?,
                conv: gpu.kernel(include_bytes!("shaders/conv.spv"), &STORAGE, &[])?,
            };
            let snake_convs = compiling.into_iter().map(|thread| thread.join().unwrap_or_else(|p| resume_unwind(p)));
            Ok(Self { snake_convs: snake_convs.collect::<Result<_>>()?, ..small })
        })
    }
}

impl Work {
    fn new(gpu: &Arc<Gpu>, stages: &[GpuStage; 2], spectrum: &GpuConv, inputs: &CoreInputs) -> Result<Self> {
        let steps = inputs.excitation.len();
        let frames = inputs.features.len();
        let lens = [frames * stages[0].rate, steps];
        // Elements of a tensor, and the most of the two stages for buffers that both use.
        let elements = |channels: usize, len: usize| channels * stride(len);
        let either =
            |size: &dyn Fn(&GpuStage, usize) -> usize| size(&stages[0], lens[0]).max(size(&stages[1], lens[1]));
        let signal = either(&|stage, len| elements(stage.channels, len));
        // A workgroup that reaches past the end of a text loads what is there before it drops the result.
        let singles = |elements: usize, placement| gpu.buffer(16 * (elements + GROUP_STEPS), placement, false);
        let halves = |elements: usize| gpu.buffer(8 * (elements + GROUP_STEPS), Placement::Device, true);
        let features = elements(stages[0].inputs, frames);
        Ok(Self {
            steps,
            features: singles(features, Placement::Upload)?,
            coarse: singles(elements(stages[0].excitation.inputs, inputs.coarse.len()), Placement::Upload)?,
            excitation: singles(elements(stages[1].excitation.inputs, steps), Placement::Upload)?,
            activated_features: halves(features.max(elements(stages[1].inputs, lens[0])))?,
            activated: halves(signal)?,
            streams: stages[0].blocks.iter().map(|_| singles(signal, Placement::Device)).collect::<Result<_>>()?,
            middle: singles(signal, Placement::Device)?,
            moments: singles(2 * either(&|stage, len| stage.channels * len.div_ceil(GROUP_STEPS)), Placement::Device)?,
            affine: singles(2 * stages[0].channels.max(stages[1].channels), Placement::Device)?,
            spectrum: singles(elements(spectrum.outputs, steps), Placement::Readback)?,
        })
    }
}

impl Work {
    fn bytes(&self) -> usize {
        let inputs = [&self.features, &self.coarse, &self.excitation, &self.activated_features, &self.activated];
        let rest = [&self.middle, &self.moments, &self.affine, &self.spectrum];
        inputs.into_iter().chain(rest).chain(&self.streams).map(Buffer::size).sum()
    }
}

/// Copies a tensor into the shaders' layout, halos included.
fn write(rt: &mut Runtime, x: &Tensor, buffer: &mut Buffer) {
    let row_len = 4 * stride(x.len());
    let mut groups: Vec<_> = buffer.singles_mut().chunks_exact_mut(row_len).take(x.channels().div_ceil(4)).collect();
    rt.pool.for_each_mut(&mut groups, |group, out| {
        let rows: [Option<&[f32]>; 4] =
            std::array::from_fn(|c| (4 * group + c < x.channels()).then(|| x.row(4 * group + c)));
        let (before, rest) = out.split_at_mut(4 * HALO);
        let (inside, after) = rest.split_at_mut(4 * x.len());
        before.fill(0.0);
        after.fill(0.0);
        for (t, out) in inside.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *out = rows.map(|row| row.map_or(0.0, |row| row[t]));
        }
    });
}

/// The reverse of [`write`].
fn read(rt: &mut Runtime, buffer: &mut Buffer, x: &mut Tensor) {
    let (from, len) = (buffer.singles(), x.len());
    rt.pool.for_each_row(x, |c, row| {
        let group = &from[4 * (c / 4 * stride(len) + HALO)..][..4 * len];
        row.iter_mut().zip(group.as_chunks::<4>().0).for_each(|(x, group)| *x = group[c % 4]);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_and_library_agree_on_the_layout() {
        let source = include_str!("shaders/common.glsl");
        let constant = |name: &str| -> usize {
            let value = source.lines().find_map(|line| line.strip_prefix(&format!("#define {name} ")));
            value.and_then(|value| value.split_whitespace().next()).unwrap().parse().unwrap()
        };
        assert_eq!(constant("HALO"), HALO);
        assert_eq!(constant("WIDTH"), WORKGROUP);
        assert_eq!(constant("WIDTH") * constant("STEPS"), GROUP_STEPS);
    }

    #[test]
    fn a_hang_holds_nobody_up_for_long() {
        assert_eq!(patience(0), Duration::from_secs(1), "also what the self-test may take");
        assert_eq!(patience(20 * STEPS_PER_SECOND), Duration::from_secs(3));
    }
}
