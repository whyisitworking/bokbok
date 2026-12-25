//! The vocoder core, decoder included, and the text model on a Mac's GPU, through Metal 4.
//!
//! The convolutions are matrix products from Apple's Metal Performance Primitives, which run on the neural accelerators
//! of GPUs that have them (from the M5 on). They take their inputs and weights in half precision; everything between
//! them is in single precision. The kernels are in `vocoder.metal`. They are compiled when the backend is made, for the
//! shapes of the model at hand, which takes about half a second the first time on a Mac. After that the system
//! remembers them.
//!
//! An utterance is one submission. It cannot be cut up along time, because the normalisations look at all of it.
//! The text model has its own kernels and its own file: [`text`].
mod device;
mod text;

use super::common::{big_convs, blocks, layers, patience, residual_blocks, residual_convs, KEEP_STEPS, RESIDUAL_SCALE};
use super::{Backend, TextBackend};
use crate::check;
use crate::error::{Error, Result};
use crate::model::{
    AdaIn, Bert, ConvLayer, CoreInputs, ResidualBlock, Runtime, SnakeBlock, Stage, VocoderCore, BINS, OUTPUT_SLOPE,
    UPSAMPLE_SLOPE,
};
use crate::simd::F32x4;
use crate::tensor::Tensor;
use device::{Buffer, Dispatch, Gpu, Grid, Kernel, Library, Push, ALIGNMENT};
use std::fmt::Write;
use std::panic::resume_unwind;
use std::sync::Arc;
use text::TextModel;

/// Time steps before and after the signal in every tensor. More than the longest reach of a convolution, and than what
/// the last tile adds to that.
const HALO: usize = 64;
/// Time steps that one invocation of a convolution computes.
const TILE: usize = 16;
/// Time steps that one invocation of `moments` adds up.
const ROWS: usize = 256;
/// The matrix products take channels in multiples of this.
const CHANNELS: usize = 16;

struct Kernels {
    convs: Vec<(Shape, Kernel)>,
    moments: Kernel,
    affine: Kernel,
    snake: Kernel,
    leaky: Kernel,
    leaky_double: Kernel,
    add: Kernel,
    copy: Kernel,
    average: Kernel,
}

/// What a convolution's kernel is made for. Channels are rounded up to [`CHANNELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Shape {
    inputs: usize,
    outputs: usize,
    taps: usize,
}

pub(super) struct MetalBackend {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    plan: Plan,
    /// All weights, in half precision.
    weights: Buffer,
    /// Four rows for every snake convolution: bias, alpha, gain and offset. The last two depend on the style. The same
    /// for every normalisation in the decoder, which has no use for the first two. One row for every other
    /// convolution: the bias. Then [`GpuDecoder::identity`], and the weights that double the time axis.
    params: Buffer,
    text: Option<TextModel>,
    work: Option<Work>,
    /// Time steps of the text that the GPU is working on.
    started: Option<usize>,
}

/// The steps of the model, and where their weights are.
struct Plan {
    decoder: GpuDecoder,
    stages: [GpuStage; 2],
    spectrum: GpuConv,
}

/// Offsets are in bytes, in [`MetalBackend::params`].
struct GpuDecoder {
    /// Each hands its result to the next. The last doubles the time axis.
    blocks: Vec<GpuResidualBlock>,
    /// Gains of one and offsets of zero.
    identity: usize,
    /// Weights with which [`Kernels::leaky_double`] repeats every step.
    repeat: usize,
}

/// See [`ResidualBlock`]. Offsets are in bytes, in [`MetalBackend::params`].
struct GpuResidualBlock {
    norm1: usize,
    upsample: Option<usize>,
    conv1: GpuConv,
    norm2: usize,
    /// These two include the factor that the block's result is scaled by.
    conv2: GpuConv,
    shortcut: GpuConv,
}

struct GpuConv {
    /// Which of [`Kernels::convs`].
    kernel: usize,
    shape: Shape,
    /// In bytes, in [`MetalBackend::weights`].
    weights: usize,
    /// In bytes, in [`MetalBackend::params`].
    params: usize,
}

struct GpuStage {
    channels: usize,
    excitation: GpuConv,
    excitation_block: GpuBlock,
    /// One for each phase of the output.
    upsample: Vec<GpuConv>,
    /// Two or three.
    blocks: Vec<GpuBlock>,
}

/// Convolutions with their dilations, in the order they run: dilated, plain, dilated, ...
struct GpuBlock {
    layers: Vec<(GpuConv, usize)>,
}

/// Buffers sized for the longest text so far.
struct Work {
    /// Time steps of the last stage that fit.
    steps: usize,
    /// The input of the decoder's first block.
    front: Buffer,
    /// What the decoder's blocks hand on, in turn, next to the channels that join it.
    relay: [Buffer; 2],
    /// The decoder's output.
    features: Buffer,
    coarse: Buffer,
    excitation: Buffer,
    /// One for each of a stage's blocks that work side by side.
    lanes: Vec<Lane>,
    spectrum: Buffer,
}

/// What a [`GpuBlock`] works with. Those with different ones can run at the same time.
struct Lane {
    /// The signal that goes through the block.
    stream: Buffer,
    middle: Buffer,
    /// The input of a convolution, in half precision.
    activated: Buffer,
    moments: Buffer,
    affine: Buffer,
}

impl MetalBackend {
    pub fn new(core: &VocoderCore) -> Result<Self> {
        let streams = core.stages[0].blocks.len();
        check!(matches!(streams, 2 | 3) && core.stages[1].blocks.len() == streams, "no kernels for this vocoder");
        let gpu = Gpu::open()?;
        let small = [&core.stages[0].excitation, &core.stages[1].excitation, &core.spectrum];
        let decoded = residual_blocks(core).flat_map(residual_convs);
        let mut packer = Packer::with_room_for(decoded.chain(core.stages.iter().flat_map(big_convs)).chain(small));
        let decoder = GpuDecoder::new(core, &mut packer)?;
        let mut stage = |i: usize| GpuStage::new(&core.stages[i], &mut packer);
        let stages = [stage(0)?, stage(1)?];
        let spectrum = packer.conv(&core.spectrum, core.spectrum.singles().bias);
        let (weights, params) = packer.upload(&gpu)?;
        let kernels = Kernels::new(&gpu, &packer.shapes, streams)?;
        let plan = Plan { decoder, stages, spectrum };
        Ok(Self { gpu, kernels, plan, weights, params, text: None, work: None, started: None })
    }

    /// Writes the part of the parameters that depends on the style.
    fn set_style(&mut self, core: &VocoderCore, style: &[f32]) {
        let params = self.params.singles_mut();
        let mut write = |at: usize, channels: usize, norm: &AdaIn| {
            let affine = norm.after_normalizing(style);
            let (gain, offset) = params[at / 4 + 2 * channels..][..2 * channels].split_at_mut(channels);
            gain[..affine.gain.len()].copy_from_slice(&affine.gain);
            offset[..affine.offset.len()].copy_from_slice(&affine.offset);
        };
        for (gpu, block) in self.plan.decoder.blocks.iter().zip(residual_blocks(core)) {
            write(gpu.norm1, gpu.conv1.shape.inputs, &block.norm1);
            write(gpu.norm2, gpu.conv2.shape.inputs, &block.norm2);
        }
        for (gpu, stage) in self.plan.stages.iter().zip(&core.stages) {
            for (gpu, block) in gpu.blocks().zip(blocks(stage)) {
                for ((gpu, _), (layer, _)) in gpu.layers.iter().zip(layers(block)) {
                    write(gpu.params, gpu.shape.outputs, &layer.norm);
                }
            }
        }
    }

    /// Bytes of the largest buffer that these inputs need.
    fn largest(&self, inputs: &CoreInputs) -> usize {
        Sizes::new(&self.plan, inputs).largest()
    }
}

impl Backend for MetalBackend {
    fn fits(&self, inputs: &CoreInputs) -> bool {
        self.gpu.fits(self.largest(inputs))
    }

    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()> {
        self.started = None;
        check!(inputs.decoder.front.len() > 0, "nothing to compute");
        // The GPU does one thing at a time, and whoever wants the text later should not have to wait for this.
        if let Some(text) = &mut self.text {
            text.collect(rt);
        }
        self.gpu.wait()?;
        self.set_style(core, style);
        let steps = inputs.excitation.len();
        let mut work = match self.work.take().filter(|work| work.steps >= steps) {
            Some(work) => work,
            None => Work::new(&self.gpu, &Sizes::new(&self.plan, inputs), steps)?,
        };
        write(rt, &inputs.decoder.front, &mut work.front);
        let first = &self.plan.decoder.blocks[0];
        for buffer in &mut work.relay {
            write_behind(rt, first.conv2.shape.outputs, &inputs.decoder.skip, buffer);
        }
        write(rt, &inputs.coarse, &mut work.coarse);
        write(rt, &inputs.excitation, &mut work.excitation);

        self.gpu.submit(&Recorder::record(self, &work, inputs), patience(steps))?;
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

    fn text(&mut self) -> Option<&mut dyn TextBackend> {
        Some(self)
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

impl TextBackend for MetalBackend {
    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        self.text = None;
        self.gpu.wait()?;
        self.text = bert.map(|bert| TextModel::new(&self.gpu, bert)).transpose()?;
        Ok(())
    }

    fn takes_text(&self, _tokens: usize) -> bool {
        self.text.is_some()
    }

    fn start_text(&mut self, rt: &mut Runtime, _bert: &Bert, x: &Tensor) -> Result<()> {
        self.text.as_mut().ok_or_else(|| Error::new("the GPU has no text model"))?.start(rt, x)
    }

    fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.text.as_mut().ok_or_else(|| Error::new("the GPU has no text model"))?.finish(rt)
    }
}

/// Lists the steps of one run. The dispatches of a step run at the same time.
struct Recorder<'a> {
    core: &'a MetalBackend,
    work: &'a Work,
    steps: Vec<Vec<Dispatch<'a>>>,
}

impl<'a> Recorder<'a> {
    fn record(core: &'a MetalBackend, work: &'a Work, inputs: &CoreInputs) -> Vec<Vec<Dispatch<'a>>> {
        let mut recorder = Self { core, work, steps: Vec::new() };
        let [first, second] = &core.plan.stages;
        let (frames, steps) = (inputs.decoder.front.len(), inputs.excitation.len());
        recorder.decoder(frames);
        let input_len = 2 * frames;
        let len = input_len * first.upsample.len();
        let features = vec![&work.features; work.lanes.len()];
        recorder.stage(first, &features, input_len, (&work.coarse, inputs.coarse.len()), len, false);
        let streams: Vec<_> = work.lanes.iter().map(|lane| &lane.stream).collect();
        recorder.stage(second, &streams, len, (&work.excitation, steps), steps, true);
        recorder.output(steps);
        recorder.steps
    }

    /// See [`crate::model::VocoderCore::decoder`]. From [`Work::front`] and [`Work::relay`] to [`Work::features`].
    fn decoder(&mut self, frames: usize) {
        let (work, blocks) = (self.work, &self.core.plan.decoder.blocks);
        let mut from = &work.front;
        for (i, block) in blocks.iter().enumerate() {
            let (to, width) = match blocks.get(i + 1) {
                Some(next) => (&work.relay[i % 2], next.conv1.shape.inputs),
                None => (&work.features, block.conv2.shape.outputs),
            };
            self.residual_block(block, from, (to, width), frames);
            from = to;
        }
    }

    /// See [`ResidualBlock`]. `len` is that of the input, and `to` comes with its channels.
    fn residual_block(
        &mut self,
        block: &'a GpuResidualBlock,
        from: &'a Buffer,
        (to, width): (&'a Buffer, usize),
        len: usize,
    ) {
        let core = self.core;
        let (own, other) = (Resources::of(&self.work.lanes[0]), &self.work.lanes[1]);
        let GpuDecoder { identity, repeat, .. } = core.plan.decoder;
        let (inputs, outputs) = (block.conv1.shape.inputs, block.conv1.shape.outputs);
        let output_len = if block.upsample.is_some() { 2 * len } else { len };
        let same = |conv: &GpuConv| Push { pad: (conv.shape.taps / 2) as i32, ..push(output_len) };
        let into_result = |conv| Push { width: width as i32, ..same(conv) };

        self.steps.push(vec![self.moments(from, own, inputs, len)]);
        self.steps.push(vec![self.affine(block.norm1, own, inputs, len)]);
        // The shortcut takes the other lane, so that both branches can run at the same time.
        let doubled = block.upsample.map(|_| repeat);
        self.steps.push(vec![
            self.leaky(from, (own.affine, 0), block.upsample, own.activated, inputs, output_len, ResidualBlock::SLOPE),
            self.leaky(from, (&core.params, identity), doubled, &other.activated, inputs, output_len, 1.0),
        ]);
        self.steps.push(vec![
            self.conv(&block.conv1, own.activated, own.middle, same(&block.conv1)),
            self.conv(&block.shortcut, &other.activated, to, into_result(&block.shortcut)),
        ]);
        self.steps.push(vec![self.moments(own.middle, own, outputs, output_len)]);
        self.steps.push(vec![self.affine(block.norm2, own, outputs, output_len)]);
        let affine = (own.affine, 0);
        let slope = ResidualBlock::SLOPE;
        self.steps.push(vec![self.leaky(own.middle, affine, None, own.activated, outputs, output_len, slope)]);
        let push = Push { flag: 1, ..into_result(&block.conv2) };
        self.steps.push(vec![self.conv(&block.conv2, own.activated, to, push)]);
    }

    /// `double` is where the weights for doubling the time axis are, if that is to happen. `len` is that of the output.
    #[expect(clippy::too_many_arguments, reason = "all of them differ between the calls")]
    fn leaky(
        &self,
        from: &'a Buffer,
        affine: (&'a Buffer, usize),
        double: Option<usize>,
        to: &'a Buffer,
        channels: usize,
        len: usize,
        slope: f32,
    ) -> Dispatch<'a> {
        let kernels = &self.core.kernels;
        let mut bindings = vec![(from, 0), affine];
        bindings.extend(double.map(|weights| (&self.core.params, weights)));
        bindings.push((to, 0));
        Dispatch {
            kernel: if double.is_some() { &kernels.leaky_double } else { &kernels.leaky },
            bindings,
            push: Push { scale: slope, ..push(len) },
            grid: Grid::Invocations([channels / 4, rows(len)]),
        }
    }

    /// Of a signal, into the lane's own buffer for them.
    fn moments(&self, from: &'a Buffer, own: Resources<'a>, channels: usize, len: usize) -> Dispatch<'a> {
        let groups = len.div_ceil(ROWS);
        Dispatch {
            kernel: &self.core.kernels.moments,
            bindings: vec![(from, 0), (own.moments, 0)],
            push: Push { groups: groups as i32, ..push(len) },
            grid: Grid::Invocations([channels / 4, groups]),
        }
    }

    /// Folds the lane's moments, of a signal of this length, with the parameters at this offset.
    fn affine(&self, params: usize, own: Resources<'a>, channels: usize, len: usize) -> Dispatch<'a> {
        Dispatch {
            kernel: &self.core.kernels.affine,
            bindings: vec![(&self.core.params, params), (own.moments, 0), (own.affine, 0)],
            push: Push { groups: len.div_ceil(ROWS) as i32, ..push(len) },
            grid: Grid::Invocations([channels / 4, 1]),
        }
    }

    /// See [`Stage`]. `from` has as many buffers as there are streams, and the input is their average.
    fn stage(
        &mut self,
        stage: &'a GpuStage,
        from: &[&'a Buffer],
        input_len: usize,
        (excitation, excitation_len): (&'a Buffer, usize),
        len: usize,
        mirror: bool,
    ) {
        let lanes = &self.work.lanes;
        let (lane, other) = (&lanes[0], &lanes[1]);
        let channels = stage.channels;
        // Into half precision. The excitation is the average of itself, and a slope of one leaves it alone.
        self.steps.push(vec![
            self.average(from, &lane.activated, stage.upsample[0].shape.inputs, input_len, UPSAMPLE_SLOPE),
            self.average(
                &vec![excitation; lanes.len()],
                &other.activated,
                stage.excitation.shape.inputs,
                excitation_len,
                1.0,
            ),
        ]);

        // Each phase of the upsampling writes every `rate`-th step, for one more step of the input than there is: the
        // second half of its last filter. Padding moves the first few into the halo.
        let rate = stage.upsample.len();
        let phases = stage.upsample.iter().enumerate().map(|(phase, conv)| {
            let shift = phase as i32 - (rate / 2) as i32;
            let push = Push { len: input_len as i32 + 1, pad: 1, dilation: 1, stride: rate as i32, shift, ..push(0) };
            self.conv(conv, &lane.activated, &other.middle, push)
        });
        let excitation = self.conv(&stage.excitation, &other.activated, &lane.stream, push(len));
        let step = phases.chain([excitation]).collect();
        self.steps.push(step);
        // Leaves the upsampled signal alone, which is in the other lane's middle.
        let borrowed = Resources { activated: &other.activated, ..Resources::of(lane) };
        self.blocks(&[(&stage.excitation_block, borrowed)], channels, len);
        self.steps.push(vec![Dispatch {
            kernel: &self.core.kernels.add,
            bindings: vec![(&other.middle, 0), (&lane.stream, 0), (&other.stream, 0)],
            push: Push { flag: mirror.into(), ..push(len) },
            grid: Grid::Invocations([channels / 4, len]),
        }]);
        let copies = lanes[2..].iter().map(|copy| Dispatch {
            kernel: &self.core.kernels.copy,
            bindings: vec![(&lane.stream, 0), (&copy.stream, 0)],
            push: push(len),
            grid: Grid::Invocations([channels / 4, len]),
        });
        let copies: Vec<_> = copies.collect();
        if !copies.is_empty() {
            self.steps.push(copies);
        }
        let all: Vec<_> = stage.blocks.iter().zip(lanes.iter().map(Resources::of)).collect();
        self.blocks(&all, channels, len);
    }

    /// The last convolution, from the streams to the spectrum.
    fn output(&mut self, len: usize) {
        let (work, conv) = (self.work, &self.core.plan.spectrum);
        let activated = &work.lanes[0].activated;
        let streams: Vec<_> = work.lanes.iter().map(|lane| &lane.stream).collect();
        self.steps.push(vec![self.average(&streams, activated, conv.shape.inputs, len, OUTPUT_SLOPE)]);
        let push = Push { pad: (conv.shape.taps / 2) as i32, ..push(len) };
        self.steps.push(vec![self.conv(conv, activated, &work.spectrum, push)]);
    }

    /// See [`SnakeBlock`]. Works in place, on all the given blocks at the same time.
    fn blocks(&mut self, blocks: &[(&'a GpuBlock, Resources<'a>)], channels: usize, len: usize) {
        let kernels = &self.core.kernels;
        let push = push(len);
        let layers = blocks.iter().map(|(block, _)| block.layers.len()).max().unwrap_or(0);
        for i in 0..layers {
            let residual = i % 2 == 1;
            let running = || blocks.iter().filter_map(|(block, own)| Some((block.layers.get(i)?, own)));
            let from = |own: &Resources<'a>| if residual { own.middle } else { own.stream };
            let to = |own: &Resources<'a>| if residual { own.stream } else { own.middle };
            let moments = running().map(|(_, own)| self.moments(from(own), *own, channels, len));
            let affine = running().map(|((conv, _), own)| self.affine(conv.params, *own, channels, len));
            let snake = running().map(|((conv, _), own)| Dispatch {
                kernel: &kernels.snake,
                bindings: vec![(from(own), 0), (&self.core.params, conv.params), (own.affine, 0), (own.activated, 0)],
                push,
                grid: Grid::Invocations([channels / 4, rows(len)]),
            });
            let convs = running().map(|((conv, dilation), own)| {
                let reach = (conv.shape.taps - 1) * dilation;
                let push = Push { dilation: *dilation as i32, pad: (reach / 2) as i32, flag: residual.into(), ..push };
                self.conv(conv, own.activated, to(own), push)
            });
            let steps = [moments.collect(), affine.collect(), snake.collect(), convs.collect()];
            self.steps.extend(steps);
        }
    }

    fn average(&self, from: &[&'a Buffer], to: &'a Buffer, channels: usize, len: usize, slope: f32) -> Dispatch<'a> {
        Dispatch {
            kernel: &self.core.kernels.average,
            // The kernel has room for three, and does not look at the last if there are only two.
            bindings: vec![(from[0], 0), (from[1], 0), (from[from.len() - 1], 0), (to, 0)],
            push: Push { scale: slope, ..push(len) },
            grid: Grid::Invocations([channels / 4, rows(len)]),
        }
    }

    /// The output has no channels but the convolution's, unless `push` says so.
    fn conv(&self, conv: &GpuConv, from: &'a Buffer, to: &'a Buffer, push: Push) -> Dispatch<'a> {
        let core = self.core;
        let width = if push.width == 0 { conv.shape.outputs as i32 } else { push.width };
        let push = Push { width, ..push };
        let tiles = (push.len as usize).div_ceil(TILE);
        Dispatch {
            kernel: &core.kernels.convs[conv.kernel].1,
            bindings: vec![(from, 0), (&core.weights, conv.weights), (&core.params, conv.params), (to, 0)],
            push,
            grid: Grid::SimdGroups(tiles * conv.shape.outputs / conv.shape.width()),
        }
    }
}

/// A [`Lane`]'s buffers, or some of another's.
#[derive(Clone, Copy)]
struct Resources<'a> {
    stream: &'a Buffer,
    middle: &'a Buffer,
    activated: &'a Buffer,
    moments: &'a Buffer,
    affine: &'a Buffer,
}

impl<'a> Resources<'a> {
    fn of(lane: &'a Lane) -> Self {
        let Lane { stream, middle, activated, moments, affine } = lane;
        Self { stream, middle, activated, moments, affine }
    }
}

fn push(len: usize) -> Push {
    Push { len: len as i32, dilation: 1, stride: 1, ..Push::default() }
}

/// Of a tensor with its halos.
fn rows(len: usize) -> usize {
    len + 2 * HALO
}

fn padded(channels: usize) -> usize {
    channels.next_multiple_of(CHANNELS)
}

impl Shape {
    fn of(conv: &ConvLayer) -> Self {
        let weights = conv.singles();
        Self { inputs: padded(weights.in_channels), outputs: padded(weights.out_channels), taps: weights.taps }
    }

    /// Output channels that one SIMD group computes. See `conv` in `vocoder.metal`.
    fn width(self) -> usize {
        if self.outputs.is_multiple_of(32) {
            32
        } else {
            self.outputs
        }
    }

    fn name(self) -> String {
        format!("conv_{}_{}_{}", self.inputs, self.outputs, self.taps)
    }
}

/// Gathers the weights and parameters of a model for its two buffers.
#[derive(Default)]
struct Packer {
    weights: Vec<u16>,
    params: Vec<f32>,
    /// Of all convolutions, without duplicates.
    shapes: Vec<Shape>,
}

impl Packer {
    /// Without contents, but with room for these weights. A copy that grows leaves its old buffers with the system's
    /// allocator, see `tests/memory.rs`.
    fn with_room_for<'a>(convs: impl Iterator<Item = &'a ConvLayer>) -> Self {
        let room = |conv| {
            let Shape { inputs, outputs, taps } = Shape::of(conv);
            inputs * outputs * taps + ALIGNMENT / size_of::<u16>()
        };
        Self { weights: Vec::with_capacity(convs.map(room).sum()), ..Self::default() }
    }

    /// Makes room at the next offset that a buffer can be bound at, and returns that in bytes.
    fn align<T: Copy + Default>(values: &mut Vec<T>) -> usize {
        values.resize(values.len().next_multiple_of(ALIGNMENT / size_of::<T>()), T::default());
        size_of_val(&**values)
    }

    fn conv(&mut self, conv: &ConvLayer, bias: Option<&[f32]>) -> GpuConv {
        self.scaled_conv(conv, bias, 1.0)
    }

    /// A convolution whose result is multiplied by `scale`.
    fn scaled_conv(&mut self, conv: &ConvLayer, bias: Option<&[f32]>, scale: f32) -> GpuConv {
        let shape = Shape::of(conv);
        let kernel = self.shapes.iter().position(|known| *known == shape).unwrap_or_else(|| {
            self.shapes.push(shape);
            self.shapes.len() - 1
        });
        let params = Self::align(&mut self.params);
        self.params.extend(bias.unwrap_or_default().iter().map(|b| scale * b));
        self.params.resize(params / 4 + shape.outputs, 0.0);

        let weights = Self::align(&mut self.weights);
        let from = conv.singles();
        self.weights.resize(weights / 2 + shape.taps * shape.inputs * shape.outputs, 0);
        // Mini and Kokoro have 48 million of them in the decoder, so this converts four at a time.
        for (k, tap) in self.weights[weights / 2..].chunks_exact_mut(shape.inputs * shape.outputs).enumerate() {
            for (i, row) in tap.chunks_exact_mut(shape.outputs).take(from.in_channels).enumerate() {
                for (group, halves) in row.as_chunks_mut().0.iter_mut().take(from.out_channels.div_ceil(4)).enumerate()
                {
                    *halves = (F32x4::load(from.four(group, i, k)) * F32x4::splat(scale)).to_half();
                }
            }
        }
        GpuConv { kernel, shape, weights, params }
    }

    /// The weights, in half precision, and the parameters.
    fn upload(&self, gpu: &Arc<Gpu>) -> Result<(Buffer, Buffer)> {
        let mut weights = gpu.buffer(size_of_val(&*self.weights))?;
        weights.halves_mut()[..self.weights.len()].copy_from_slice(&self.weights);
        let mut params = gpu.buffer(size_of_val(&*self.params))?;
        params.singles_mut()[..self.params.len()].copy_from_slice(&self.params);
        Ok((weights, params))
    }

    fn block(&mut self, block: &SnakeBlock) -> Result<GpuBlock> {
        let layers = layers(block).map(|(layer, dilation)| {
            let bias = layer.conv.singles().bias;
            let conv = self.conv(&layer.conv, bias);
            let channels = conv.shape.outputs;
            check!(
                layer.alpha.len() == channels && conv.shape.inputs == channels,
                "channels that the GPU cannot group"
            );
            check!((conv.shape.taps - 1) * dilation / 2 + TILE <= HALO, "a convolution reaches too far for the GPU");
            self.params.extend(&*layer.alpha);
            // The gain and offset come later, with the style.
            self.params.resize(conv.params / 4 + 4 * channels, 0.0);
            Ok((conv, dilation))
        });
        Ok(GpuBlock { layers: layers.collect::<Result<_>>()? })
    }
}

impl GpuDecoder {
    fn new(core: &VocoderCore, packer: &mut Packer) -> Result<Self> {
        let blocks = residual_blocks(core).map(|block| GpuResidualBlock::new(block, packer));
        let blocks = blocks.collect::<Result<Vec<_>>>()?;
        // The channels that join each block are put behind the outputs of the one before.
        let fills_groups = core.decoder.encode.conv2.singles().out_channels.is_multiple_of(CHANNELS);
        check!(fills_groups && is_chain(&blocks), "no kernels for this decoder");
        let channels = most_channels(&blocks);
        let mut per_channel = |values: &[f32]| {
            let at = Packer::align(&mut packer.params);
            packer.params.extend((0..channels / 4).flat_map(|_| values.iter().flat_map(|&value| [value; 4])));
            at
        };
        Ok(Self { identity: per_channel(&[1.0, 0.0]), repeat: per_channel(&[0.0, 1.0, 1.0, 0.0]), blocks })
    }
}

/// Whether these blocks can be run as [`Recorder::decoder`] does it.
fn is_chain(blocks: &[GpuResidualBlock]) -> bool {
    let leaves_room = |pair: &[GpuResidualBlock]| {
        let [own, next] = [&pair[0].conv2.shape, &pair[1].conv1.shape];
        own.outputs == blocks[0].conv2.shape.outputs && own.outputs < next.inputs
    };
    let doubles = |block: &GpuResidualBlock| block.upsample.is_some();
    let doubles_last = blocks.split_last().is_some_and(|(last, rest)| doubles(last) && !rest.iter().any(doubles));
    doubles_last && blocks.windows(2).all(leaves_room)
}

/// The most that any signal in these blocks has.
fn most_channels(blocks: &[GpuResidualBlock]) -> usize {
    blocks.iter().map(|block| block.conv1.shape.inputs.max(block.conv2.shape.outputs)).max().unwrap_or(0)
}

impl GpuResidualBlock {
    fn new(block: &ResidualBlock, packer: &mut Packer) -> Result<Self> {
        let Some(shortcut) = &block.shortcut else {
            return Err(Error::new("no kernels for a residual block without a shortcut"));
        };
        let mut conv = |conv: &ConvLayer, scale| packer.scaled_conv(conv, conv.singles().bias, scale);
        let conv1 = conv(&block.conv1, 1.0);
        let conv2 = conv(&block.conv2, RESIDUAL_SCALE);
        let shortcut = conv(shortcut, RESIDUAL_SCALE);
        // The style fills these in.
        let mut norm = |channels: usize| {
            let at = Packer::align(&mut packer.params);
            packer.params.resize(at / 4 + 4 * channels, 0.0);
            at
        };
        let (norm1, norm2) = (norm(conv1.shape.inputs), norm(conv2.shape.inputs));
        let upsample = block.upsample.as_ref().map(|(weights, bias)| {
            let value = |c: usize, k: usize| if k < 3 { weights.get(3 * c + k) } else { bias.get(c) };
            let at = Packer::align(&mut packer.params);
            let order = (0..conv1.shape.inputs / 4).flat_map(|c| (0..16).map(move |i| (4 * c + i % 4, i / 4)));
            packer.params.extend(order.map(|(c, k)| value(c, k).copied().unwrap_or(0.0)));
            at
        });
        Ok(Self { norm1, upsample, conv1, norm2, conv2, shortcut })
    }
}

impl GpuStage {
    fn new(stage: &Stage, packer: &mut Packer) -> Result<Self> {
        let excitation = packer.conv(&stage.excitation, stage.excitation.singles().bias);
        let phases = stage.upsample.phases.iter();
        Ok(Self {
            channels: excitation.shape.outputs,
            excitation,
            excitation_block: packer.block(&stage.excitation_block)?,
            upsample: phases.map(|phase| packer.conv(phase, Some(&stage.upsample.bias))).collect(),
            blocks: stage.blocks.iter().map(|block| packer.block(block)).collect::<Result<_>>()?,
        })
    }

    /// In the same order as [`blocks`].
    fn blocks(&self) -> impl Iterator<Item = &GpuBlock> {
        [&self.excitation_block].into_iter().chain(&self.blocks)
    }
}

impl Kernels {
    fn new(gpu: &Gpu, shapes: &[Shape], streams: usize) -> Result<Self> {
        let library = gpu.library(&source(shapes, streams))?;
        let names: Vec<_> = shapes.iter().map(|shape| shape.name()).collect();
        let convs = compile_all(&library, &names)?;
        let [moments, affine, snake, leaky, leaky_double, add, copy, average] =
            compile(&library, ["moments", "affine", "snake", "leaky", "leaky_double", "add", "copy", "average"])?;
        let convs = shapes.iter().copied().zip(convs).collect();
        Ok(Self { convs, moments, affine, snake, leaky, leaky_double, add, copy, average })
    }
}

/// Makes these kernels in one thread each. It takes a while the first time, and Metal does it on the calling thread.
fn compile_all<T: AsRef<str> + Sync>(library: &Library, names: &[T]) -> Result<Vec<Kernel>> {
    std::thread::scope(|scope| {
        let spawn = |name: &'_ T| {
            let name = name.as_ref().to_owned();
            std::thread::Builder::new().spawn_scoped(scope, move || library.kernel(&name))
        };
        let compiling: std::io::Result<Vec<_>> = names.iter().map(spawn).collect();
        let compiling = compiling.map_err(|e| Error::new(format!("cannot start a thread: {e}")))?;
        compiling.into_iter().map(|thread| thread.join().unwrap_or_else(|p| resume_unwind(p))).collect()
    })
}

fn compile<const N: usize>(library: &Library, names: [&str; N]) -> Result<[Kernel; N]> {
    compile_all(library, &names)?.try_into().map_err(|_| Error::new("a kernel is missing"))
}

/// The source code of all kernels, with convolutions of these shapes and an average of this many streams.
fn source(shapes: &[Shape], streams: usize) -> String {
    let mut source = format!("constant int HALO = {HALO}, TILE = {TILE}, ROWS = {ROWS}, STREAMS = {streams};\n");
    source += include_str!("common.metal");
    source += include_str!("vocoder.metal");
    for shape in shapes {
        let Shape { inputs, outputs, taps } = shape;
        instantiate(&mut source, &shape.name(), &format!("conv<{inputs}, {outputs}, {taps}, {}>", shape.width()));
    }
    source
}

/// Adds a kernel to the source: an instance of a template, under a name of its own.
fn instantiate(source: &mut String, name: &str, instance: &str) {
    // Writing to a string cannot fail.
    let _ = writeln!(source, "template [[host_name(\"{name}\")]] [[kernel]] decltype({instance}) {instance};");
}

/// Bytes of the buffers in [`Work`].
struct Sizes {
    front: usize,
    relay: usize,
    features: usize,
    coarse: usize,
    excitation: usize,
    /// One for each of a stage's blocks.
    lanes: usize,
    /// A lane's signals in single precision; half of that in half precision.
    signal: usize,
    activated: usize,
    moments: usize,
    affine: usize,
    spectrum: usize,
}

impl Sizes {
    fn new(plan: &Plan, inputs: &CoreInputs) -> Self {
        let Plan { decoder, stages, spectrum } = plan;
        let (coarse, steps) = (inputs.coarse.len(), inputs.excitation.len());
        let frames = inputs.decoder.front.len();
        let input_len = 2 * frames;
        let lens = [input_len * stages[0].upsample.len(), steps];
        // The most of the two stages, which use the same buffers.
        let either =
            |size: &dyn Fn(&GpuStage, usize) -> usize| size(&stages[0], lens[0]).max(size(&stages[1], lens[1]));
        // The last tile of each phase of the upsampling reaches this far past the end.
        let signal = either(&|stage, len| stage.channels * (rows(len) + TILE * stage.upsample.len()));
        // The decoder borrows the lanes' buffers.
        let width = most_channels(&decoder.blocks);
        let signal = signal.max(width * rows(input_len));
        let features = stages[0].upsample[0].shape.inputs * rows(input_len);
        let coarse = stages[0].excitation.shape.inputs * rows(coarse);
        let excitation = stages[1].excitation.shape.inputs * rows(steps);
        let second_input = stages[1].upsample[0].shape.inputs * rows(lens[0]);
        Self {
            front: 4 * decoder.blocks[0].conv1.shape.inputs * rows(frames),
            relay: 4 * width * rows(frames),
            features: 4 * features,
            coarse: 4 * coarse,
            excitation: 4 * excitation,
            lanes: stages[0].blocks.len(),
            signal: 4 * signal,
            activated: 2 * signal.max(features).max(coarse).max(excitation).max(second_input),
            moments: 4
                * 2
                * either(&|stage, len| stage.channels * len.div_ceil(ROWS)).max(width * input_len.div_ceil(ROWS)),
            affine: 4 * 2 * stages[0].channels.max(stages[1].channels).max(width),
            spectrum: 4 * spectrum.shape.outputs * rows(steps),
        }
    }

    fn largest(&self) -> usize {
        let inputs = self.front.max(self.relay).max(self.features).max(self.coarse).max(self.excitation);
        inputs.max(self.signal).max(self.activated).max(self.moments).max(self.spectrum)
    }
}

impl Work {
    fn new(gpu: &Arc<Gpu>, sizes: &Sizes, steps: usize) -> Result<Self> {
        let lane = || -> Result<Lane> {
            Ok(Lane {
                stream: gpu.buffer(sizes.signal)?,
                middle: gpu.buffer(sizes.signal)?,
                activated: gpu.buffer(sizes.activated)?,
                moments: gpu.buffer(sizes.moments)?,
                affine: gpu.buffer(sizes.affine)?,
            })
        };
        Ok(Self {
            steps,
            front: gpu.buffer(sizes.front)?,
            relay: [gpu.buffer(sizes.relay)?, gpu.buffer(sizes.relay)?],
            features: gpu.buffer(sizes.features)?,
            coarse: gpu.buffer(sizes.coarse)?,
            excitation: gpu.buffer(sizes.excitation)?,
            lanes: (0..sizes.lanes).map(|_| lane()).collect::<Result<_>>()?,
            spectrum: gpu.buffer(sizes.spectrum)?,
        })
    }

    fn bytes(&self) -> usize {
        let lanes = self.lanes.iter().flat_map(|Lane { stream, middle, activated, moments, affine }| {
            [stream, middle, activated, moments, affine]
        });
        let rest = [&self.front, &self.features, &self.coarse, &self.excitation, &self.spectrum];
        lanes.chain(rest).chain(&self.relay).map(Buffer::size).sum()
    }
}

/// Time steps that a thread copies at a time.
const COPIED: usize = 1024;

/// Copies a tensor into the kernels' layout, halos included.
fn write(rt: &mut Runtime, x: &Tensor, buffer: &mut Buffer) {
    write_behind(rt, 0, x, buffer);
}

/// Like [`write()`], with so many other channels in front, which become zero.
fn write_behind(rt: &mut Runtime, first: usize, x: &Tensor, buffer: &mut Buffer) {
    let (channels, len) = (padded(first + x.channels()), x.len());
    let (before, rest) = buffer.singles_mut().split_at_mut(HALO * channels);
    let (inside, after) = rest.split_at_mut(len * channels);
    before.fill(0.0);
    after[..HALO * channels].fill(0.0);
    let mut parts: Vec<_> = inside.chunks_mut(COPIED * channels).collect();
    rt.pool.for_each_mut(&mut parts, |i, out| {
        for c in 0..channels {
            let to = out[c..].iter_mut().step_by(channels);
            if (first..first + x.channels()).contains(&c) {
                to.zip(&x.row(c - first)[i * COPIED..]).for_each(|(to, from)| *to = *from);
            } else {
                to.for_each(|to| *to = 0.0);
            }
        }
    });
}

/// The reverse of [`write()`].
fn read(rt: &mut Runtime, buffer: &mut Buffer, x: &mut Tensor) {
    let channels = padded(x.channels());
    let from = &buffer.singles()[HALO * channels..];
    rt.pool.for_each_row(x, |c, row| {
        row.iter_mut().zip(from[c..].iter().step_by(channels)).for_each(|(to, from)| *to = *from);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::self_test::made_up_inputs;
    use crate::accel::tests::model;
    use std::collections::HashSet;
    use std::ptr::from_ref;

    #[test]
    fn the_source_has_one_convolution_per_shape() {
        let shapes = [Shape { inputs: 144, outputs: 96, taps: 2 }, Shape { inputs: 48, outputs: 48, taps: 11 }];
        let source = source(&shapes, 3);
        assert!(source.starts_with("constant int HALO = 64, TILE = 16, ROWS = 256, STREAMS = 3;"));
        for instance in ["conv<144, 96, 2, 32> conv", "conv<48, 48, 11, 48> conv"] {
            let instance = instance.strip_suffix(" conv").unwrap();
            assert_eq!(source.matches(&format!("{instance};")).count(), 1, "{instance}");
        }
    }

    #[test]
    fn tensors_survive_the_way_to_the_gpu_and_back() {
        let Ok(gpu) = Gpu::open() else { return };
        let rt = &mut Runtime::new(3).unwrap();
        for (channels, len) in [(1, 1), (22, 5), (16, 1023), (22, 1024), (33, 1025), (48, 5000)] {
            let value = |c: usize, t: usize| (c * 10_000 + t + 1) as f32;
            let mut x = Tensor::from_rows(&rt.scratch, channels, len, |c, row| {
                row.iter_mut().enumerate().for_each(|(t, x)| *x = value(c, t));
            });
            let mut buffer = gpu.buffer(4 * padded(channels) * rows(len)).unwrap();
            buffer.singles_mut().fill(f32::NAN);
            write(rt, &x, &mut buffer);
            let zeros = buffer.singles().iter().filter(|x| **x == 0.0).count();
            assert_eq!(zeros, padded(channels) * rows(len) - channels * len, "{channels} x {len}: all else is zero");
            x.rows_mut().flatten().for_each(|x| *x = 0.0);
            read(rt, &mut buffer, &mut x);
            let mut rows = x.rows().enumerate();
            assert!(rows.all(|(c, row)| row.iter().enumerate().all(|(t, x)| *x == value(c, t))), "{channels} x {len}");
        }
    }

    /// The bytes of its first buffers that a dispatch reads, and those of the next ones that it writes, both from the
    /// offset it binds them at. Says the same as the kernels, because Metal's own checks miss the matrix products.
    fn extents(backend: &MetalBackend, dispatch: &Dispatch) -> (Vec<usize>, Vec<usize>) {
        let kernels = &backend.kernels;
        let push = dispatch.push;
        let row = |t: i32| usize::try_from(HALO as i32 + t).expect("a step before the halo");
        match dispatch.grid {
            Grid::SimdGroups(groups) => {
                let (shape, _) = kernels.convs.iter().find(|(_, k)| std::ptr::eq(k, dispatch.kernel)).unwrap();
                let Shape { inputs, outputs, taps } = *shape;
                let parts = outputs / shape.width();
                let steps = (groups / parts * TILE) as i32;
                assert!(groups % parts == 0 && steps >= push.len, "{shape:?}: {push:?}");
                let _ = (row(-push.pad), row(push.shift));
                let read = row(steps - 1 - push.pad + (taps as i32 - 1) * push.dilation) + 1;
                let width = push.width as usize;
                assert!(width >= outputs);
                let written = width * row(push.shift + (steps - 1) * push.stride) + outputs;
                (vec![2 * inputs * read, 2 * taps * inputs * outputs, 4 * outputs], vec![4 * written])
            }
            Grid::Invocations([fours, count]) => {
                // Those that make the input of a convolution write its halos too.
                let makes_halos = [&kernels.snake, &kernels.leaky, &kernels.leaky_double, &kernels.average];
                let makes_halos = makes_halos.into_iter().any(|kernel| std::ptr::eq(dispatch.kernel, kernel));
                assert!(!makes_halos || count == rows(push.len as usize), "{push:?}");
                let signal = 16 * fours * row(push.len);
                let is = |kernel| std::ptr::eq(dispatch.kernel, kernel);
                if is(&kernels.moments) {
                    assert_eq!(count, push.groups as usize);
                    (vec![signal], vec![32 * fours * count])
                } else if is(&kernels.affine) {
                    (vec![64 * fours, 32 * fours * push.groups as usize], vec![32 * fours])
                } else if is(&kernels.snake) {
                    (vec![signal, 64 * fours, 32 * fours], vec![8 * fours * count])
                } else if is(&kernels.leaky) {
                    (vec![signal, 32 * fours], vec![8 * fours * count])
                } else if is(&kernels.leaky_double) {
                    let half = 16 * fours * row(push.len / 2);
                    (vec![half, 32 * fours, 64 * fours], vec![8 * fours * count])
                } else if is(&kernels.add) {
                    assert_eq!(count, push.len as usize);
                    (vec![signal], vec![signal; 2])
                } else if is(&kernels.copy) {
                    assert_eq!(count, push.len as usize);
                    (vec![signal], vec![signal])
                } else {
                    assert!(is(&kernels.average));
                    (vec![signal; 3], vec![8 * fours * count])
                }
            }
        }
    }

    /// Checks that every dispatch stays inside its buffers, and that none writes what another of its step uses.
    pub(super) fn assert_steps_are_sound(
        steps: &[Vec<Dispatch>],
        extents: impl Fn(&Dispatch) -> (Vec<usize>, Vec<usize>),
        label: &str,
    ) {
        for step in steps {
            let (mut read, mut written, mut rows) = (HashSet::new(), HashSet::new(), HashSet::new());
            for dispatch in step {
                let (reads, writes) = extents(dispatch);
                assert_eq!(reads.len() + writes.len(), dispatch.bindings.len());
                let sizes = reads.iter().chain(&writes);
                for (i, ((buffer, offset), bytes)) in dispatch.bindings.iter().zip(sizes).enumerate() {
                    let over = (offset + bytes).saturating_sub(buffer.size());
                    assert_eq!(over, 0, "{label}, buffer {i}: {:?}", dispatch.push);
                    let buffer = from_ref::<Buffer>(buffer);
                    if i < reads.len() {
                        read.insert(buffer);
                        continue;
                    }
                    // Only the phases of an upsampling share an output, and take turns there.
                    let Push { shift, stride, .. } = dispatch.push;
                    assert!(rows.insert((buffer, shift.rem_euclid(stride))), "{label}: two write the same rows");
                    assert!(written.insert(buffer) || stride > 1, "{label}: two write the same buffer");
                }
            }
            assert!(read.is_disjoint(&written), "{label}: read and written in one step");
        }
    }

    #[test]
    fn nothing_reaches_past_a_buffer_or_races() {
        for name in ["nano.ktw", "pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let core = model.vocoder_core();
            let Ok(backend) = MetalBackend::new(core) else {
                assert!(std::env::var_os("BB_REQUIRE_GPU").is_none());
                return;
            };
            let rt = &mut Runtime::new(1).unwrap();
            for frames in (1..=70).chain([127, 128, 129, 700]) {
                let inputs = made_up_inputs(rt, core, frames, 3);
                let sizes = Sizes::new(&backend.plan, &inputs);
                let work = Work::new(&backend.gpu, &sizes, inputs.excitation.len()).unwrap();
                let steps = Recorder::record(&backend, &work, &inputs);
                assert_steps_are_sound(&steps, |d| extents(&backend, d), &format!("{name}, {frames} frames"));
            }
        }
    }

    /// Residual blocks with these channels: the first one's inputs, and what each puts out.
    fn chain(inputs: usize, outputs: &[usize]) -> Vec<GpuResidualBlock> {
        let conv = |inputs, outputs, taps| GpuConv {
            kernel: 0,
            shape: Shape { inputs: padded(inputs), outputs: padded(outputs), taps },
            weights: 0,
            params: 0,
        };
        let block = |(i, &out): (usize, &usize)| {
            let inputs = if i == 0 { inputs } else { outputs[i - 1] + 66 };
            GpuResidualBlock {
                norm1: 0,
                upsample: (i + 1 == outputs.len()).then_some(0),
                conv1: conv(inputs, out, 3),
                norm2: 0,
                conv2: conv(out, out, 3),
                shortcut: conv(inputs, out, 1),
            }
        };
        outputs.iter().enumerate().map(block).collect()
    }

    #[test]
    fn only_a_decoder_that_the_recorder_can_run_is_accepted() {
        assert!(is_chain(&chain(258, &[64, 64, 64, 64, 1024])), "the last may put out anything");
        assert!(!is_chain(&chain(258, &[64, 80, 64, 64, 64])), "the relay has one place for what joins");
        let mut blocks = chain(258, &[64, 64, 64]);
        blocks[1].conv1.shape.inputs = 64;
        assert!(!is_chain(&blocks), "no room for what joins");
        blocks = chain(258, &[64, 64, 64]);
        blocks[1].upsample = Some(0);
        assert!(!is_chain(&blocks), "doubles twice");
        assert!(!is_chain(&[]));
    }

    /// No such model exists, but a file may ask for it.
    #[test]
    fn a_decoder_that_widens_at_the_end_gets_large_enough_buffers() {
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        let Ok(mut backend) = MetalBackend::new(core) else { return };
        let rt = &mut Runtime::new(1).unwrap();
        backend.plan.decoder.blocks = chain(258, &[64, 64, 64, 64, 1024]);
        for frames in [1, 4, 129] {
            let inputs = made_up_inputs(rt, core, frames, 3);
            let sizes = Sizes::new(&backend.plan, &inputs);
            assert!(sizes.affine >= 8 * 1024 && sizes.moments >= 8 * 1024 * (2 * frames).div_ceil(ROWS));
            assert!(sizes.signal >= 4 * 1024 * rows(2 * frames) && sizes.activated >= 2 * 1024 * rows(2 * frames));
        }
    }

    #[test]
    fn no_input_is_an_error() {
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        let Ok(mut backend) = MetalBackend::new(core) else { return };
        let rt = &mut Runtime::new(1).unwrap();
        let mut inputs = made_up_inputs(rt, core, 1, 3);
        inputs.decoder.front = Tensor::new(&rt.scratch, inputs.decoder.front.channels(), 0);
        assert!(backend.start(rt, core, &inputs, &[]).is_err() && backend.finish(rt).is_err());
    }
}
