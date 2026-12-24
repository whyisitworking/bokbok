//! The vocoder core on a GPU, through Vulkan 1.1 with half-precision arithmetic.
//!
//! The big convolutions take their inputs and weights in half precision, sum over the taps in half precision, and
//! over the channels in single precision, as does everything between them. The shaders are in `shaders`, with their memory layout in
//! `common.glsl`; `shaders/build.sh` compiles them.
//!
//! The text model has its own shaders, in the same folder, and its own file: [`text`].
//!
//! An utterance is one list of about 170 steps, or 210 for the big models, which goes to the GPU in one or more parts. It
//! cannot be cut up along time, because the normalisations look at all of it.
mod device;
#[cfg(test)]
mod lost_work;
mod text;

use super::common::{
    big_convs, blocks, layers, patience, residual_blocks, residual_convs, KEEP_STEPS, RESIDUAL_SCALE, STEPS_PER_SECOND,
};
use super::Backend;
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::{half, Affine};
use crate::model::{
    AdaIn, Bert, ConvLayer, CoreInputs, ResidualBlock, Runtime, SnakeBlock, Stage, VocoderCore, BINS, OUTPUT_SLOPE,
    UPSAMPLE_SLOPE,
};
use crate::simd::F32x4;
use crate::tensor::Tensor;
use device::{Binding, Buffer, Dispatch, Gpu, Kernel, Kind, Placement, Push, Texels, ALIGNMENT};
use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::Arc;
use text::TextModel;

/// Zeros on both sides of each row: `HALO` in the shaders. More than the longest reach of a convolution.
const HALO: usize = 32;
/// Invocations per workgroup, `WIDTH` in the shaders, and time steps for those that compute `STEPS` each.
const WORKGROUP: usize = 64;
const GROUP_STEPS: usize = 4 * WORKGROUP;
/// The GPU must be able to take on texts of this many seconds. Pieces are rarely longer.
const MIN_SECONDS: usize = 20;

struct Kernels {
    /// `snake_conv.comp`, which the decoder uses too, specialised for the [`ConvShape`]s in use.
    big_convs: Vec<(ConvShape, Kernel)>,
    moments: Kernel,
    affine: Kernel,
    snake: Kernel,
    leaky: Kernel,
    leaky_double: Kernel,
    /// Of the features and what the residual blocks made, before the upsampling and before the last convolution.
    average: Kernel,
    average_half: Kernel,
    upsample: Kernel,
    conv: Kernel,
}

pub(super) struct VulkanBackend {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    decoder: GpuDecoder,
    stages: [GpuStage; 2],
    spectrum: GpuConv,
    /// The half-precision weights, which the decoder and the stages have views of.
    _halves: Buffer,
    /// Weights in single precision, and biases.
    singles: Buffer,
    /// Bias, alpha, gain and offset of every snake convolution, and of every normalisation in the decoder, which has no
    /// use for the first two. The last two depend on the style.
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

struct GpuDecoder {
    /// Each hands its result to the next. The last doubles the time axis.
    blocks: Vec<GpuResidualBlock>,
    /// Gains of one and offsets of zero, in bytes of [`VulkanBackend::singles`].
    identity: Range<usize>,
    /// Weights with which [`Kernels::leaky_double`] repeats every step.
    repeat: Range<usize>,
}

/// See [`ResidualBlock`]. Ranges are bytes in [`VulkanBackend::singles`], or for the norms in
/// [`VulkanBackend::params`].
struct GpuResidualBlock {
    /// Groups of four channels.
    inputs: usize,
    outputs: usize,
    norm1: Range<usize>,
    upsample: Option<Range<usize>>,
    conv1: GpuBigConv,
    norm2: Range<usize>,
    /// These two include the factor that the block's result is scaled by.
    conv2: GpuBigConv,
    shortcut: GpuBigConv,
}

/// A convolution in half precision outside the snake blocks.
struct GpuBigConv {
    /// Which of [`Kernels::big_convs`].
    conv: usize,
    weights: Texels,
    /// Bytes in [`VulkanBackend::singles`].
    bias: Range<usize>,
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

/// Groups of four input channels, and taps.
type ConvShape = [usize; 2];

struct GpuBlock {
    /// Which of [`Kernels::big_convs`].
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
    /// The input of the decoder's first block.
    front: Buffer,
    /// What the decoder's blocks hand on, in turn, each followed by the channels that join it.
    relay: [Buffer; 2],
    /// The decoder's output.
    features: Buffer,
    coarse: Buffer,
    excitation: Buffer,
    /// The input of the upsampling, activated.
    activated_features: Buffer,
    /// The input of a big convolution, activated.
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
        let decoded = residual_blocks(core).flat_map(residual_convs);
        let mut halves = Packed::with_room_for(decoded.chain(core.stages.iter().flat_map(big_convs)));
        let mut singles = Packed::<f32>::default();
        let decoder_plan: Vec<_> = residual_blocks(core).map(|block| ResidualPlan::new(block, &mut halves)).collect();
        let plans = core.stages.each_ref().map(|stage| StagePlan::new(stage, &mut halves));
        let mut params = Packed::<f32>::default();

        let mut weights = gpu.buffer(2 * halves.data.len(), Placement::Upload, true)?;
        weights.halves_mut()[..halves.data.len()].copy_from_slice(&halves.data);
        let kernels = Kernels::new(&gpu, core)?;
        let decoder = GpuDecoder::new(&gpu, &kernels, core, &decoder_plan, &weights, &mut singles, &mut params)?;
        let mut stage =
            |i: usize| GpuStage::new(&gpu, &kernels, &core.stages[i], &plans[i], &weights, &mut singles, &mut params);
        let stages = [stage(0)?, stage(1)?];
        let steps = MIN_SECONDS * STEPS_PER_SECOND;
        check!(
            can_hold(&gpu, most_elements(&decoder, &stages, steps / 120, steps)),
            "this GPU's buffers are too small"
        );
        let spectrum = GpuConv::new(&core.spectrum, &mut singles);
        Ok(Self {
            kernels,
            decoder,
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
        let mut write = |own: &Range<usize>, norm: &AdaIn| {
            let Affine { gain, offset } = norm.after_normalizing(style);
            let (_, dynamic) = params[own.start / 4..own.end / 4].split_at_mut(own.len() / 8);
            let (gains, offsets) = dynamic.split_at_mut(dynamic.len() / 2);
            gains[..gain.len()].copy_from_slice(&gain);
            offsets[..offset.len()].copy_from_slice(&offset);
        };
        for (gpu, block) in self.decoder.blocks.iter().zip(residual_blocks(core)) {
            write(&gpu.norm1, &block.norm1);
            write(&gpu.norm2, &block.norm2);
        }
        for (gpu, stage) in self.stages.iter().zip(&core.stages) {
            for (gpu, block) in gpu.blocks().zip(blocks(stage)) {
                for (gpu, layer) in gpu.layers.iter().zip(layers(block)) {
                    write(&gpu.params, &layer.0.norm);
                }
            }
        }
    }
}

impl Backend for VulkanBackend {
    fn fits(&self, inputs: &CoreInputs) -> bool {
        let (frames, steps) = (inputs.decoder.front.len(), inputs.excitation.len());
        can_hold(&self.gpu, most_elements(&self.decoder, &self.stages, frames, steps))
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
            None => Work::new(&self.gpu, &self.decoder, &self.stages, &self.spectrum, inputs)?,
        };
        write(rt, &inputs.decoder.front, &mut work.front, 0);
        for buffer in &mut work.relay {
            write(rt, &inputs.decoder.skip, buffer, self.decoder.blocks[0].outputs);
        }
        write(rt, &inputs.coarse, &mut work.coarse, 0);
        write(rt, &inputs.excitation, &mut work.excitation, 0);
        work.spectrum.invalidate(4 * self.spectrum.outputs * stride(steps));

        let mut recorder = Recorder { core: self, work: &work, steps: Vec::new() };
        let frames = inputs.decoder.front.len();
        recorder.decoder(frames);
        let len = 2 * frames * self.stages[0].rate;
        let features = vec![&work.features; work.streams.len()];
        let from = (2 * frames, &features[..]);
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
        // Also if the GPU did not get to the end, see `Buffer::invalidate`.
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
    /// See [`crate::model::VocoderCore::decoder`]. From [`Work::front`] and [`Work::relay`] to [`Work::features`].
    fn decoder(&mut self, frames: usize) {
        let (work, blocks) = (self.work, &self.core.decoder.blocks);
        let mut from = &work.front;
        for (i, block) in blocks.iter().enumerate() {
            let to = if i + 1 < blocks.len() { &work.relay[i % 2] } else { &work.features };
            self.residual_block(block, from, to, frames);
            from = to;
        }
    }

    /// See [`ResidualBlock`]. `len` is that of the input.
    fn residual_block(&mut self, block: &'a GpuResidualBlock, from: &'a Buffer, to: &'a Buffer, len: usize) {
        let (core, work) = (self.core, self.work);
        let decoder = &core.decoder;
        let output_len = if block.upsample.is_some() { 2 * len } else { len };
        self.moments(from, block.inputs, len);
        self.affine(&block.norm1, block.inputs, len);

        let identity = Binding::Storage(&core.singles, decoder.identity.clone());
        let repeat = block.upsample.is_some().then_some(&decoder.repeat);
        self.leaky((from, len), identity, repeat, block.inputs, 1.0);
        self.big_conv(&block.shortcut, to, block.outputs, output_len, false);

        let affine = || Binding::AllStorage(&work.affine);
        self.leaky((from, len), affine(), block.upsample.as_ref(), block.inputs, ResidualBlock::SLOPE);
        self.big_conv(&block.conv1, &work.middle, block.outputs, output_len, false);
        self.affine(&block.norm2, block.outputs, output_len);
        self.leaky((&work.middle, output_len), affine(), None, block.outputs, ResidualBlock::SLOPE);
        self.big_conv(&block.conv2, to, block.outputs, output_len, true);
    }

    /// Activates into [`Work::activated`]. `double` has the weights for doubling the time axis, if that is to happen.
    fn leaky(
        &mut self,
        (from, len): (&'a Buffer, usize),
        affine: Binding<'a>,
        double: Option<&Range<usize>>,
        channels: usize,
        slope: f32,
    ) {
        let kernels = &self.core.kernels;
        let mut bindings = vec![Binding::AllStorage(from), affine, Binding::AllStorage(&self.work.activated)];
        bindings.extend(double.map(|weights| Binding::Storage(&self.core.singles, weights.clone())));
        let output_len = if double.is_some() { 2 * len } else { len };
        self.steps.push(Dispatch {
            kernel: if double.is_some() { &kernels.leaky_double } else { &kernels.leaky },
            bindings,
            push: Push { input_stride: stride(len) as i32, slope, ..shape(output_len, channels) },
            workgroups: workgroups(stride(output_len), channels),
            products: 0,
        });
    }

    /// From [`Work::activated`] to `to`, adding to what is there if `residual`. Leaves the result's moments.
    fn big_conv(&mut self, conv: &'a GpuBigConv, to: &'a Buffer, outputs: usize, len: usize, residual: bool) {
        let work = self.work;
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.big_convs[conv.conv].1,
            bindings: vec![
                Binding::AllTexels(&work.activated),
                Binding::Texels(&conv.weights),
                Binding::AllStorage(to),
                Binding::Storage(&self.core.singles, conv.bias.clone()),
                Binding::AllStorage(&work.moments),
            ],
            push: Push { dilation: 1, pad: (conv.taps / 2) as i32, flag: residual.into(), ..shape(len, outputs) },
            workgroups: [len.div_ceil(GROUP_STEPS) as u32, outputs as u32, 1],
            products: self.core.kernels.products(conv.conv),
        });
    }

    fn moments(&mut self, from: &'a Buffer, channels: usize, len: usize) {
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.moments,
            bindings: vec![Binding::AllStorage(from), Binding::AllStorage(&self.work.moments)],
            push: shape(len, channels),
            workgroups: [len.div_ceil(GROUP_STEPS) as u32, channels as u32, 1],
            products: 0,
        });
    }

    /// Folds [`Work::moments`] into [`Work::affine`]. `params` are bytes in [`VulkanBackend::params`].
    fn affine(&mut self, params: &Range<usize>, channels: usize, len: usize) {
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.affine,
            bindings: vec![
                Binding::Storage(&self.core.params, params.clone()),
                Binding::AllStorage(&self.work.moments),
                Binding::AllStorage(&self.work.affine),
            ],
            push: Push { groups: len.div_ceil(GROUP_STEPS) as i32, ..shape(len, channels) },
            workgroups: [channels.div_ceil(WORKGROUP) as u32, 1, 1],
            products: 0,
        });
    }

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
            products: 2 * stage.inputs,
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
        self.moments(stream, channels, len);
        for (i, layer) in block.layers.iter().enumerate() {
            let residual = i % 2 == 1;
            let (from, to) = if residual { (&work.middle, stream) } else { (stream, &work.middle) };
            let params = || Binding::Storage(&self.core.params, layer.params.clone());
            self.affine(&layer.params, channels, len);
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
                products: 0,
            });
            self.steps.push(Dispatch {
                kernel: &kernels.big_convs[block.conv].1,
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
                products: kernels.products(block.conv),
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
            products: 0,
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
            products: conv.inputs * conv.taps,
        });
    }
}

/// Whether the working memory can have buffers of this many elements, in halves that shaders read as texels and in
/// singles.
fn can_hold(gpu: &Gpu, elements: usize) -> bool {
    gpu.fits(elements) && gpu.fits_singles(elements)
}

/// The elements of the largest buffer. See [`Work`].
fn most_elements(decoder: &GpuDecoder, stages: &[GpuStage; 2], frames: usize, steps: usize) -> usize {
    let middle = 2 * frames * stages[0].rate;
    let inputs = [(decoder.channels(), 2 * frames), (stages[0].inputs, 2 * frames), (stages[1].inputs, middle)];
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

fn conv_shape(conv: &ConvLayer) -> ConvShape {
    let weights = conv.singles();
    [weights.in_channels.div_ceil(4), weights.taps]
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

impl Packed<u16> {
    /// Without parts, but with room for these weights. A copy that grows leaves its old buffers with the system's
    /// allocator, see `tests/memory.rs`.
    fn with_room_for<'a>(convs: impl Iterator<Item = &'a ConvLayer>) -> Self {
        let room = |conv: &ConvLayer| {
            let weights = conv.singles();
            let padded = weights.out_channels.next_multiple_of(4) * weights.in_channels.next_multiple_of(4);
            padded * weights.taps + ALIGNMENT / size_of::<u16>()
        };
        Self { data: Vec::with_capacity(convs.map(room).sum()) }
    }

    /// Appends a convolution's weights, multiplied by `scale`, in the order of [`interleaved`]. Mini and Kokoro have
    /// 48 million of them, so this converts four at a time.
    fn push_weights(&mut self, conv: &ConvLayer, scale: f32) -> Range<usize> {
        let weights = conv.singles();
        let (outputs, inputs, taps) = (weights.out_channels.div_ceil(4), weights.in_channels, weights.taps);
        let part = self.push(std::iter::repeat_n(0, outputs * inputs.div_ceil(4) * taps * 16));
        let mut groups =
            self.data[part.start / 2..part.end / 2].as_chunks_mut::<4>().0.as_chunks_mut::<4>().0.iter_mut();
        for o in 0..outputs {
            for first in (0..inputs).step_by(4) {
                for (k, group) in (0..taps).zip(groups.by_ref()) {
                    for (i, halves) in (first..inputs).zip(group) {
                        *halves = (F32x4::load(weights.four(o, i, k)) * F32x4::splat(scale)).to_half();
                    }
                }
            }
        }
        part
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

/// Where a residual block's half-precision weights are. See [`StagePlan`].
struct ResidualPlan {
    conv1: Range<usize>,
    conv2: Range<usize>,
    shortcut: Option<Range<usize>>,
}

impl ResidualPlan {
    fn new(block: &ResidualBlock, halves: &mut Packed<u16>) -> Self {
        let mut push = |conv, scale| halves.push_weights(conv, scale);
        Self {
            conv1: push(&block.conv1, 1.0),
            conv2: push(&block.conv2, RESIDUAL_SCALE),
            shortcut: block.shortcut.as_ref().map(|conv| push(conv, RESIDUAL_SCALE)),
        }
    }
}

impl GpuDecoder {
    fn new(
        gpu: &Arc<Gpu>,
        kernels: &Kernels,
        core: &VocoderCore,
        plans: &[ResidualPlan],
        weights: &Buffer,
        singles: &mut Packed<f32>,
        params: &mut Packed<f32>,
    ) -> Result<Self> {
        let blocks = residual_blocks(core).zip(plans);
        let blocks =
            blocks.map(|(block, plan)| GpuResidualBlock::new(gpu, kernels, block, plan, weights, singles, params));
        let blocks = blocks.collect::<Result<Vec<_>>>()?;
        // The channels that join each block are put behind the first one's outputs.
        let is_chain =
            blocks.windows(2).all(|pair| pair[0].outputs == blocks[0].outputs && pair[0].outputs < pair[1].inputs);
        let doubles = |block: &GpuResidualBlock| block.upsample.is_some();
        let doubles_last = blocks.split_last().is_some_and(|(last, rest)| doubles(last) && !rest.iter().any(doubles));
        check!(is_chain && doubles_last, "no shader for this decoder");
        let channels = blocks.iter().map(|block| block.inputs).max().unwrap_or(0);
        let mut per_channel =
            |values: &[f32]| singles.push((0..channels).flat_map(|_| values.iter().flat_map(|&value| [value; 4])));
        Ok(Self { identity: per_channel(&[1.0, 0.0]), repeat: per_channel(&[0.0, 1.0, 1.0, 0.0]), blocks })
    }

    /// The most that any buffer has, in groups of four.
    fn channels(&self) -> usize {
        self.blocks.iter().map(|block| block.inputs.max(block.outputs)).max().unwrap_or(0)
    }
}

impl GpuResidualBlock {
    fn new(
        gpu: &Arc<Gpu>,
        kernels: &Kernels,
        block: &ResidualBlock,
        plan: &ResidualPlan,
        weights: &Buffer,
        singles: &mut Packed<f32>,
        params: &mut Packed<f32>,
    ) -> Result<Self> {
        let (Some(shortcut), Some(shortcut_plan)) = (&block.shortcut, &plan.shortcut) else {
            return Err(Error::new("no shader for a residual block without a shortcut"));
        };
        let mut conv = |conv: &ConvLayer, plan: &Range<usize>, scale: f32| {
            let shape = conv_shape(conv);
            let outputs = conv.singles().out_channels;
            let bias = conv.singles().bias.map_or(vec![0.0; outputs], |bias| bias.iter().map(|b| scale * b).collect());
            Ok::<_, Error>(GpuBigConv {
                conv: kernels.big_conv(shape)?,
                weights: gpu.texels(weights, plan.clone())?,
                bias: singles.push_channels(&bias),
                taps: shape[1],
            })
        };
        let conv1 = conv(&block.conv1, &plan.conv1, 1.0)?;
        let conv2 = conv(&block.conv2, &plan.conv2, RESIDUAL_SCALE)?;
        let shortcut = conv(shortcut, shortcut_plan, RESIDUAL_SCALE)?;
        let [inputs, outputs] = [&block.conv1, &block.conv2].map(|conv| conv_shape(conv)[0]);
        // The style fills these in.
        let mut norm = |channels: usize| params.push(std::iter::repeat_n(0.0, 16 * channels));
        Ok(Self {
            inputs,
            outputs,
            norm1: norm(inputs),
            norm2: norm(outputs),
            upsample: block.upsample.as_ref().map(|(weights, bias)| {
                let value = |c: usize, k: usize| if k < 3 { weights.get(3 * c + k) } else { bias.get(c) };
                let order = (0..inputs).flat_map(|c| (0..16).map(move |i| (4 * c + i % 4, i / 4)));
                singles.push(order.map(|(c, k)| value(c, k).copied().unwrap_or(0.0)))
            }),
            conv1,
            conv2,
            shortcut,
        })
    }
}

/// Where a stage's half-precision weights are. They come first, since views of them need the finished buffer.
struct StagePlan {
    upsample: Range<usize>,
    blocks: Vec<Vec<Range<usize>>>,
}

impl StagePlan {
    fn new(stage: &Stage, halves: &mut Packed<u16>) -> Self {
        let block = |halves: &mut Packed<u16>, block| {
            layers(block).map(|(layer, _)| halves.push_weights(&layer.conv, 1.0)).collect()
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
            conv: kernels.big_conv(conv_shape(&block.rounds[0].plain.conv))?,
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
    /// Of a big convolution, see [`Dispatch::products`].
    fn products(&self, big_conv: usize) -> usize {
        self.big_convs[big_conv].0.iter().product()
    }

    /// Where the convolution for this shape is.
    fn big_conv(&self, shape: ConvShape) -> Result<usize> {
        let found = self.big_convs.iter().position(|(other, _)| *other == shape);
        found.ok_or_else(|| Error::new("no shader for this convolution"))
    }

    /// Compiling is slow, and the driver does it on the calling thread, so the big shaders get one each.
    fn new(gpu: &Arc<Gpu>, core: &VocoderCore) -> Result<Self> {
        const STORAGE: [Kind; 4] = [Kind::Storage; 4];
        const TEXELS: [Kind; 5] = [Kind::Texels, Kind::Texels, Kind::Storage, Kind::Storage, Kind::Storage];
        let streams = core.stages[0].blocks.len();
        check!(matches!(streams, 2 | 3) && core.stages[1].blocks.len() == streams, "no shader for this vocoder");
        let snakes = core.stages.iter().flat_map(blocks).map(|block| &block.rounds[0].plain.conv);
        let decoder = residual_blocks(core).flat_map(residual_convs);
        let mut shapes: Vec<ConvShape> = snakes.chain(decoder).map(conv_shape).collect();
        shapes.sort_unstable();
        shapes.dedup();
        let big_conv = |shape: ConvShape| {
            let constants = shape.map(|size| size as i32);
            Ok((shape, gpu.kernel(include_bytes!("shaders/snake_conv.spv"), &TEXELS, &constants)?))
        };
        std::thread::scope(|scope| {
            let spawn = |shape| std::thread::Builder::new().spawn_scoped(scope, move || big_conv(shape));
            let compiling: std::io::Result<Vec<_>> = shapes.into_iter().map(spawn).collect();
            let compiling = compiling.map_err(|e| Error::new(format!("cannot start a thread: {e}")))?;
            let small = Self {
                big_convs: Vec::new(),
                moments: gpu.kernel(include_bytes!("shaders/moments.spv"), &STORAGE[..2], &[])?,
                affine: gpu.kernel(include_bytes!("shaders/affine.spv"), &STORAGE[..3], &[])?,
                snake: gpu.kernel(include_bytes!("shaders/snake.spv"), &STORAGE, &[])?,
                leaky: gpu.kernel(include_bytes!("shaders/leaky.spv"), &STORAGE[..3], &[])?,
                leaky_double: gpu.kernel(include_bytes!("shaders/leaky_double.spv"), &STORAGE, &[])?,
                average: gpu.kernel(include_bytes!("shaders/average.spv"), &STORAGE, &[streams as i32])?,
                average_half: gpu.kernel(include_bytes!("shaders/average_half.spv"), &STORAGE, &[streams as i32])?,
                upsample: gpu.kernel(include_bytes!("shaders/upsample.spv"), &TEXELS, &[])?,
                conv: gpu.kernel(include_bytes!("shaders/conv.spv"), &STORAGE, &[])?,
            };
            let big_convs = compiling.into_iter().map(|thread| thread.join().unwrap_or_else(|p| resume_unwind(p)));
            Ok(Self { big_convs: big_convs.collect::<Result<_>>()?, ..small })
        })
    }
}

impl Work {
    fn new(
        gpu: &Arc<Gpu>,
        decoder: &GpuDecoder,
        stages: &[GpuStage; 2],
        spectrum: &GpuConv,
        inputs: &CoreInputs,
    ) -> Result<Self> {
        let steps = inputs.excitation.len();
        let frames = inputs.decoder.front.len();
        let lens = [2 * frames * stages[0].rate, steps];
        // Elements of a tensor, and the most of the two stages for buffers that both use.
        let elements = |channels: usize, len: usize| channels * stride(len);
        let either =
            |size: &dyn Fn(&GpuStage, usize) -> usize| size(&stages[0], lens[0]).max(size(&stages[1], lens[1]));
        // The decoder uses some of them too.
        let decoded = elements(decoder.channels(), 2 * frames);
        let signal = either(&|stage, len| elements(stage.channels, len));
        let shared = signal.max(decoded);
        // A workgroup that reaches past the end of a text loads what is there before it drops the result.
        let singles = |elements: usize, placement| gpu.buffer(16 * (elements + GROUP_STEPS), placement, false);
        let halves = |elements: usize| gpu.buffer(8 * (elements + GROUP_STEPS), Placement::Device, true);
        let features = elements(stages[0].inputs, 2 * frames);
        let relay = || singles(elements(decoder.channels(), frames), Placement::Upload);
        let moments = either(&|stage, len| stage.channels * len.div_ceil(GROUP_STEPS));
        let moments = moments.max(decoder.channels() * (2 * frames).div_ceil(GROUP_STEPS));
        Ok(Self {
            steps,
            front: singles(elements(decoder.blocks[0].inputs, frames), Placement::Upload)?,
            relay: [relay()?, relay()?],
            features: singles(features, Placement::Device)?,
            coarse: singles(elements(stages[0].excitation.inputs, inputs.coarse.len()), Placement::Upload)?,
            excitation: singles(elements(stages[1].excitation.inputs, steps), Placement::Upload)?,
            activated_features: halves(features.max(elements(stages[1].inputs, lens[0])))?,
            activated: halves(shared)?,
            streams: stages[0].blocks.iter().map(|_| singles(signal, Placement::Device)).collect::<Result<_>>()?,
            middle: singles(shared, Placement::Device)?,
            moments: singles(2 * moments, Placement::Device)?,
            affine: singles(2 * decoder.channels().max(stages[0].channels), Placement::Device)?,
            spectrum: singles(elements(spectrum.outputs, steps), Placement::Readback)?,
        })
    }
}

impl Work {
    fn bytes(&self) -> usize {
        let inputs = [&self.features, &self.coarse, &self.excitation, &self.activated_features, &self.activated];
        let rest = [&self.front, &self.middle, &self.moments, &self.affine, &self.spectrum];
        inputs.into_iter().chain(rest).chain(&self.relay).chain(&self.streams).map(Buffer::size).sum()
    }
}

/// Copies a tensor into the shaders' layout, halos included, from group `first` of four channels.
fn write(rt: &mut Runtime, x: &Tensor, buffer: &mut Buffer, first: usize) {
    let row_len = 4 * stride(x.len());
    let groups = buffer.singles_mut().chunks_exact_mut(row_len);
    let mut groups: Vec<_> = groups.skip(first).take(x.channels().div_ceil(4)).collect();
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
    fn weights_are_the_same_four_at_a_time() {
        for name in ["pico.ktw", "mini.ktw"] {
            let Some(model) = crate::accel::tests::model(name) else { return };
            let core = model.vocoder_core();
            let decoder = residual_blocks(core).flat_map(|block| [&block.conv1].into_iter().chain(&block.shortcut));
            let vocoder = blocks(&core.stages[1]).flat_map(layers).map(|(layer, _)| &layer.conv);
            for conv in decoder.chain(vocoder) {
                let mut found = Packed::default();
                found.push(vec![7; 3]);
                let part = found.push_weights(conv, 0.3);
                let expected: Vec<_> = interleaved(conv).map(|w| half::from_f32(w * 0.3)).collect();
                assert!(found.data[part.start / 2..part.end / 2] == expected);
                assert_eq!(found.data.len(), part.end / 2);
            }
        }
    }
}
