//! The vocoder core on a GPU, through Vulkan 1.1 with half-precision arithmetic.
//!
//! The big convolutions take their inputs and weights in half precision, sum over the taps in half precision, and
//! over the channels in single precision, as does everything between them. The shaders are in `shaders`, with their
//! memory layout in `common.glsl`; `shaders/build.sh` compiles them.
//!
//! The text model has its own shaders, in the same folder, and its own file: [`text`].
//!
//! An utterance is one list of about 170 steps, or 210 for the big models, which goes to the GPU in one or more parts.
//! It cannot be cut up along time, because the normalisations look at all of it.
pub(crate) mod device;
#[cfg(test)]
mod lost_work;
mod packing;
mod recorder;
mod text;

use super::common::{big_convs, blocks, layers, patience, residual_blocks, residual_convs, STEPS_PER_SECOND};
use super::job::{Job, Memory, VocoderJob};
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::Affine;
use crate::model::{AdaIn, Bert, CoreInputs, VocoderCore, BINS, STEPS_PER_FRAME};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use device::{Buffer, Gpu, Kernel, Kind, Placement, Priority, Texels};
use packing::{conv_shape, Packed, ResidualPlan, StagePlan};
use recorder::Recorder;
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

pub(super) struct VulkanVocoder {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    decoder: GpuDecoder,
    stages: [GpuStage; 2],
    spectrum: GpuConv,
    /// Weights in single precision, and biases.
    singles: Buffer,
    /// Bias, alpha, gain and offset of every snake convolution, and of every normalisation in the decoder, which has no
    /// use for the first two. The last two depend on the style.
    params: Buffer,
}

/// A small convolution in single precision. Ranges are bytes in [`VulkanVocoder::singles`].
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
    /// Gains of one and offsets of zero, in bytes of [`VulkanVocoder::singles`].
    identity: Range<usize>,
    /// Weights with which [`Kernels::leaky_double`] repeats every step.
    repeat: Range<usize>,
}

/// See [`ResidualBlock`](crate::model::ResidualBlock). Ranges are bytes in [`VulkanVocoder::singles`], or for the
/// norms in [`VulkanVocoder::params`].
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
    /// Bytes in [`VulkanVocoder::singles`].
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
    /// Bytes in [`VulkanVocoder::params`].
    params: Range<usize>,
    dilation: usize,
}

/// Working memory.
pub struct Work {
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

impl Job for VulkanVocoder {
    type Input = CoreInputs;
    type Memory = Work;

    fn wait(&self) -> Result<()> {
        self.gpu.wait()
    }

    fn allocate(&self, inputs: &CoreInputs) -> Result<(usize, Work)> {
        let work = Work::new(&self.gpu, &self.decoder, &self.stages, &self.spectrum, inputs)?;
        Ok((inputs.excitation.len(), work))
    }

    fn submit(&self, rt: &mut Runtime, work: &mut Work, inputs: &CoreInputs) -> Result<()> {
        let steps = inputs.excitation.len();
        write(rt, &inputs.decoder.front, &mut work.front, 0);
        for buffer in &mut work.relay {
            write(rt, &inputs.decoder.skip, buffer, self.decoder.blocks[0].outputs);
        }
        write(rt, &inputs.coarse, &mut work.coarse, 0);
        write(rt, &inputs.excitation, &mut work.excitation, 0);
        work.spectrum.invalidate(4 * self.spectrum.outputs * stride(steps));

        let mut recorder = Recorder { core: self, work, steps: Vec::new() };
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
        self.gpu.submit(&recorder.steps, patience(steps))
    }

    fn read(&self, rt: &mut Runtime, work: &mut Work, len: usize) -> Tensor {
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, len);
        read(rt, &mut work.spectrum, &mut spectrum);
        spectrum
    }
}

impl VocoderJob for VulkanVocoder {
    type Text = TextModel;
    const MIN_TOKENS: usize = text::MIN_TOKENS;

    fn new(core: &VocoderCore) -> Result<Self> {
        let gpu = Gpu::open(Priority::Normal)?;
        let decoded = residual_blocks(core).flat_map(residual_convs);
        let mut halves = Packed::with_room_for(decoded.chain(core.stages.iter().flat_map(big_convs)));
        let mut singles = Packed::<f32>::default();
        let decoder_plan: Vec<_> = residual_blocks(core).map(|block| ResidualPlan::new(block, &mut halves)).collect();
        let plans = core.stages.each_ref().map(|stage| StagePlan::new(stage, &mut halves));
        let mut params = Packed::<f32>::default();

        let mut weights = gpu.buffer(2 * halves.data.len(), Placement::Upload, true)?;
        weights.halves_mut()[..halves.data.len()].copy_from_slice(&halves.data);
        let weights = Arc::new(weights);
        let kernels = Kernels::new(&gpu, core)?;
        let decoder = GpuDecoder::new(&kernels, core, &decoder_plan, &weights, &mut singles, &mut params)?;
        let mut stage =
            |i: usize| GpuStage::new(&kernels, &core.stages[i], &plans[i], &weights, &mut singles, &mut params);
        let stages = [stage(0)?, stage(1)?];
        let steps = MIN_SECONDS * STEPS_PER_SECOND;
        check!(
            can_hold(&gpu, most_elements(&decoder, &stages, steps / STEPS_PER_FRAME, steps)),
            "this GPU's buffers are too small"
        );
        let spectrum = GpuConv::new(&core.spectrum, &mut singles);
        Ok(Self {
            kernels,
            decoder,
            stages,
            spectrum,
            singles: singles.upload(&gpu)?,
            params: params.upload(&gpu)?,
            gpu,
        })
    }

    fn text(&self, bert: &Bert) -> Result<TextModel> {
        TextModel::new(&self.gpu, bert)
    }

    fn fits(&self, inputs: &CoreInputs) -> bool {
        let (frames, steps) = (inputs.decoder.front.len(), inputs.excitation.len());
        can_hold(&self.gpu, most_elements(&self.decoder, &self.stages, frames, steps))
    }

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

impl Kernels {
    /// Of a big convolution, see `Dispatch::products`.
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

impl Memory for Work {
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

/// The reverse of `write`.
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
}
