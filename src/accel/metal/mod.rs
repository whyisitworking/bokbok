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
pub(crate) mod device;
mod packing;
mod recorder;
mod text;

use super::common::{big_convs, blocks, layers, patience, residual_blocks, residual_convs};
use super::job::{Job, Memory, VocoderJob};
use crate::check;
use crate::error::{Error, Result};
use crate::model::{AdaIn, Bert, CoreInputs, VocoderCore, BINS};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use device::{Buffer, Gpu, Kernel, Library};
pub(crate) use packing::padded;
use packing::{most_channels, Packer};
use recorder::Recorder;
use std::fmt::Write;
use std::panic::resume_unwind;
use std::sync::Arc;
use text::TextModel;

/// Time steps before and after the signal in every tensor. More than the longest reach of a convolution, and than what
/// the last tile adds to that.
pub(crate) const HALO: usize = 64;
/// Time steps that one invocation of a convolution computes.
pub(crate) const TILE: usize = 16;
/// Time steps that one invocation of `moments` adds up.
const ROWS: usize = 256;
/// The matrix products take channels in multiples of this.
const CHANNELS: usize = 16;
/// Output channels that a SIMD group computes at a time, if a convolution's can be divided by it.
const WIDTH: usize = 32;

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
pub(crate) struct Shape {
    pub inputs: usize,
    pub outputs: usize,
    pub taps: usize,
}

pub(super) struct MetalVocoder {
    gpu: Arc<Gpu>,
    kernels: Kernels,
    plan: Plan,
    /// All weights, in half precision.
    weights: Buffer,
    /// Four rows for every snake convolution: bias, alpha, gain and offset. The last two depend on the style. The same
    /// for every normalisation in the decoder, which has no use for the first two. One row for every other
    /// convolution: the bias. Then [`GpuDecoder::identity`], and the weights that double the time axis.
    params: Buffer,
}

/// The steps of the model, and where their weights are.
struct Plan {
    decoder: GpuDecoder,
    stages: [GpuStage; 2],
    spectrum: GpuConv,
}

/// Offsets are in bytes, in [`MetalVocoder::params`].
struct GpuDecoder {
    /// Each hands its result to the next. The last doubles the time axis.
    blocks: Vec<GpuResidualBlock>,
    /// Gains of one and offsets of zero.
    identity: usize,
    /// Weights with which [`Kernels::leaky_double`] repeats every step.
    repeat: usize,
}

/// See [`ResidualBlock`](crate::model::ResidualBlock). Offsets are in bytes, in [`MetalVocoder::params`].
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
    /// In bytes, in [`MetalVocoder::weights`].
    weights: usize,
    /// In bytes, in [`MetalVocoder::params`].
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

/// Working memory.
pub struct Work {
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

impl Job for MetalVocoder {
    type Input = CoreInputs;
    type Memory = Work;

    fn wait(&self) -> Result<()> {
        self.gpu.wait()
    }

    fn allocate(&self, inputs: &CoreInputs) -> Result<(usize, Work)> {
        Ok((inputs.excitation.len(), Work::new(&self.gpu, &Sizes::new(&self.plan, inputs))?))
    }

    fn submit(&self, rt: &mut Runtime, work: &mut Work, inputs: &CoreInputs) -> Result<()> {
        let steps = inputs.excitation.len();
        write(rt, &inputs.decoder.front, &mut work.front);
        let first = &self.plan.decoder.blocks[0];
        for buffer in &mut work.relay {
            write_behind(rt, first.conv2.shape.outputs, &inputs.decoder.skip, buffer);
        }
        write(rt, &inputs.coarse, &mut work.coarse);
        write(rt, &inputs.excitation, &mut work.excitation);

        self.gpu.submit(&Recorder::record(self, work, inputs), patience(steps))
    }

    fn read(&self, rt: &mut Runtime, work: &mut Work, len: usize) -> Tensor {
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, len);
        read(rt, &mut work.spectrum, &mut spectrum);
        spectrum
    }
}

impl VocoderJob for MetalVocoder {
    type Text = TextModel;
    const MIN_TOKENS: usize = 0;

    fn new(core: &VocoderCore) -> Result<Self> {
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
        Ok(Self { gpu, kernels, plan, weights, params })
    }

    fn text(&self, bert: &Bert) -> Result<TextModel> {
        TextModel::new(&self.gpu, bert)
    }

    fn fits(&self, inputs: &CoreInputs) -> bool {
        self.gpu.fits(Sizes::new(&self.plan, inputs).largest())
    }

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
}

/// Of a tensor with its halos.
fn rows(len: usize) -> usize {
    len + 2 * HALO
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
pub(crate) fn compile_all<T: AsRef<str> + Sync>(library: &Library, names: &[T]) -> Result<Vec<Kernel>> {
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
pub(crate) fn source(shapes: &[Shape], streams: usize) -> String {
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
pub(crate) fn instantiate(source: &mut String, name: &str, instance: &str) {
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
    fn new(gpu: &Arc<Gpu>, sizes: &Sizes) -> Result<Self> {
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
            front: gpu.buffer(sizes.front)?,
            relay: [gpu.buffer(sizes.relay)?, gpu.buffer(sizes.relay)?],
            features: gpu.buffer(sizes.features)?,
            coarse: gpu.buffer(sizes.coarse)?,
            excitation: gpu.buffer(sizes.excitation)?,
            lanes: (0..sizes.lanes).map(|_| lane()).collect::<Result<_>>()?,
            spectrum: gpu.buffer(sizes.spectrum)?,
        })
    }
}

impl Memory for Work {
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
pub(crate) fn write(rt: &mut Runtime, x: &Tensor, buffer: &mut Buffer) {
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
pub(crate) fn read(rt: &mut Runtime, buffer: &mut Buffer, x: &mut Tensor) {
    let channels = padded(x.channels());
    let from = &buffer.singles()[HALO * channels..];
    rt.pool.for_each_row(x, |c, row| {
        row.iter_mut().zip(from[c..].iter().step_by(channels)).for_each(|(to, from)| *to = *from);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
