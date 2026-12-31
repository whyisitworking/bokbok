//! The vocoder: its convolutions on the GPU with Bokbok's own shaders, between which tensors have halos of zeros, see
//! `common.glsl`. A long piece goes through in windows, so that memory does not grow with it.
use super::super::sound::Source;
use super::super::vocoder::{self, Vocoder, BINS, DILATIONS, LOOP};
use super::super::voice::BANDS;
use super::kernels::{self, Device, GpuLayer};
use crate::accel::vulkan::device::{Binding, Buffer, Dispatch, Gpu, Kernel, Kind, Placement, Push};
use crate::check;
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
#[cfg(test)]
use crate::weights::Weights;
use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::Arc;
use std::thread;
use Binding::{AllStorage, AllTexels, Texels};

/// Zeros on both sides of each row, `HALO` in the shaders.
const HALO: usize = 32;
/// Invocations per workgroup, and steps for shaders that compute four each.
const WORKGROUP: usize = 64;
const GROUP_STEPS: usize = 4 * WORKGROUP;
/// Frames that go through at once, at most.
const WINDOW: usize = 300;
/// Frames that are computed twice on each side of a window's own. The convolutions see 13 frames far.
const EDGE: usize = 16;
/// Channels of the spectrogram's features and of each stage, in groups of four.
const FEATURES: usize = 128;
const GROUPS: [usize; 3] = [64, 32, 16];
/// Taps of the blocks' convolutions.
const TAPS: [usize; 3] = [3, 7, 11];
/// Before each upsampling, and before the last convolution.
const SLOPE: f32 = 0.1;
const LAST_SLOPE: f32 = 0.01;

struct Kernels {
    /// For each stage and each of [`TAPS`].
    snake_convs: Vec<Kernel>,
    snake: Kernel,
    /// For two and for three taps.
    upsample: [Kernel; 2],
    average: Kernel,
    average_half: Kernel,
    conv: Kernel,
    repeat: Kernel,
}

#[cfg(test)]
impl Kernels {
    fn name(&self, kernel: &Kernel) -> String {
        let same = |other: &Kernel| std::ptr::eq(kernel, other);
        if let Some(i) = self.snake_convs.iter().position(same) {
            return format!("snake_conv, {} channels, {} taps", 4 * GROUPS[i / TAPS.len()], TAPS[i % TAPS.len()]);
        }
        let others = [
            (&self.snake, "snake"),
            (&self.upsample[0], "upsample"),
            (&self.upsample[1], "upsample"),
            (&self.average, "average"),
            (&self.average_half, "average"),
            (&self.conv, "conv"),
            (&self.repeat, "stored noise"),
        ];
        others.iter().find(|(other, _)| same(other)).expect("a kernel of the vocoder").1.to_owned()
    }
}

/// A small convolution in single precision. Counts are groups of four channels.
struct Conv {
    weights: Buffer,
    bias: Buffer,
    outputs: usize,
    inputs: usize,
    taps: usize,
}

/// A transposed convolution, as one filter for each output between two inputs.
struct Upsample {
    filters: GpuLayer,
    bias: Buffer,
    rate: usize,
    cut: usize,
}

struct SnakeConv {
    layer: GpuLayer,
    /// The bias, then the Snake function's parameter.
    params: Buffer,
    dilation: usize,
}

/// In the order they run: dilated, plain, dilated, ...
struct Block(Vec<SnakeConv>);

struct Stage {
    upsample: Upsample,
    excitation: Block,
    blocks: Vec<Block>,
}

struct Work {
    frames: usize,
    mel: Buffer,
    features: Buffer,
    /// In halves, before an upsampling.
    activated_features: Buffer,
    /// What the excitation blocks start from. Only when the excitation is computed for a piece.
    steering: Option<[Buffer; 3]>,
    streams: [Buffer; 3],
    middle: Buffer,
    /// In halves, after a Snake function.
    activated: Buffer,
    /// Written by a shader of Bokbok's other models, and not used here.
    moments: Buffer,
    spectrum: Buffer,
}

/// Frames that are computed together.
struct Window {
    own: Range<usize>,
    /// With those that are computed twice.
    all: Range<usize>,
}

pub struct GpuVocoder {
    kernels: Kernels,
    first: Conv,
    stages: Vec<Stage>,
    last: Conv,
    /// For the Snake functions: gains of one and offsets of zero.
    identity: Buffer,
    /// For each stage what its excitation block makes of [`Vocoder::looped`], [`LOOP`] frames of it, in halves.
    noise: [Buffer; 3],
    work: Option<Work>,
}

/// Steps of each stage for a frame.
fn rate(stage: usize) -> usize {
    [8, 40, 120][stage]
}

/// The last stage has one step more, like the transform.
fn steps(stage: usize, frames: usize) -> usize {
    frames * rate(stage) + usize::from(stage == 2)
}

/// Elements between two groups of channels.
fn stride(len: usize) -> usize {
    len + 2 * HALO
}

/// Elements of a tensor. The shaders read up to a workgroup's steps past the end.
fn elements(groups: usize, len: usize) -> usize {
    groups * stride(len) + GROUP_STEPS
}

fn windows(frames: usize) -> Vec<Window> {
    let count = if frames <= WINDOW { 1 } else { frames.div_ceil(WINDOW - 2 * EDGE) };
    let cut = |i: usize| i * frames / count;
    let window = |i: usize| {
        let own = cut(i)..cut(i + 1);
        Window { all: own.start.saturating_sub(EDGE)..(own.end + EDGE).min(frames), own }
    };
    (0..count).map(window).collect()
}

fn shape(len: usize, outputs: usize) -> Push {
    Push { len: len as i32, stride: stride(len) as i32, outputs: outputs as i32, ..Push::default() }
}

/// Some steps of `x`, in singles and with halos.
fn write(rt: &mut Runtime, x: &Tensor, part: Range<usize>, buffer: &mut Buffer) {
    let groups = buffer.singles_mut().chunks_exact_mut(4 * stride(part.len()));
    let mut groups: Vec<_> = groups.take(x.channels().div_ceil(4)).collect();
    rt.pool.for_each_mut(&mut groups, |group, out| {
        let rows: [Option<&[f32]>; 4] =
            std::array::from_fn(|c| (4 * group + c < x.channels()).then(|| &x.row(4 * group + c)[part.clone()]));
        out.fill(0.0);
        for (t, out) in out.as_chunks_mut::<4>().0[HALO..HALO + part.len()].iter_mut().enumerate() {
            *out = rows.map(|row| row.map_or(0.0, |row| row[t]));
        }
    });
}

impl Kernels {
    /// The driver compiles on the calling thread, so the big shaders get one each.
    fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        const S: [Kind; 4] = [Kind::Storage; 4];
        const T: [Kind; 5] = [Kind::Texels, Kind::Texels, Kind::Storage, Kind::Storage, Kind::Storage];
        let snake_conv = |groups: usize, taps: usize| {
            let spirv = include_bytes!("../../accel/vulkan/shaders/snake_conv.spv");
            gpu.kernel(spirv, &T, &[groups as i32, taps as i32])
        };
        let upsample =
            |taps: i32| gpu.kernel(include_bytes!("../../accel/vulkan/shaders/chatterbox/upsample.spv"), &T, &[taps]);
        thread::scope(|scope| {
            let shapes = GROUPS.into_iter().flat_map(|groups| TAPS.map(|taps| (groups, taps)));
            let spawn = |(groups, taps)| thread::Builder::new().spawn_scoped(scope, move || snake_conv(groups, taps));
            let compiling: std::io::Result<Vec<_>> = shapes.map(spawn).collect();
            let compiling = compiling.map_err(|e| Error::new(format!("cannot start a thread: {e}")))?;
            let small = Self {
                snake_convs: Vec::new(),
                snake: gpu.kernel(include_bytes!("../../accel/vulkan/shaders/snake.spv"), &S, &[])?,
                upsample: [upsample(2)?, upsample(3)?],
                average: gpu.kernel(include_bytes!("../../accel/vulkan/shaders/average.spv"), &S, &[3])?,
                average_half: gpu.kernel(include_bytes!("../../accel/vulkan/shaders/average_half.spv"), &S, &[3])?,
                conv: gpu.kernel(include_bytes!("../../accel/vulkan/shaders/conv.spv"), &S, &[])?,
                repeat: gpu.kernel(
                    include_bytes!("../../accel/vulkan/shaders/chatterbox/loop.spv"),
                    &[Kind::Storage; 2],
                    &[],
                )?,
            };
            let compiled = compiling.into_iter().map(|thread| thread.join().unwrap_or_else(|p| resume_unwind(p)));
            Ok(Self { snake_convs: compiled.collect::<Result<_>>()?, ..small })
        })
    }

    fn snake_conv(&self, stage: usize, taps: usize) -> &Kernel {
        &self.snake_convs[stage * TAPS.len() + (taps - TAPS[0]) / 4]
    }
}

impl Conv {
    fn new(device: &Device, layer: &super::super::layers::Layer) -> Result<Self> {
        let [outputs, inputs, taps] = layer.shape();
        let (from, groups) = (layer.plain_weights(), [outputs.div_ceil(4), inputs.div_ceil(4)]);
        let mut weights = Vec::with_capacity(16 * groups[0] * groups[1] * taps);
        for (o, i) in (0..groups[0]).flat_map(|o| (0..groups[1]).map(move |i| (o, i))) {
            for (tap, at) in (0..taps).flat_map(|tap| (0..16).map(move |at| (tap, at))) {
                let (o, i) = (4 * o + at % 4, 4 * i + at / 4);
                weights.push(if o < outputs && i < inputs { from[(o * inputs + i) * taps + tap] } else { 0.0 });
            }
        }
        let bias = layer.bias().ok_or_else(|| Error::new("a convolution without a bias"))?;
        let (weights, bias) = (device.channels(&weights)?, device.channels(bias)?);
        Ok(Self { weights, bias, outputs: groups[0], inputs: groups[1], taps })
    }

    fn bytes(&self) -> usize {
        self.weights.size() + self.bias.size()
    }
}

impl Upsample {
    fn new(device: &Device, stage: &vocoder::Stage) -> Result<Self> {
        let [outputs, inputs, _] = stage.phases[0].shape();
        let taps = stage.phases.iter().map(|phase| phase.taps()).max().unwrap_or(0);
        check!(matches!(taps, 2 | 3), "no shader for this upsampling");
        let mut filters = Vec::with_capacity(stage.phases.len() * outputs * inputs * taps);
        for phase in &stage.phases {
            // Zeros precede a filter with fewer taps.
            for filter in phase.plain_weights().chunks_exact(phase.taps()) {
                filters.extend(std::iter::repeat_n(0.0, taps - phase.taps()));
                filters.extend(filter);
            }
        }
        let rate = stage.phases.len();
        let filters = GpuLayer::new(device, &filters, None, [rate * outputs, inputs, taps])?;
        Ok(Self { filters, bias: device.channels(&stage.bias)?, rate, cut: stage.cut })
    }

    fn bytes(&self) -> usize {
        self.filters.bytes() + self.bias.size()
    }
}

impl Block {
    fn new(device: &Device, block: &vocoder::Block) -> Result<Self> {
        let rounds = block.0.iter().zip(DILATIONS).flat_map(|([first, second], d)| [(first, d), (second, 1)]);
        let layers = rounds.map(|(active, dilation)| {
            let conv = &active.conv;
            check!(TAPS.contains(&conv.taps()), "no shader for this convolution");
            let bias = conv.bias().ok_or_else(|| Error::new("a convolution without a bias"))?;
            let params = device.channels(&[bias, &active.alpha[..]].concat())?;
            Ok(SnakeConv { layer: GpuLayer::new(device, &conv.plain_weights(), None, conv.shape())?, params, dilation })
        });
        Ok(Self(layers.collect::<Result<_>>()?))
    }

    fn bytes(&self) -> usize {
        self.0.iter().map(|conv| conv.layer.bytes() + conv.params.size()).sum()
    }
}

impl Stage {
    fn new(device: &Device, stage: &vocoder::Stage) -> Result<Self> {
        Ok(Self {
            upsample: Upsample::new(device, stage)?,
            excitation: Block::new(device, &stage.excitation)?,
            blocks: stage.blocks.iter().map(|block| Block::new(device, block)).collect::<Result<_>>()?,
        })
    }

    fn bytes(&self) -> usize {
        self.upsample.bytes() + self.excitation.bytes() + self.blocks.iter().map(Block::bytes).sum::<usize>()
    }
}

impl Work {
    fn new(device: &Device, frames: usize) -> Result<Self> {
        let singles = |elements: usize, placement| device.gpu.buffer(16 * elements, placement, false);
        let halves = |elements: usize| device.gpu.buffer(8 * elements, Placement::Device, true);
        let most = (0..3).map(|i| elements(GROUPS[i], steps(i, frames))).max().unwrap_or(0);
        // The inputs of the three upsamplings.
        let before = [(FEATURES, frames), (GROUPS[0], steps(0, frames)), (GROUPS[1], steps(1, frames))];
        let before = before.into_iter().map(|(groups, len)| elements(groups, len)).max().unwrap_or(0);
        check!(device.gpu.fits(most) && device.gpu.fits_singles(most), "this GPU's buffers are too small");
        let moments = (0..3).map(|i| 2 * steps(i, frames).div_ceil(GROUP_STEPS) * GROUPS[i]).max().unwrap_or(0);
        let stream = || singles(most, Placement::Device);
        Ok(Self {
            frames,
            mel: singles(elements(BANDS / 4, frames), Placement::Upload)?,
            features: singles(elements(FEATURES, frames), Placement::Device)?,
            activated_features: halves(before)?,
            steering: None,
            streams: [stream()?, stream()?, stream()?],
            middle: stream()?,
            activated: halves(most)?,
            moments: singles(moments, Placement::Device)?,
            spectrum: singles(elements((2 * BINS).div_ceil(4), steps(2, frames)), Placement::Readback)?,
        })
    }

    fn make_steering(&mut self, device: &Device) -> Result<()> {
        if self.steering.is_none() {
            let buffer =
                |i: usize| device.gpu.buffer(16 * elements(GROUPS[i], steps(i, self.frames)), Placement::Upload, false);
            self.steering = Some([buffer(0)?, buffer(1)?, buffer(2)?]);
        }
        Ok(())
    }

    fn write_steering(&mut self, rt: &mut Runtime, device: &Device, steering: &[Tensor; 3]) -> Result<()> {
        self.make_steering(device)?;
        for (x, buffer) in steering.iter().zip(self.steering.iter_mut().flatten()) {
            write(rt, x, 0..x.len(), buffer);
        }
        Ok(())
    }

    fn bytes(&self) -> usize {
        let single = [&self.mel, &self.features, &self.activated_features, &self.middle, &self.activated];
        let all = single.into_iter().chain([&self.moments, &self.spectrum]).chain(&self.streams);
        all.chain(self.steering.iter().flatten()).map(Buffer::size).sum()
    }
}

impl GpuVocoder {
    pub fn new(device: &Device, rt: &mut Runtime, own: &Vocoder) -> Result<Self> {
        let is_known = own.stages.len() == GROUPS.len()
            && own.stages.iter().zip(GROUPS).all(|(stage, groups)| stage.bias.len() == 4 * groups);
        check!(is_known, "no shader for this vocoder");
        let empty = |i: usize| device.gpu.buffer(8 * GROUPS[i] * LOOP * rate(i), Placement::Upload, true);
        let mut new = Self {
            kernels: Kernels::new(&device.gpu)?,
            first: Conv::new(device, &own.first)?,
            stages: own.stages.iter().map(|stage| Stage::new(device, stage)).collect::<Result<_>>()?,
            last: Conv::new(device, &own.last)?,
            identity: device.channels(&[[1.0; 4], [0.0; 4]].concat().repeat(GROUPS[0]))?,
            noise: [empty(0)?, empty(1)?, empty(2)?],
            work: None,
        };
        new.store_noise(rt, device, own)?;
        Ok(new)
    }

    /// The frames before and after let the loop close without a seam.
    fn store_noise(&mut self, rt: &mut Runtime, device: &Device, own: &Vocoder) -> Result<()> {
        let frames = LOOP + 2 * EDGE;
        let excitation = own.looped(rt, LOOP - EDGE, frames);
        let steering = own.steering(rt, &excitation, 0..frames);
        for (i, all) in self.excitation_blocks(rt, device, &steering)?.iter().enumerate() {
            let (first, len) = (EDGE * rate(i), LOOP * rate(i));
            check!(all.rows().flatten().all(|x| x.is_finite()), "the GPU made noise that is not finite");
            let round = Tensor::from_rows(&rt.scratch, all.channels(), len, |c, row| {
                row.copy_from_slice(&all.row(c)[first..first + len]);
            });
            kernels::write(rt, &round, &mut self.noise[i], 0, len);
        }
        Ok(())
    }

    /// Each stage's excitation block, for a whole piece at once.
    fn excitation_blocks(&self, rt: &mut Runtime, device: &Device, steering: &[Tensor; 3]) -> Result<[Tensor; 3]> {
        let frames = steering[0].len() / rate(0);
        let mut work = Work::new(device, frames)?;
        work.write_steering(rt, device, steering)?;
        self.each_stream(rt, device, &work, frames, |recorder, stage, len| recorder.excitation(stage, len))
    }

    /// The stored noise from frame `start` on, as the stages add it.
    #[cfg(test)]
    fn stored(&self, rt: &mut Runtime, device: &Device, start: usize, frames: usize) -> Result<[Tensor; 3]> {
        let work = Work::new(device, frames)?;
        self.each_stream(rt, device, &work, frames, |recorder, stage, len| recorder.repeat(stage, len, start))
    }

    /// The first stream of each stage after what `record` lists.
    fn each_stream(
        &self,
        rt: &mut Runtime,
        device: &Device,
        work: &Work,
        frames: usize,
        record: impl Fn(&mut Recorder, usize, usize),
    ) -> Result<[Tensor; 3]> {
        let mut read = |i: usize| -> Result<Tensor> {
            let (len, groups) = (steps(i, frames), GROUPS[i]);
            let mut out = device.gpu.buffer(16 * elements(groups, len), Placement::Readback, false)?;
            out.invalidate(4 * groups * stride(len));
            let mut recorder = Recorder { vocoder: self, work, steps: Vec::new() };
            record(&mut recorder, i, len);
            recorder.copy(&work.streams[0], &out, groups, len);
            device.run(&recorder.steps, device.patience(frames))?;
            drop(recorder);
            let mut stream = Tensor::new(&rt.scratch, 4 * groups, len);
            kernels::read(rt, &mut out, HALO, stride(len), &mut stream);
            Ok(stream)
        };
        Ok([read(0)?, read(1)?, read(2)?])
    }

    /// What does not change from piece to piece.
    pub fn weight_bytes(&self) -> usize {
        let small = self.first.bytes() + self.last.bytes() + self.identity.size();
        let noise: usize = self.noise.iter().map(Buffer::size).sum();
        small + noise + self.stages.iter().map(Stage::bytes).sum::<usize>()
    }

    pub fn work_bytes(&self) -> usize {
        self.work.as_ref().map_or(0, Work::bytes)
    }

    /// Gives back the working memory.
    pub fn trim(&mut self) {
        self.work = None;
    }

    /// Gets working memory for a piece of so many frames.
    pub fn make_room(&mut self, device: &Device, frames: usize) -> Result<()> {
        self.make_room_for(device, frames.min(WINDOW))
    }

    /// Gets what [`Source::Fresh`] needs besides that.
    pub fn make_room_for_tones(&mut self, device: &Device) -> Result<()> {
        self.work.as_mut().map_or(Ok(()), |work| work.make_steering(device))
    }

    fn make_room_for(&mut self, device: &Device, frames: usize) -> Result<()> {
        if self.work.as_ref().is_none_or(|work| work.frames < frames) {
            // The old goes first.
            self.work = None;
            self.work = Some(Work::new(device, frames)?);
        }
        Ok(())
    }

    /// Starts to compute [`Vocoder::spectrum`]: gives the first window to the GPU.
    pub fn start(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Vocoder,
        mel: &Tensor,
        source: Source,
    ) -> Result<()> {
        self.start_windows(rt, device, own, mel, source, &windows(mel.len()))
    }

    /// Waits for the first window and computes the others. `mel` and `source` are those of the start.
    pub fn finish(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Vocoder,
        mel: &Tensor,
        source: Source,
    ) -> Result<Tensor> {
        self.finish_windows(rt, device, own, mel, source, &windows(mel.len()))
    }

    fn start_windows(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Vocoder,
        mel: &Tensor,
        source: Source,
        windows: &[Window],
    ) -> Result<()> {
        self.make_room_for(device, windows.iter().map(|window| window.all.len()).max().unwrap_or(0))?;
        self.submit(rt, device, own, mel, source, &windows[0])
    }

    fn finish_windows(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Vocoder,
        mel: &Tensor,
        source: Source,
        windows: &[Window],
    ) -> Result<Tensor> {
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, steps(2, mel.len()));
        for (i, window) in windows.iter().enumerate() {
            if i > 0 {
                self.submit(rt, device, own, mel, source, window)?;
            }
            device.gpu.wait()?;
            let work = self.work.as_mut().ok_or_else(|| Error::new("no piece was started"))?;
            let len = steps(2, window.all.len());
            let (from, to) = (rate(2) * (window.own.start - window.all.start), rate(2) * window.own.start);
            let count = rate(2) * window.own.len() + usize::from(window.own.end == mel.len());
            let values = work.spectrum.singles();
            rt.pool.for_each_row(&mut spectrum, |c, row| {
                let group = &values[4 * (c / 4 * stride(len) + HALO + from)..][..4 * count];
                row[to..][..count].iter_mut().zip(group.as_chunks::<4>().0).for_each(|(x, four)| *x = four[c % 4]);
            });
        }
        Ok(spectrum)
    }

    fn submit(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Vocoder,
        mel: &Tensor,
        source: Source,
        window: &Window,
    ) -> Result<()> {
        let frames = window.all.len();
        let mut work = self.work.take().ok_or_else(|| Error::new("there is no working memory"))?;
        write(rt, mel, window.all.clone(), &mut work.mel);
        let start = match source {
            Source::Stored(start) => Some(start + window.all.start),
            Source::Fresh(excitation) => {
                let steering = own.steering(rt, excitation, window.all.clone());
                work.write_steering(rt, device, &steering)?;
                None
            }
        };
        work.spectrum.invalidate(4 * self.last.outputs * stride(steps(2, frames)));
        let mut recorder = Recorder { vocoder: self, work: &work, steps: Vec::new() };
        recorder.all(frames, start);
        #[cfg(test)]
        device.measure(&recorder.steps, device.patience(frames), |kernel| self.kernels.name(kernel))?;
        let submitted = device.gpu.submit(&recorder.steps, device.patience(frames));
        drop(recorder);
        self.work = Some(work);
        submitted
    }
}

/// Lists the steps of a window.
struct Recorder<'a> {
    vocoder: &'a GpuVocoder,
    work: &'a Work,
    steps: Vec<Dispatch<'a>>,
}

impl<'a> Recorder<'a> {
    /// `start` is where in the stored noise the window begins. Without it, [`Work::steering`] is used.
    fn all(&mut self, frames: usize, start: Option<usize>) {
        let (vocoder, work) = (self.vocoder, self.work);
        self.conv(&vocoder.first, &work.mel, &work.features, frames);
        let [a, b, c] = &work.streams;
        for (i, stage) in vocoder.stages.iter().enumerate() {
            let len = steps(i, frames);
            let (from, groups, from_len) = if i == 0 {
                ([&work.features; 3], FEATURES, frames)
            } else {
                ([a, b, c], GROUPS[i - 1], steps(i - 1, frames))
            };
            self.average(&vocoder.kernels.average_half, from, &work.activated_features, groups, from_len, SLOPE);
            match start {
                Some(start) => self.repeat(i, len, start),
                None => self.excitation(i, len),
            }
            self.upsample(&stage.upsample, groups, from_len, GROUPS[i], len, i == 2);
            self.copy(a, c, GROUPS[i], len);
            for (block, stream) in stage.blocks.iter().zip(&work.streams) {
                self.block(block, stream, i, len);
            }
        }
        let len = steps(2, frames);
        self.average(&vocoder.kernels.average, [a, b, c], &work.middle, GROUPS[2], len, LAST_SLOPE);
        self.conv(&vocoder.last, &work.middle, &work.spectrum, len);
    }

    /// The excitation block of a stage, from [`Work::steering`] to the first stream.
    fn excitation(&mut self, stage: usize, len: usize) {
        let work = self.work;
        let steering = work.steering.as_ref().expect("written just before");
        self.copy(&steering[stage], &work.streams[0], GROUPS[stage], len);
        self.block(&self.vocoder.stages[stage].excitation, &work.streams[0], stage, len);
    }

    /// The stored noise from frame `start` on, to the first stream.
    fn repeat(&mut self, stage: usize, len: usize, start: usize) {
        let (vocoder, groups, rate) = (self.vocoder, GROUPS[stage], rate(stage));
        self.steps.push(Dispatch {
            kernel: &vocoder.kernels.repeat,
            bindings: vec![AllStorage(&vocoder.noise[stage]), AllStorage(&self.work.streams[0])],
            push: Push { taps: (LOOP * rate) as i32, pad: (start % LOOP * rate) as i32, ..shape(len, groups) },
            workgroups: [(stride(len) * groups).div_ceil(WORKGROUP) as u32, 1, 1],
            products: 0,
        });
    }

    /// Adds the upsampled [`Work::activated_features`] to the first stream, and copies the sum to the second.
    fn upsample(
        &mut self,
        upsample: &'a Upsample,
        inputs: usize,
        input_len: usize,
        outputs: usize,
        len: usize,
        mirror: bool,
    ) {
        let (kernels, work, taps) = (&self.vocoder.kernels, self.work, upsample.filters.taps);
        self.steps.push(Dispatch {
            kernel: &kernels.upsample[taps - 2],
            bindings: vec![
                AllTexels(&work.activated_features),
                Texels(&upsample.filters.weights),
                AllStorage(&upsample.bias),
                AllStorage(&work.streams[0]),
                AllStorage(&work.streams[1]),
            ],
            push: Push {
                inputs: inputs as i32,
                input_stride: stride(input_len) as i32,
                taps: upsample.rate as i32,
                pad: upsample.cut as i32,
                flag: mirror.into(),
                ..shape(len, outputs)
            },
            // The filters reach past the end.
            workgroups: [(input_len + taps - 1).div_ceil(GROUP_STEPS) as u32, outputs as u32, upsample.rate as u32],
            products: taps * inputs,
        });
    }

    /// In place.
    fn block(&mut self, block: &'a Block, stream: &'a Buffer, stage: usize, len: usize) {
        let (vocoder, work, groups) = (self.vocoder, self.work, GROUPS[stage]);
        for (i, SnakeConv { layer, params, dilation }) in block.0.iter().enumerate() {
            let residual = i % 2 == 1;
            let (from, to) = if residual { (&work.middle, stream) } else { (stream, &work.middle) };
            self.steps.push(Dispatch {
                kernel: &vocoder.kernels.snake,
                bindings: vec![
                    AllStorage(from),
                    AllStorage(params),
                    AllStorage(&vocoder.identity),
                    AllStorage(&work.activated),
                ],
                push: shape(len, groups),
                workgroups: [stride(len).div_ceil(WORKGROUP) as u32, groups as u32, 1],
                products: 0,
            });
            self.steps.push(Dispatch {
                kernel: vocoder.kernels.snake_conv(stage, layer.taps),
                bindings: vec![
                    AllTexels(&work.activated),
                    Texels(&layer.weights),
                    AllStorage(to),
                    AllStorage(params),
                    AllStorage(&work.moments),
                ],
                push: Push {
                    dilation: *dilation as i32,
                    pad: ((layer.taps - 1) * dilation / 2) as i32,
                    flag: residual.into(),
                    ..shape(len, groups)
                },
                workgroups: [len.div_ceil(GROUP_STEPS) as u32, groups as u32, 1],
                products: layer.taps * layer.inputs,
            });
        }
    }

    fn copy(&mut self, from: &'a Buffer, to: &'a Buffer, groups: usize, len: usize) {
        // The average of a signal with itself, and a leaky ReLU that does nothing.
        self.average(&self.vocoder.kernels.average, [from; 3], to, groups, len, 1.0);
    }

    fn average(
        &mut self,
        kernel: &'a Kernel,
        [a, b, c]: [&'a Buffer; 3],
        to: &'a Buffer,
        groups: usize,
        len: usize,
        slope: f32,
    ) {
        self.steps.push(Dispatch {
            kernel,
            bindings: vec![AllStorage(a), AllStorage(b), AllStorage(c), AllStorage(to)],
            push: Push { slope, ..shape(len, groups) },
            workgroups: [stride(len).div_ceil(WORKGROUP) as u32, groups as u32, 1],
            products: 0,
        });
    }

    fn conv(&mut self, conv: &'a Conv, from: &'a Buffer, to: &'a Buffer, len: usize) {
        self.steps.push(Dispatch {
            kernel: &self.vocoder.kernels.conv,
            bindings: vec![AllStorage(from), AllStorage(&conv.weights), AllStorage(&conv.bias), AllStorage(to)],
            push: Push {
                inputs: conv.inputs as i32,
                input_stride: stride(len) as i32,
                taps: conv.taps as i32,
                pad: (conv.taps / 2) as i32,
                ..shape(len, conv.outputs)
            },
            workgroups: [len.div_ceil(GROUP_STEPS) as u32, conv.outputs as u32, 1],
            products: conv.inputs * conv.taps,
        });
    }
}

#[cfg(test)]
mod tests;
