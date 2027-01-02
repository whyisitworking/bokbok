//! The vocoder on the GPU. Its steps are those of Bokbok's other models, see `vocoder.metal`: tensors have halos of zeros
//! wherever something is convolved. A long piece goes through in windows, so that memory does not grow with it.
use super::super::layers::Layer;
use super::super::sound::Source;
use super::super::vocoder::{self, Vocoder, BINS, DILATIONS, LOOP};
use super::super::voice::BANDS;
use super::kernels::{conv, read, write, write_rows, Device, GpuLayer, Kernels, HALO, TILE};
use crate::accel::metal::device::{Buffer, Dispatch, Grid, Kernel, Push};
use crate::check;
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
#[cfg(test)]
use crate::weights::Weights;
use std::ops::Range;

/// Frames that go through at once, at most.
const WINDOW: usize = 300;
/// Frames that are computed twice on each side of a window's own. The convolutions see 13 frames far.
const EDGE: usize = 16;
/// Channels of the spectrogram's features and of each stage.
const FEATURES: usize = 512;
const CHANNELS: [usize; 3] = [256, 128, 64];
/// Before each upsampling, and before the last convolution.
const SLOPE: f32 = 0.1;
const LAST_SLOPE: f32 = 0.01;
/// An upsampling computes whole tiles of its input, and so up to this many steps too many.
const SPARE: usize = 8 * TILE;

/// A transposed convolution, as one ordinary convolution for each output between two inputs.
struct Upsample {
    phases: Vec<GpuLayer>,
    /// Outputs left out at the start.
    cut: usize,
}

struct SnakeConv {
    layer: GpuLayer,
    /// The bias, which is not used from here, then the Snake function's parameter.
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
    /// In halves, before a convolution.
    activated: Buffer,
    spectrum: Buffer,
}

/// Frames that are computed together.
struct Window {
    own: Range<usize>,
    /// With those that are computed twice.
    all: Range<usize>,
}

pub struct GpuVocoder {
    first: GpuLayer,
    stages: Vec<Stage>,
    last: GpuLayer,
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

fn windows(frames: usize) -> Vec<Window> {
    let count = if frames <= WINDOW { 1 } else { frames.div_ceil(WINDOW - 2 * EDGE) };
    let cut = |i: usize| i * frames / count;
    let window = |i: usize| {
        let own = cut(i)..cut(i + 1);
        Window { all: own.start.saturating_sub(EDGE)..(own.end + EDGE).min(frames), own }
    };
    (0..count).map(window).collect()
}

fn layer(device: &Device, layer: &Layer) -> Result<GpuLayer> {
    GpuLayer::new(device, &layer.plain_weights(), layer.bias(), layer.shape())
}

impl Upsample {
    fn new(device: &Device, stage: &vocoder::Stage) -> Result<Self> {
        let phase = |phase: &Layer| GpuLayer::new(device, &phase.plain_weights(), Some(&stage.bias), phase.shape());
        Ok(Self { phases: stage.phases.iter().map(phase).collect::<Result<_>>()?, cut: stage.cut })
    }

    fn bytes(&self) -> usize {
        self.phases.iter().map(GpuLayer::bytes).sum()
    }
}

impl Block {
    fn new(device: &Device, block: &vocoder::Block) -> Result<Self> {
        let rounds = block.0.iter().zip(DILATIONS).flat_map(|([first, second], d)| [(first, d), (second, 1)]);
        let layers = rounds.map(|(active, dilation)| {
            let conv = &active.conv;
            let bias = conv.bias().ok_or_else(|| Error::new("a convolution without a bias"))?;
            let params = device.channels(&[bias, &active.alpha[..]].concat())?;
            Ok(SnakeConv { layer: layer(device, conv)?, params, dilation })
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
        let most = |sizes: &[(usize, usize)]| sizes.iter().map(|(channels, len)| channels * len).max().unwrap_or(0);
        let size = |channels: usize, len: usize| (channels, len + 2 * HALO + SPARE);
        let stages = most(&[0, 1, 2].map(|i| size(CHANNELS[i], steps(i, frames))));
        // The inputs of the three upsamplings.
        let before = [(FEATURES, frames), (CHANNELS[0], steps(0, frames)), (CHANNELS[1], steps(1, frames))];
        let before = most(&before.map(|(channels, len)| size(channels, len)));
        let stream = || device.gpu.buffer(4 * stages);
        Ok(Self {
            frames,
            mel: device.singles(BANDS, frames)?,
            features: device.singles(FEATURES, frames)?,
            activated_features: device.gpu.buffer(2 * before)?,
            steering: None,
            streams: [stream()?, stream()?, stream()?],
            middle: stream()?,
            activated: device.gpu.buffer(2 * stages)?,
            spectrum: device.singles(2 * BINS, steps(2, frames))?,
        })
    }

    fn make_steering(&mut self, device: &Device) -> Result<()> {
        if self.steering.is_none() {
            let buffer = |i: usize| device.singles(CHANNELS[i], steps(i, self.frames));
            self.steering = Some([buffer(0)?, buffer(1)?, buffer(2)?]);
        }
        Ok(())
    }

    fn write_steering(&mut self, rt: &mut Runtime, device: &Device, steering: &[Tensor; 3]) -> Result<()> {
        self.make_steering(device)?;
        for (x, buffer) in steering.iter().zip(self.steering.iter_mut().flatten()) {
            write(rt, x, buffer);
        }
        Ok(())
    }

    fn bytes(&self) -> usize {
        let single = [&self.mel, &self.features, &self.activated_features, &self.middle, &self.activated];
        let all = single.into_iter().chain([&self.spectrum]).chain(&self.streams);
        all.chain(self.steering.iter().flatten()).map(Buffer::size).sum()
    }
}

impl GpuVocoder {
    pub fn new(device: &Device, rt: &mut Runtime, own: &Vocoder) -> Result<Self> {
        let is_known = own.stages.len() == CHANNELS.len()
            && own.stages.iter().zip(CHANNELS).all(|(stage, channels)| stage.bias.len() == channels);
        check!(is_known, "no kernels for this vocoder");
        let empty = |i: usize| device.bare_halves(CHANNELS[i], LOOP * rate(i));
        let mut new = Self {
            first: layer(device, &own.first)?,
            stages: own.stages.iter().map(|stage| Stage::new(device, stage)).collect::<Result<_>>()?,
            last: layer(device, &own.last)?,
            identity: device.channels(&[[1.0; 4], [0.0; 4]].concat().repeat(CHANNELS[0] / 4))?,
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
            write_rows(rt, &round, self.noise[i].halves_mut());
        }
        Ok(())
    }

    /// Each stage's excitation block, for a whole piece at once.
    fn excitation_blocks(&self, rt: &mut Runtime, device: &Device, steering: &[Tensor; 3]) -> Result<[Tensor; 3]> {
        let frames = steering[0].len() / rate(0);
        let mut work = Work::new(device, frames)?;
        work.write_steering(rt, device, steering)?;
        self.each_stream(rt, device, &mut work, frames, |recorder, stage, len| recorder.excitation(stage, len))
    }

    /// The stored noise from frame `start` on, as the stages add it.
    #[cfg(test)]
    fn stored(&self, rt: &mut Runtime, device: &Device, start: usize, frames: usize) -> Result<[Tensor; 3]> {
        let mut work = Work::new(device, frames)?;
        self.each_stream(rt, device, &mut work, frames, |recorder, stage, len| recorder.repeat(stage, len, start))
    }

    /// The first stream of each stage after what `record` lists.
    fn each_stream(
        &self,
        rt: &mut Runtime,
        device: &Device,
        work: &mut Work,
        frames: usize,
        record: impl Fn(&mut Recorder, usize, usize),
    ) -> Result<[Tensor; 3]> {
        let mut read = |i: usize| -> Result<Tensor> {
            let len = steps(i, frames);
            let mut recorder = Recorder { vocoder: self, kernels: &device.kernels, work, steps: Vec::new() };
            record(&mut recorder, i, len);
            device.run(&recorder.steps, device.patience(frames))?;
            drop(recorder);
            let mut stream = Tensor::new(&rt.scratch, CHANNELS[i], len);
            read(rt, &mut work.streams[0], &mut stream);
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
            let (from, to) = (rate(2) * (window.own.start - window.all.start), rate(2) * window.own.start);
            let count = rate(2) * window.own.len() + usize::from(window.own.end == mel.len());
            let (values, channels) = (work.spectrum.singles(), self.last.shape.outputs);
            rt.pool.for_each_row(&mut spectrum, |c, row| {
                let values = values[(HALO + from) * channels + c..].iter().step_by(channels);
                row[to..][..count].iter_mut().zip(values).for_each(|(x, value)| *x = *value);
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
        // A GPU that hangs gives no access to its memory.
        device.gpu.wait()?;
        let part = |c: usize, row: &mut [f32]| row.copy_from_slice(&mel.row(c)[window.all.clone()]);
        write(rt, &Tensor::from_rows(&rt.scratch, BANDS, frames, part), &mut work.mel);
        let start = match source {
            Source::Stored(start) => Some(start + window.all.start),
            Source::Fresh(excitation) => {
                let steering = own.steering(rt, excitation, window.all.clone());
                work.write_steering(rt, device, &steering)?;
                None
            }
        };
        let mut recorder = Recorder { vocoder: self, kernels: &device.kernels, work: &work, steps: Vec::new() };
        recorder.all(frames, start);
        let submitted = device.submit(&recorder.steps, device.patience(frames));
        drop(recorder);
        self.work = Some(work);
        submitted
    }
}

/// Lists the steps of a window.
struct Recorder<'a> {
    vocoder: &'a GpuVocoder,
    kernels: &'a Kernels,
    work: &'a Work,
    steps: Vec<Vec<Dispatch<'a>>>,
}

fn push(len: usize) -> Push {
    Push { len: len as i32, stride: 1, dilation: 1, ..Push::default() }
}

impl<'a> Recorder<'a> {
    /// `start` is where in the stored noise the window begins. Without it, [`Work::steering`] is used.
    fn all(&mut self, frames: usize, start: Option<usize>) {
        let (vocoder, work) = (self.vocoder, self.work);
        self.conv(&vocoder.first, &work.mel, &work.features, frames, 1, false);
        let [a, b, c] = &work.streams;
        for (i, stage) in vocoder.stages.iter().enumerate() {
            let len = steps(i, frames);
            let (from, channels, from_len) = if i == 0 {
                ([&work.features; 3], FEATURES, frames)
            } else {
                ([a, b, c], CHANNELS[i - 1], steps(i - 1, frames))
            };
            self.average(&self.kernels.average, from, &work.activated_features, channels, from_len, SLOPE);
            match start {
                Some(start) => self.repeat(i, len, start),
                None => self.excitation(i, len),
            }
            self.upsample(&stage.upsample, from_len, CHANNELS[i], len, i == 2);
            self.signal(&self.kernels.duplicate, vec![a, c], CHANNELS[i], push(len));
            for (block, stream) in stage.blocks.iter().zip(&work.streams) {
                self.block(block, stream, i, len);
            }
        }
        let len = steps(2, frames);
        self.average(&self.kernels.average_singles, [a, b, c], &work.middle, CHANNELS[2], len, LAST_SLOPE);
        self.conv(&vocoder.last, &work.middle, &work.spectrum, len, 1, false);
    }

    /// The excitation block of a stage, from [`Work::steering`] to the first stream.
    fn excitation(&mut self, stage: usize, len: usize) {
        let (work, kernels) = (self.work, self.kernels);
        let steering = work.steering.as_ref().expect("written just before");
        self.signal(&kernels.duplicate, vec![&steering[stage], &work.streams[0]], CHANNELS[stage], push(len));
        self.block(&self.vocoder.stages[stage].excitation, &work.streams[0], stage, len);
    }

    /// The stored noise from frame `start` on, to the first stream.
    fn repeat(&mut self, stage: usize, len: usize, start: usize) {
        let (buffers, rate) = (vec![&self.vocoder.noise[stage], &self.work.streams[0]], rate(stage));
        let push = Push { groups: (LOOP * rate) as i32, start: (start % LOOP * rate) as i32, ..push(len) };
        self.signal(&self.kernels.repeat, buffers, CHANNELS[stage], push);
    }

    /// Adds the upsampled [`Work::activated_features`] to the first stream, and copies the sum to the second.
    fn upsample(&mut self, upsample: &'a Upsample, input_len: usize, channels: usize, len: usize, mirror: bool) {
        let (kernels, work, rate) = (self.kernels, self.work, upsample.phases.len());
        let phases = upsample.phases.iter().enumerate().map(|(r, phase)| {
            let back = phase.shape.taps - 1;
            // Step `q` of this phase is step `q * rate + r - cut` of the result.
            let shift = r as i32 - upsample.cut as i32;
            let push = Push { pad: back as i32, stride: rate as i32, shift, ..push(input_len) };
            conv(kernels, &work.activated_features, phase, &work.middle, input_len + back, push)
        });
        self.steps.push(phases.collect());
        let [a, b, _] = &work.streams;
        self.signal(&kernels.add, vec![&work.middle, a, b], channels, Push { flag: mirror.into(), ..push(len) });
    }

    /// In place.
    fn block(&mut self, block: &'a Block, stream: &'a Buffer, stage: usize, len: usize) {
        let (vocoder, work) = (self.vocoder, self.work);
        for (i, SnakeConv { layer, params, dilation }) in block.0.iter().enumerate() {
            let residual = i % 2 == 1;
            let (from, to) = if residual { (&work.middle, stream) } else { (stream, &work.middle) };
            self.with_halos(
                &self.kernels.snake,
                vec![from, params, &vocoder.identity, &work.activated],
                CHANNELS[stage],
                push(len),
            );
            self.conv(layer, &work.activated, to, len, *dilation, residual);
        }
    }

    fn average(
        &mut self,
        kernel: &'a Kernel,
        [a, b, c]: [&'a Buffer; 3],
        to: &'a Buffer,
        channels: usize,
        len: usize,
        slope: f32,
    ) {
        self.with_halos(kernel, vec![a, b, c, to], channels, Push { scale: slope, ..push(len) });
    }

    /// One that leaves the length as it is.
    fn conv(&mut self, layer: &'a GpuLayer, from: &'a Buffer, to: &'a Buffer, len: usize, dilation: usize, add: bool) {
        let pad = ((layer.shape.taps - 1) / 2 * dilation) as i32;
        let push = Push { dilation: dilation as i32, pad, flag: add.into(), ..push(len) };
        self.steps.push(vec![conv(self.kernels, from, layer, to, len, push)]);
    }

    /// With the halos of the result, which become zeros.
    fn with_halos(&mut self, kernel: &'a Kernel, buffers: Vec<&'a Buffer>, channels: usize, push: Push) {
        self.each(kernel, buffers, [channels / 4, push.len as usize + 2 * HALO], push);
    }

    fn signal(&mut self, kernel: &'a Kernel, buffers: Vec<&'a Buffer>, channels: usize, push: Push) {
        self.each(kernel, buffers, [channels / 4, push.len as usize], push);
    }

    fn each(&mut self, kernel: &'a Kernel, buffers: Vec<&'a Buffer>, grid: [usize; 2], push: Push) {
        let bindings = buffers.into_iter().map(|buffer| (buffer, 0)).collect();
        self.steps.push(vec![Dispatch { kernel, bindings, push, grid: Grid::Invocations(grid) }]);
    }
}

#[cfg(test)]
mod tests;
