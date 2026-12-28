//! The spectrogram on the GPU: the same encoder and decoder as on the CPU, as one long list of steps.
use super::super::attention::{Relative, WIDTH as ATTENTION};
use super::super::decoder::{Block, Decoder, Method, FRAMES, WIDTH};
use super::super::encoder::{embedding_scale, Encoder, LAYERS};
use super::super::layers::{Layer, Norm, Transformer};
use super::super::voice::{Voice, BANDS};
use super::kernels::{
    attend, causal, copy, halve, linear, linear_add, norm, read, write, Active, AttentionRoom, Axis, Device, Distances,
    GpuLayer, GpuNorm, Heads, Kernels, NormKind, Place, Stretch,
};
use super::{patience, ROOM};
use crate::accel::vulkan::device::{Buffer, Dispatch, Placement};
use crate::check;
use crate::error::Result;
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// Groups of four channels.
const WIDE: usize = ATTENTION / 4;
const NARROW: usize = WIDTH / 4;
const MEL: usize = BANDS / 4;
/// Working memory for more frames than this is given back when a piece needs less than half of it.
const LARGE: usize = 900;

pub struct GpuDecoder {
    embed: [(GpuLayer, GpuNorm); 2],
    ahead: [GpuLayer; 2],
    layers: Vec<(GpuTransformer, Distances)>,
    double: GpuLayer,
    norm: GpuNorm,
    encoded: GpuLayer,
    blocks: Vec<GpuBlock>,
    down: GpuLayer,
    up: GpuLayer,
    end: (GpuLayer, GpuNorm),
    /// The last layer, times how far a step goes: for the methods with two steps and for the fast one.
    project: [GpuLayer; 2],
    work: Option<Work>,
}

struct GpuTransformer {
    norm: GpuNorm,
    projections: GpuLayer,
    out: GpuLayer,
    inner_norm: GpuNorm,
    inner: GpuLayer,
    inner_out: GpuLayer,
}

struct GpuBlock {
    layers: [(GpuLayer, GpuNorm); 2],
    skip: GpuLayer,
    times: [Buffer; 3],
    transformers: Vec<GpuTransformer>,
}

/// As [`Clip`](super::super::decoder::Clip), in the order in which the layers ask for it.
pub struct GpuClip {
    pub method: Method,
    tokens: usize,
    /// Keys, then values.
    attention: Vec<Buffer>,
    /// The last inputs of convolutions.
    tails: Vec<Buffer>,
}

/// Working memory for pieces of up to `frames`, whose attention sees up to `keys`. Both are multiples of four.
struct Work {
    frames: usize,
    keys: usize,
    tokens: Buffer,
    /// See [`Decoder::input`].
    input: Buffer,
    /// The spectrogram on its way from noise.
    state: Buffer,
    /// What the last step adds to it.
    last: Buffer,
    /// What goes from layer to layer, in singles, and what a convolution made of it.
    x: Buffer,
    y: Buffer,
    /// The input of a convolution.
    halves: Buffer,
    /// What goes from one convolution of a block to the next.
    between: Buffer,
    skip: Buffer,
    normed: Buffer,
    projected: Buffer,
    attention: AttentionRoom,
    inner: Buffer,
}

/// What becomes of the clip. As [`Past`](super::super::layers::Past).
#[derive(Clone, Copy)]
enum Past<'a> {
    None,
    Keep(&'a GpuClip),
    Follow(&'a GpuClip),
}

struct Recorder<'a> {
    kernels: &'a Kernels,
    network: &'a GpuDecoder,
    work: &'a Work,
    past: Past<'a>,
    /// Of the input.
    tokens: usize,
    steps: Vec<Dispatch<'a>>,
    /// How many attentions and convolutions there have been.
    attentions: usize,
    tails: usize,
}

impl GpuLayer {
    fn of(device: &Device, layer: &Layer) -> Result<Self> {
        Self::new(device, &layer.plain_weights(), layer.bias(), layer.shape())
    }

    /// The layer's result, times `scale`.
    fn scaled(device: &Device, layer: &Layer, scale: f32) -> Result<Self> {
        let times = |values: &[f32]| values.iter().map(|x| x * scale).collect::<Vec<_>>();
        Self::new(device, &times(&layer.plain_weights()), layer.bias().map(times).as_deref(), layer.shape())
    }
}

impl GpuNorm {
    /// The normalisation's result, times `scale`.
    fn of(device: &Device, norm: &Norm, scale: f32) -> Result<Self> {
        let (gain, bias, least) = norm.parts();
        let times = |values: &[f32]| values.iter().map(|x| x * scale).collect::<Vec<_>>();
        Self::new(device, &times(gain), &times(bias), least)
    }
}

impl GpuTransformer {
    fn new(device: &Device, own: &Transformer) -> Result<Self> {
        Ok(Self {
            norm: GpuNorm::of(device, &own.norm, 1.0)?,
            projections: GpuLayer::of(device, &own.projections)?,
            out: GpuLayer::of(device, &own.out)?,
            inner_norm: GpuNorm::of(device, &own.inner_norm, 1.0)?,
            inner: GpuLayer::of(device, &own.inner)?,
            inner_out: GpuLayer::of(device, &own.inner_out)?,
        })
    }

    fn bytes(&self) -> usize {
        let layers = [&self.projections, &self.out, &self.inner, &self.inner_out].map(GpuLayer::bytes);
        layers.iter().sum::<usize>() + self.norm.bytes() + self.inner_norm.bytes()
    }
}

impl GpuBlock {
    fn new(device: &Device, own: &Block) -> Result<Self> {
        let layer = |i: usize| -> Result<_> {
            let (layer, norm) = &own.layers[i];
            Ok((GpuLayer::of(device, layer)?, GpuNorm::of(device, norm, 1.0)?))
        };
        let time = |i: usize| device.channels(&own.times[i]);
        Ok(Self {
            layers: [layer(0)?, layer(1)?],
            skip: GpuLayer::of(device, &own.skip)?,
            times: [time(0)?, time(1)?, time(2)?],
            transformers: own.transformers.iter().map(|own| GpuTransformer::new(device, own)).collect::<Result<_>>()?,
        })
    }

    fn bytes(&self) -> usize {
        self.layers.iter().map(|(layer, norm)| layer.bytes() + norm.bytes()).sum::<usize>()
            + self.skip.bytes()
            + self.times.iter().map(Buffer::size).sum::<usize>()
            + self.transformers.iter().map(GpuTransformer::bytes).sum::<usize>()
    }
}

impl GpuClip {
    pub fn bytes(&self) -> usize {
        self.attention.iter().chain(&self.tails).map(Buffer::size).sum()
    }
}

impl Work {
    fn new(device: &Device, frames: usize, keys: usize) -> Result<Self> {
        let gpu = &device.gpu;
        let singles = |groups: usize| device.singles(groups, frames);
        let halves = |groups: usize| device.halves(groups, frames);
        let written = |groups: usize| gpu.buffer(8 * groups * frames, Placement::Upload, true);
        let read = |groups: usize| gpu.buffer(16 * groups * frames, Placement::Readback, false);
        Ok(Self {
            frames,
            keys,
            tokens: written(WIDE)?,
            input: written(4 * MEL)?,
            state: read(MEL)?,
            last: read(MEL)?,
            x: singles(WIDE)?,
            y: singles(WIDE)?,
            halves: halves(WIDE)?,
            between: halves(NARROW)?,
            skip: halves(NARROW)?,
            normed: halves(WIDE)?,
            projected: halves(3 * WIDE)?,
            attention: AttentionRoom::new(device, frames, keys)?,
            inner: halves(4 * WIDE)?,
        })
    }

    fn bytes(&self) -> usize {
        let front = [&self.tokens, &self.input, &self.state, &self.last, &self.x, &self.y];
        let rest = [&self.halves, &self.between, &self.skip, &self.normed, &self.projected, &self.inner];
        front.iter().chain(&rest).map(|buffer| buffer.size()).sum::<usize>() + self.attention.bytes()
    }
}

impl GpuDecoder {
    pub fn new(device: &Device, rt: &mut Runtime, own: &Decoder) -> Result<Self> {
        let encoder: &Encoder = &own.encoder;
        let embed = |i: usize| -> Result<_> {
            let (layer, norm) = &encoder.embed[i];
            Ok((GpuLayer::of(device, layer)?, GpuNorm::of(device, norm, embedding_scale())?))
        };
        // Those of the CPU take 40 MB, and nothing else needs them.
        let tables = encoder.distances(rt, (ROOM / FRAMES).next_multiple_of(4) + 4);
        let mut layers = Vec::new();
        for (i, ((transformer, heads), table)) in encoder.layers.iter().zip(&tables.tables).enumerate() {
            let reach = if i < LAYERS[0] { tables.reach } else { FRAMES * tables.reach };
            let relative = Relative { distances: table, reach, biases: [&heads.biases[0], &heads.biases[1]] };
            layers.push((GpuTransformer::new(device, transformer)?, Distances::new(device, rt, &relative)?));
        }
        drop(tables);
        let blocks = [&own.first].into_iter().chain(&own.middle).chain([&own.last]);
        let project = |method: Method| GpuLayer::scaled(device, &own.project, method.steps().1);
        Ok(Self {
            embed: [embed(0)?, embed(1)?],
            ahead: [GpuLayer::of(device, &encoder.ahead[0])?, GpuLayer::of(device, &encoder.ahead[1])?],
            layers,
            double: GpuLayer::of(device, &encoder.double)?,
            norm: GpuNorm::of(device, &encoder.norm, 1.0)?,
            encoded: GpuLayer::of(device, &encoder.project)?,
            blocks: blocks.map(|own| GpuBlock::new(device, own)).collect::<Result<_>>()?,
            down: GpuLayer::of(device, &own.down)?,
            up: GpuLayer::of(device, &own.up)?,
            end: (GpuLayer::of(device, &own.end.0)?, GpuNorm::of(device, &own.end.1, 1.0)?),
            project: [project(Method::Original)?, project(Method::Fast)?],
            work: None,
        })
    }

    /// Weights and tables.
    pub fn weight_bytes(&self) -> usize {
        let layers = self.ahead.iter().chain([&self.double, &self.encoded, &self.down, &self.up]).chain(&self.project);
        let pairs = self.embed.iter().chain([&self.end]);
        layers.map(GpuLayer::bytes).sum::<usize>()
            + pairs.map(|(layer, norm)| layer.bytes() + norm.bytes()).sum::<usize>()
            + self.norm.bytes()
            + self.layers.iter().map(|(own, distances)| own.bytes() + distances.bytes()).sum::<usize>()
            + self.blocks.iter().map(GpuBlock::bytes).sum::<usize>()
    }

    pub fn work_bytes(&self) -> usize {
        self.work.as_ref().map_or(0, Work::bytes)
    }

    /// Gives back the working memory.
    pub fn trim(&mut self) {
        self.work = None;
    }

    /// Gets working memory for so many frames, whose attention sees so many: the clip's too, if that is kept.
    pub fn make_room(&mut self, device: &Device, frames: usize, keys: usize) -> Result<()> {
        check!(keys <= ROOM, "{keys} frames are too many for the GPU");
        let [frames, needed] = [frames, keys].map(|count| count.next_multiple_of(4));
        let (has, keys) = self.work.as_ref().map_or((0, 0), |work| (work.frames, work.keys));
        if has < frames || keys < needed || (keys > LARGE && frames < has / 2) {
            // The old goes first.
            self.work = None;
            self.work = Some(Work::new(device, frames, needed)?);
        }
        Ok(())
    }

    /// Computes what all pieces with this voice have in common, for this method. `noise` begins with the clip's.
    pub fn clip(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Decoder,
        voice: &Voice,
        method: Method,
        noise: &Tensor,
    ) -> Result<GpuClip> {
        let tokens = voice.kept();
        // Twice as many steps after the encoder's first layers.
        let steps = |i: usize| if i < LAYERS[0] { tokens } else { FRAMES * tokens };
        let times = method.steps().0.len();
        let in_blocks = self.blocks.iter().map(|block| block.transformers.len()).sum::<usize>();
        let attentions = self.layers.len() + times * in_blocks;
        let tails = self.convolutions(times).into_iter().map(|layer| device.halves(layer.inputs, layer.taps - 1));
        let clip = GpuClip {
            method,
            tokens,
            attention: (0..attentions).map(|i| device.halves(2 * WIDE, steps(i))).collect::<Result<_>>()?,
            tails: tails.collect::<Result<_>>()?,
        };
        self.compute(rt, device, own, voice, &voice.clip, 0, Past::Keep(&clip), method, noise)?;
        Ok(clip)
    }

    /// As [`Decoder::run`].
    #[expect(clippy::too_many_arguments, reason = "those of the CPU's, and the GPU")]
    pub fn run(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Decoder,
        voice: &Voice,
        clip: Option<&GpuClip>,
        tokens: &[u32],
        method: Method,
        noise: &Tensor,
    ) -> Result<Tensor> {
        let (past, before) = match clip.filter(|clip| method.prepares() && clip.method == method) {
            Some(clip) => (Past::Follow(clip), clip.tokens),
            None => (Past::None, 0),
        };
        check!(before == 0 || before == voice.kept(), "the clip on the GPU is not this voice's");
        let tokens = [&voice.clip[before..], tokens].concat();
        let all = self.compute(rt, device, own, voice, &tokens, before, past, method, noise)?;
        let start = FRAMES * (voice.clip.len() - before);
        Ok(Tensor::from_rows(&rt.scratch, BANDS, all.len() - start, |c, row| row.copy_from_slice(&all.row(c)[start..])))
    }

    /// The convolutions that look back, in the order in which [`Recorder`] goes through them: the encoder's, and then the
    /// decoder's as many `times` as there are steps.
    fn convolutions(&self, times: usize) -> Vec<&GpuLayer> {
        let mut decoder = Vec::new();
        for (i, block) in self.blocks.iter().enumerate() {
            decoder.extend(block.layers.iter().map(|(layer, _)| layer));
            if i == 0 {
                decoder.push(&self.down);
            }
        }
        decoder.extend([&self.up, &self.end.0]);
        [&self.ahead[1], &self.double].into_iter().chain(decoder.repeat(times)).collect()
    }

    /// The spectrogram of `tokens`, which follow the first `before` of the clip.
    #[expect(clippy::too_many_arguments, reason = "all that a piece depends on")]
    fn compute(
        &mut self,
        rt: &mut Runtime,
        device: &Device,
        own: &Decoder,
        voice: &Voice,
        tokens: &[u32],
        before: usize,
        past: Past,
        method: Method,
        noise: &Tensor,
    ) -> Result<Tensor> {
        let len = FRAMES * tokens.len();
        self.make_room(device, len, FRAMES * before + len)?;
        let mut work = self.work.take().expect("made just before");
        let (slow, fast) = (Axis::new(tokens.len()), Axis::new(len));
        write(rt, &own.encoder.vectors(rt, tokens), &mut work.tokens, 0, slow.stride);
        let input = own.input(rt, voice, None, len, FRAMES * before, noise);
        write(rt, &input, &mut work.input, 0, fast.stride);
        for (group, state) in work.state.singles_mut().chunks_exact_mut(4 * fast.stride).take(MEL).enumerate() {
            for (t, four) in state.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *four = std::array::from_fn(|c| input.row(4 * group + c).get(t).copied().unwrap_or(0.0));
            }
        }
        drop(input);
        // The noise lies in what the steps add to, and would pass for a result. So the last one goes elsewhere.
        work.last.invalidate(4 * MEL * fast.stride);

        let mut recorder = Recorder {
            kernels: &device.kernels,
            network: self,
            work: &work,
            past,
            tokens: tokens.len(),
            steps: Vec::new(),
            attentions: 0,
            tails: 0,
        };
        recorder.encoder();
        let times = method.steps().0;
        for time in times.clone() {
            recorder.decoder(time, &self.project[usize::from(method == Method::Fast)], time + 1 == times.end);
        }
        let done = device.run(&recorder.steps, patience(len));
        drop(recorder);
        let [mut mel, mut last] = [(); 2].map(|()| Tensor::new(&rt.scratch, BANDS, len));
        if done.is_ok() {
            read(rt, &mut work.state, 0, fast.stride, &mut mel);
            read(rt, &mut work.last, 0, fast.stride, &mut last);
        }
        self.work = Some(work);
        done?;
        mel.rows_mut().zip(last.rows()).for_each(|(x, last)| x.iter_mut().zip(last).for_each(|(x, last)| *x += last));
        check!(mel.rows().flatten().all(|x| x.is_finite()), "the GPU's spectrogram has numbers that are not finite");
        Ok(mel)
    }
}

impl<'a> Recorder<'a> {
    /// All of it, from singles to halves.
    fn halve(&mut self, x: &'a Buffer, y: &'a Buffer, groups: usize, axis: Axis, slope: f32) {
        let all = Stretch { groups, len: axis.len, padded: axis.stride, twice: false, slope };
        self.steps.push(halve(self.kernels, (x, axis.group(0)), (y, axis.group(0)), all));
    }

    /// `len` steps, from halves to halves.
    fn copy(&mut self, from: (&'a Buffer, Place), to: (&'a Buffer, Place), groups: usize, len: usize) {
        let all = Stretch { groups, len, padded: len, twice: false, slope: 1.0 };
        self.steps.push(copy(self.kernels, from, to, all));
    }

    /// Where the kept part of the clip ends on this axis.
    fn end(&self, clip: &GpuClip, axis: Axis) -> usize {
        clip.tokens * (axis.len / self.tokens)
    }

    /// `y = layer(x)`, or with `add` `y += layer(x)`, for a convolution that looks only back.
    fn causal(&mut self, x: &'a Buffer, layer: &'a GpuLayer, y: &'a Buffer, axis: Axis, add: bool) {
        let back = layer.taps - 1;
        let tail = match self.past {
            Past::None => None,
            Past::Keep(clip) => {
                let from = Place { step: self.end(clip, axis) - back, ..axis.group(0) };
                let to = Place { step: 0, group: 0, stride: back };
                self.copy((x, from), (&clip.tails[self.tails], to), layer.inputs, back);
                None
            }
            Past::Follow(clip) => Some(&clip.tails[self.tails]),
        };
        self.tails += 1;
        self.steps.push(causal(self.kernels, x, layer, tail, y, axis, back, add));
    }

    /// On [`Work::x`].
    fn transformer(&mut self, own: &'a GpuTransformer, distances: Option<&'a Distances>, axis: Axis) {
        let (k, w) = (self.kernels, self.work);
        self.steps.push(norm(k, &w.x, &own.norm, NormKind::Halves, None, &w.normed, axis));
        self.steps.push(linear(k, &w.normed, &own.projections, Active::None, &w.projected, axis));
        let (stored, heads) = match self.past {
            Past::None => (&w.projected, Heads { clip: 0, keys: axis.len }),
            Past::Keep(clip) => {
                let end = self.end(clip, axis);
                let stored = &clip.attention[self.attentions];
                let to = Place { step: 0, group: 0, stride: end };
                self.copy((&w.projected, axis.group(WIDE)), (stored, to), 2 * WIDE, end);
                // The clip must not depend on what follows.
                (&w.projected, Heads { clip: 0, keys: end })
            }
            Past::Follow(clip) => {
                let end = self.end(clip, axis);
                (&clip.attention[self.attentions], Heads { clip: end, keys: end + axis.len })
            }
        };
        self.attentions += 1;
        self.steps.extend(attend(k, &w.projected, stored, distances, &w.attention, axis, heads));
        self.steps.push(linear_add(k, &w.attention.context, &own.out, &w.x, axis, true));
        self.steps.push(norm(k, &w.x, &own.inner_norm, NormKind::Halves, None, &w.normed, axis));
        let active = if distances.is_some() { Active::Silu } else { Active::Gelu };
        self.steps.push(linear(k, &w.normed, &own.inner, active, &w.inner, axis));
        self.steps.push(linear_add(k, &w.inner, &own.inner_out, &w.x, axis, true));
    }

    /// From [`Work::tokens`] into the second part of [`Work::input`].
    fn encoder(&mut self) {
        let (k, w, network) = (self.kernels, self.work, self.network);
        let (slow, fast) = (Axis::new(self.tokens), Axis::new(FRAMES * self.tokens));
        let [first, second] = &network.embed;
        self.steps.push(linear_add(k, &w.tokens, &first.0, &w.y, slow, false));
        self.steps.push(norm(k, &w.y, &first.1, NormKind::Singles, None, &w.x, slow));
        self.halve(&w.x, &w.halves, WIDE, slow, 1.0);
        // This one looks ahead instead of back.
        self.steps.push(causal(k, &w.halves, &network.ahead[0], None, &w.y, slow, 0, false));
        self.halve(&w.y, &w.halves, WIDE, slow, 0.01);
        self.causal(&w.halves, &network.ahead[1], &w.x, slow, true);
        let (before, after) = network.layers.split_at(LAYERS[0]);
        before.iter().for_each(|(own, distances)| self.transformer(own, Some(distances), slow));
        let twice = Stretch { groups: WIDE, len: fast.len, padded: fast.stride, twice: true, slope: 1.0 };
        self.steps.push(halve(k, (&w.x, slow.group(0)), (&w.halves, fast.group(0)), twice));
        self.causal(&w.halves, &network.double, &w.y, fast, false);
        self.halve(&w.y, &w.halves, WIDE, fast, 1.0);
        self.steps.push(linear_add(k, &w.halves, &second.0, &w.y, fast, false));
        self.steps.push(norm(k, &w.y, &second.1, NormKind::Singles, None, &w.x, fast));
        after.iter().for_each(|(own, distances)| self.transformer(own, Some(distances), fast));
        self.steps.push(norm(k, &w.x, &network.norm, NormKind::Halves, None, &w.normed, fast));
        self.steps.push(linear(k, &w.normed, &network.encoded, Active::None, &w.between, fast));
        self.copy((&w.between, fast.group(0)), (&w.input, fast.group(MEL)), MEL, fast.stride);
    }

    /// The result is in [`Work::x`].
    fn block(&mut self, own: &'a GpuBlock, input: &'a Buffer, time: usize, axis: Axis) {
        let (k, w) = (self.kernels, self.work);
        let [first, second] = &own.layers;
        self.causal(input, &first.0, &w.y, axis, false);
        self.steps.push(norm(k, &w.y, &first.1, NormKind::MishHalves, Some(&own.times[time]), &w.between, axis));
        self.causal(&w.between, &second.0, &w.y, axis, false);
        self.steps.push(norm(k, &w.y, &second.1, NormKind::MishSingles, None, &w.x, axis));
        self.steps.push(linear_add(k, input, &own.skip, &w.x, axis, true));
        own.transformers.iter().for_each(|own| self.transformer(own, None, axis));
    }

    /// One step from noise to speech. `project` ends it.
    fn decoder(&mut self, time: usize, project: &'a GpuLayer, is_last: bool) {
        let (k, w, network) = (self.kernels, self.work, self.network);
        let axis = Axis::new(FRAMES * self.tokens);
        self.halve(&w.state, &w.input, MEL, axis, 1.0);
        let last = network.blocks.len() - 1;
        for (i, own) in network.blocks.iter().enumerate() {
            if i == last {
                // Joined with what the first block made.
                self.copy((&w.skip, axis.group(0)), (&w.halves, axis.group(NARROW)), NARROW, axis.stride);
            }
            self.block(own, if i == 0 { &w.input } else { &w.halves }, time, axis);
            if i == 0 {
                self.halve(&w.x, &w.skip, NARROW, axis, 1.0);
                self.causal(&w.skip, &network.down, &w.x, axis, false);
            }
            self.halve(&w.x, &w.halves, NARROW, axis, 1.0);
        }
        self.causal(&w.halves, &network.up, &w.y, axis, false);
        self.halve(&w.y, &w.halves, NARROW, axis, 1.0);
        self.causal(&w.halves, &network.end.0, &w.y, axis, false);
        self.steps.push(norm(k, &w.y, &network.end.1, NormKind::MishHalves, None, &w.between, axis));
        let to = if is_last { &w.last } else { &w.state };
        self.steps.push(linear_add(k, &w.between, project, to, axis, !is_last));
    }
}

#[cfg(test)]
mod tests;
