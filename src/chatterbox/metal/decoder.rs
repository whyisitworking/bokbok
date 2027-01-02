//! The spectrogram on the GPU: the same encoder and decoder as on the CPU, as one long list of steps.
use super::super::attention::{Relative, WIDTH as ATTENTION};
use super::super::decoder::{Block, Decoder, Method, FRAMES, WIDTH};
use super::super::encoder::{embedding_scale, Encoder, LAYERS};
use super::super::layers::{Layer, Norm, Transformer};
use super::super::voice::{Voice, BANDS};
use super::kernels::{
    attend, causal, copy, front, halve, linear, linear_add, norm, read, write, write_halves, Active, AttentionRoom,
    Axis, Device, Distances, GpuLayer, GpuNorm, Heads, Kernels, NormKind, Place, Stretch, KEYS,
};
use super::ROOM;
use crate::accel::metal::device::{Buffer, Dispatch};
use crate::check;
use crate::error::Result;
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// The decoder's input: see [`Decoder::input`].
const INPUTS: usize = 4 * BANDS;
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
    /// Keys and values, `[time][2 * ATTENTION]`.
    attention: Vec<Buffer>,
    /// The last inputs of convolutions.
    tails: Vec<Buffer>,
}

/// Working memory for pieces of up to `frames`, whose attention sees up to `keys`. Both are multiples of [`KEYS`].
struct Work {
    frames: usize,
    keys: usize,
    tokens: Buffer,
    /// See [`Decoder::input`].
    input: Buffer,
    /// The spectrogram on its way from noise, in singles.
    state: Buffer,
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
    steps: Vec<Vec<Dispatch<'a>>>,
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
        let singles = |channels: usize| device.singles(channels, frames);
        let halves = |channels: usize| device.halves(channels, frames);
        Ok(Self {
            frames,
            keys,
            tokens: halves(ATTENTION)?,
            input: halves(INPUTS)?,
            state: singles(BANDS)?,
            x: singles(ATTENTION)?,
            y: singles(ATTENTION)?,
            halves: halves(ATTENTION)?,
            between: halves(WIDTH)?,
            skip: halves(WIDTH)?,
            normed: halves(ATTENTION)?,
            projected: halves(3 * ATTENTION)?,
            attention: AttentionRoom::new(device, frames, keys)?,
            inner: halves(4 * ATTENTION)?,
        })
    }

    fn bytes(&self) -> usize {
        let front = [&self.tokens, &self.input, &self.state, &self.x, &self.y];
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
        let tables = encoder.distances(rt, (ROOM / FRAMES).next_multiple_of(KEYS) + 2 * KEYS);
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
        let [frames, needed] = [frames, keys].map(|count| count.next_multiple_of(KEYS));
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
        let tails = self
            .convolutions(times)
            .into_iter()
            .map(|layer| device.bare_halves(layer.shape.inputs, layer.shape.taps - 1));
        // The attention reads whole tiles of them.
        let stored = |i: usize| device.bare_halves(2 * ATTENTION, steps(i).next_multiple_of(KEYS));
        let clip = GpuClip {
            method,
            tokens,
            attention: (0..attentions).map(stored).collect::<Result<_>>()?,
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
        // A GPU that hangs gives no access to its memory.
        device.gpu.wait()?;
        write_halves(rt, &own.encoder.vectors(rt, tokens), &mut work.tokens);
        let input = own.input(rt, voice, None, len, FRAMES * before, noise);
        write_halves(rt, &input, &mut work.input);
        let noise = Tensor::from_rows(&rt.scratch, BANDS, len, |c, row| row.copy_from_slice(input.row(c)));
        write(rt, &noise, &mut work.state);
        drop((input, noise));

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
        for time in times {
            recorder.decoder(time, &self.project[usize::from(method == Method::Fast)]);
        }
        let done = device.run(&recorder.steps, device.patience(len));
        drop(recorder);
        let mut mel = Tensor::new(&rt.scratch, BANDS, len);
        if done.is_ok() {
            read(rt, &mut work.state, &mut mel);
        }
        self.work = Some(work);
        done?;
        check!(mel.rows().flatten().all(|x| x.is_finite()), "the GPU's spectrogram has numbers that are not finite");
        Ok(mel)
    }
}

impl<'a> Recorder<'a> {
    /// A step of its own.
    fn then(&mut self, dispatch: Dispatch<'a>) {
        self.steps.push(vec![dispatch]);
    }

    /// At the same time as the step before.
    fn also(&mut self, dispatch: Dispatch<'a>) {
        self.steps.last_mut().expect("a step before").push(dispatch);
    }

    /// All of it, from singles to halves.
    fn halve(&mut self, x: &'a Buffer, y: &'a Buffer, channels: usize, axis: Axis, slope: f32) {
        let all = Stretch { channels, len: axis.len, padded: axis.stride, twice: false, slope };
        let place = Place::inside(0, 0, channels);
        self.then(halve(self.kernels, (x, place), (y, place), all));
    }

    /// `len` steps, from halves to halves.
    fn copy(&self, from: (&'a Buffer, Place), to: (&'a Buffer, Place), channels: usize, len: usize) -> Dispatch<'a> {
        copy(self.kernels, from, to, Stretch { channels, len, padded: len, twice: false, slope: 1.0 })
    }

    /// Where the kept part of the clip ends on this axis.
    fn end(&self, clip: &GpuClip, axis: Axis) -> usize {
        clip.tokens * (axis.len / self.tokens)
    }

    /// `y = layer(x)`, or with `add` `y += layer(x)`, for a convolution that looks only back. The step before must be the
    /// one that made `x`: what goes in front of it gets there at the same time.
    fn causal(&mut self, x: &'a Buffer, layer: &'a GpuLayer, y: &'a Buffer, axis: Axis, add: bool) {
        let (back, channels) = (layer.shape.taps - 1, layer.shape.inputs);
        let tail = match self.past {
            Past::Follow(clip) => Some(&clip.tails[self.tails]),
            _ => None,
        };
        self.also(front(self.kernels, tail, x, layer));
        self.then(causal(self.kernels, x, layer, y, axis, back, add));
        if let Past::Keep(clip) = self.past {
            let from = Place::inside(self.end(clip, axis) as isize - back as isize, 0, channels);
            self.also(self.copy((x, from), (&clip.tails[self.tails], Place::bare(channels)), channels, back));
        }
        self.tails += 1;
    }

    /// On [`Work::x`].
    fn transformer(&mut self, own: &'a GpuTransformer, distances: Option<&'a Distances>, axis: Axis) {
        let (k, w) = (self.kernels, self.work);
        self.then(norm(k, &w.x, &own.norm, NormKind::Halves, None, &w.normed, axis));
        self.then(linear(k, &w.normed, &own.projections, Active::None, &w.projected, axis));
        let (stored, heads) = match self.past {
            Past::None => (&w.projected, Heads { clip: 0, keys: axis.len }),
            // The clip must not depend on what follows.
            Past::Keep(clip) => (&w.projected, Heads { clip: 0, keys: self.end(clip, axis) }),
            Past::Follow(clip) => {
                let end = self.end(clip, axis);
                (&clip.attention[self.attentions], Heads { clip: end, keys: end + axis.len })
            }
        };
        self.then(attend(k, &w.projected, stored, distances, &w.attention, axis, heads));
        if let Past::Keep(clip) = self.past {
            let from = (&w.projected, Place::inside(0, ATTENTION, 3 * ATTENTION));
            let to = (&clip.attention[self.attentions], Place::bare(2 * ATTENTION));
            self.also(self.copy(from, to, 2 * ATTENTION, heads.keys));
        }
        self.attentions += 1;
        self.then(linear_add(k, &w.attention.context, &own.out, &w.x, axis, true));
        self.then(norm(k, &w.x, &own.inner_norm, NormKind::Halves, None, &w.normed, axis));
        let active = if distances.is_some() { Active::Silu } else { Active::Gelu };
        self.then(linear(k, &w.normed, &own.inner, active, &w.inner, axis));
        self.then(linear_add(k, &w.inner, &own.inner_out, &w.x, axis, true));
    }

    /// From [`Work::tokens`] into the second part of [`Work::input`].
    fn encoder(&mut self) {
        let (k, w, network) = (self.kernels, self.work, self.network);
        let (slow, fast) = (Axis::new(self.tokens), Axis::new(FRAMES * self.tokens));
        let [first, second] = &network.embed;
        self.then(linear_add(k, &w.tokens, &first.0, &w.y, slow, false));
        self.then(norm(k, &w.y, &first.1, NormKind::Singles, None, &w.x, slow));
        // The next layer looks ahead instead of back, past the last tile too.
        let ahead = &network.ahead[0];
        let padded = slow.stride + ahead.shape.taps - 1;
        let once = Stretch { channels: ATTENTION, len: slow.len, padded, twice: false, slope: 1.0 };
        let place = Place::inside(0, 0, ATTENTION);
        self.then(halve(k, (&w.x, place), (&w.halves, place), once));
        self.then(causal(k, &w.halves, ahead, &w.y, slow, 0, false));
        self.halve(&w.y, &w.halves, ATTENTION, slow, 0.01);
        self.causal(&w.halves, &network.ahead[1], &w.x, slow, true);
        let (before, after) = network.layers.split_at(LAYERS[0]);
        before.iter().for_each(|(own, distances)| self.transformer(own, Some(distances), slow));
        let twice = Stretch { len: fast.len, padded: fast.stride, twice: true, ..once };
        self.then(halve(k, (&w.x, place), (&w.halves, place), twice));
        self.causal(&w.halves, &network.double, &w.y, fast, false);
        self.halve(&w.y, &w.halves, ATTENTION, fast, 1.0);
        self.then(linear_add(k, &w.halves, &second.0, &w.y, fast, false));
        self.then(norm(k, &w.y, &second.1, NormKind::Singles, None, &w.x, fast));
        after.iter().for_each(|(own, distances)| self.transformer(own, Some(distances), fast));
        self.then(norm(k, &w.x, &network.norm, NormKind::Halves, None, &w.normed, fast));
        self.then(linear(k, &w.normed, &network.encoded, Active::None, &w.between, fast));
        let (from, to) = (Place::inside(0, 0, BANDS), Place::inside(0, BANDS, INPUTS));
        self.then(self.copy((&w.between, from), (&w.input, to), BANDS, fast.stride));
    }

    /// The result is in [`Work::x`].
    fn block(&mut self, own: &'a GpuBlock, input: &'a Buffer, time: usize, axis: Axis) {
        let (k, w) = (self.kernels, self.work);
        let [first, second] = &own.layers;
        self.causal(input, &first.0, &w.y, axis, false);
        self.then(norm(k, &w.y, &first.1, NormKind::MishHalves, Some(&own.times[time]), &w.between, axis));
        self.causal(&w.between, &second.0, &w.y, axis, false);
        self.then(norm(k, &w.y, &second.1, NormKind::MishSingles, None, &w.x, axis));
        self.then(linear_add(k, input, &own.skip, &w.x, axis, true));
        own.transformers.iter().for_each(|own| self.transformer(own, None, axis));
    }

    /// One step from noise to speech. `project` ends it.
    fn decoder(&mut self, time: usize, project: &'a GpuLayer) {
        let (k, w, network) = (self.kernels, self.work, self.network);
        let axis = Axis::new(FRAMES * self.tokens);
        let all = Stretch { channels: BANDS, len: axis.len, padded: axis.stride, twice: false, slope: 1.0 };
        let (from, to) = (Place::inside(0, 0, BANDS), Place::inside(0, 0, INPUTS));
        self.then(halve(k, (&w.state, from), (&w.input, to), all));
        let all = Stretch { channels: WIDTH, ..all };
        let narrow = Place::inside(0, 0, WIDTH);
        for (i, own) in network.blocks.iter().enumerate() {
            self.block(own, if i == 0 { &w.input } else { &w.halves }, time, axis);
            if i == 0 {
                self.halve(&w.x, &w.skip, WIDTH, axis, 1.0);
                self.causal(&w.skip, &network.down, &w.x, axis, false);
            }
            if i + 2 == network.blocks.len() {
                // The last block's input is joined with what the first one made.
                let [x, skip] = [0, WIDTH].map(|channel| Place::inside(0, channel, 2 * WIDTH));
                self.then(halve(k, (&w.x, narrow), (&w.halves, x), all));
                self.then(self.copy((&w.skip, narrow), (&w.halves, skip), WIDTH, axis.stride));
            } else {
                self.halve(&w.x, &w.halves, WIDTH, axis, 1.0);
            }
        }
        self.causal(&w.halves, &network.up, &w.y, axis, false);
        self.halve(&w.y, &w.halves, WIDTH, axis, 1.0);
        self.causal(&w.halves, &network.end.0, &w.y, axis, false);
        self.then(norm(k, &w.y, &network.end.1, NormKind::MishHalves, None, &w.between, axis));
        self.then(linear_add(k, &w.between, project, &w.state, axis, true));
    }
}

#[cfg(test)]
mod tests;
