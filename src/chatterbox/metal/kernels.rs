//! The kernels, and one function for each kind of step.
//!
//! Tensors on the GPU are `[HALO + time + HALO][channel]`, with channels rounded up as [`padded`] does it.
use super::super::attention::{Relative, HEAD, HEADS, WIDTH};
use super::super::decoder::FRAMES;
use crate::accel::metal::device::{Buffer, Dispatch, Gpu, Grid, Kernel, Push, SIMD_WIDTH};
use crate::accel::metal::{compile_all, instantiate, source, Shape};
pub(crate) use crate::accel::metal::{padded, read, write, HALO, TILE};
use crate::check;
use crate::error::Result;
use crate::kernels::half;
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use std::sync::Arc;
use std::time::Duration;

/// Keys that the attention takes in at a time. The steps of a tensor are computed up to a multiple of this.
pub const KEYS: usize = 32;
/// Signals that `average` takes, `STREAMS` in `vocoder.metal`.
const STREAMS: usize = 3;
/// Time steps that a thread writes at a time.
const WRITTEN: usize = 256;

/// The sizes of all layers whose result is added up in singles, `[outputs, inputs, taps]`: first the encoder's and the
/// decoder's, then the vocoder's.
const CONVS: [[usize; 3]; 26] = [
    [512, 512, 1],
    [512, 512, 3],
    [512, 512, 4],
    [512, 512, 5],
    [512, 2048, 1],
    [256, 320, 1],
    [256, 320, 3],
    [256, 256, 1],
    [256, 256, 3],
    [256, 512, 1],
    [256, 512, 3],
    [256, 1024, 1],
    [80, 256, 1],
    [256, 512, 2],
    [128, 256, 2],
    [128, 256, 3],
    [64, 128, 2],
    [64, 128, 3],
    [256, 256, 7],
    [256, 256, 11],
    [128, 128, 3],
    [128, 128, 7],
    [128, 128, 11],
    [64, 64, 3],
    [64, 64, 7],
    [64, 64, 11],
];
/// The vocoder's first and last, which are in singles: what goes in and comes out there decides over the sound.
const EXACT: [[usize; 3]; 2] = [[512, 80, 7], [18, 64, 7]];
/// Of the layers from halves to halves.
const LINEARS: [([usize; 3], Active); 5] = [
    ([1536, 512, 1], Active::None),
    ([2048, 512, 1], Active::Silu),
    ([80, 512, 1], Active::None),
    ([1536, 256, 1], Active::None),
    ([1024, 256, 1], Active::Gelu),
];

pub struct Kernels {
    convs: Vec<(Shape, Kernel)>,
    /// For each of [`EXACT`].
    exact: Vec<(Shape, Kernel)>,
    linears: Vec<((Shape, Active), Kernel)>,
    /// For each of [`NormKind`].
    norms: [Kernel; 4],
    halve: Kernel,
    copy: Kernel,
    /// Without and with distances.
    attend: [Kernel; 2],
    pub snake: Kernel,
    pub average: Kernel,
    pub average_singles: Kernel,
    pub add: Kernel,
    /// `copy` in `vocoder.metal`.
    pub duplicate: Kernel,
    pub repeat: Kernel,
}

pub struct Device {
    pub gpu: Arc<Gpu>,
    pub kernels: Kernels,
    #[cfg(test)]
    pub costs: tests::Costs,
}

/// A linear layer or a convolution.
pub struct GpuLayer {
    /// `[tap][input][output]`, in halves, or in singles for [`EXACT`].
    weights: Buffer,
    bias: Buffer,
    pub shape: Shape,
}

pub struct GpuNorm {
    gain: Buffer,
    offset: Buffer,
    channels: usize,
    /// Keeps the variance above 0.
    least: f32,
}

/// The time axis: its steps, and how many are computed.
#[derive(Clone, Copy)]
pub struct Axis {
    pub len: usize,
    pub stride: usize,
}

/// What follows a linear layer. The numbers are those in `chatterbox.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Active {
    None,
    Gelu,
    Silu,
}

/// What follows a normalisation, and in which precision the result is stored.
#[derive(Clone, Copy)]
pub enum NormKind {
    Halves,
    Singles,
    MishHalves,
    MishSingles,
}

/// A place in a buffer: a number, and how far apart the steps lie.
#[derive(Clone, Copy)]
pub struct Place {
    at: usize,
    width: usize,
}

/// What to copy.
#[derive(Clone, Copy)]
pub struct Stretch {
    pub channels: usize,
    /// Steps of the result.
    pub len: usize,
    /// Zeros follow up to here.
    pub padded: usize,
    /// Every step comes twice.
    pub twice: bool,
    /// What is negative is multiplied by this.
    pub slope: f32,
}

/// Where the attention takes its keys from.
#[derive(Clone, Copy)]
pub struct Heads {
    /// Steps of the clip whose keys and values are stored.
    pub clip: usize,
    /// All that can be seen, those of the clip included.
    pub keys: usize,
}

/// See [`Relative`].
pub struct Distances {
    /// `[2 * reach + 1][WIDTH]` halves.
    table: Buffer,
    reach: usize,
    /// For the keys, then for the distances.
    biases: Buffer,
}

/// Working memory of the attention.
pub struct AttentionRoom {
    scores: Buffer,
    shares: Buffer,
    pub context: Buffer,
}

/// With channels rounded up as on the GPU.
fn shape([outputs, inputs, taps]: [usize; 3]) -> Shape {
    Shape { inputs: padded(inputs), outputs: padded(outputs), taps }
}

impl Device {
    /// With kernels for all layers of the sound part.
    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        Self::with(gpu, &CONVS.map(shape), &LINEARS.map(|(size, active)| (shape(size), active)))
    }

    fn with(gpu: Arc<Gpu>, convs: &[Shape], linears: &[(Shape, Active)]) -> Result<Self> {
        Ok(Self {
            kernels: Kernels::new(&gpu, convs, linears)?,
            gpu,
            #[cfg(test)]
            costs: tests::Costs::default(),
        })
    }

    /// How long to wait for the GPU, which may be busy with something else, for a piece of so many frames.
    pub fn patience(&self, frames: usize) -> Duration {
        const TOKENS_PER_SECOND: usize = 25;
        let speech = Duration::from_secs_f64(frames as f64 / (FRAMES * TOKENS_PER_SECOND) as f64);
        Duration::from_secs(10) + speech / 2
    }

    /// Starts to do all of it, one step after another, and the dispatches of a step at the same time.
    pub fn submit(&self, steps: &[Vec<Dispatch>], patience: Duration) -> Result<()> {
        #[cfg(test)]
        tests::assert_steps_are_sound(&self.kernels, steps);
        #[cfg(test)]
        self.measure(steps, patience)?;
        self.gpu.submit(steps, patience)
    }

    /// Does all of it, and waits.
    pub fn run(&self, steps: &[Vec<Dispatch>], patience: Duration) -> Result<()> {
        self.submit(steps, patience)?;
        self.gpu.wait()
    }

    /// A tensor in halves. Starts as zeros, like all memory here.
    pub fn halves(&self, channels: usize, steps: usize) -> Result<Buffer> {
        self.bare_halves(channels, steps + 2 * HALO)
    }

    /// The same without halos.
    pub fn bare_halves(&self, channels: usize, steps: usize) -> Result<Buffer> {
        self.gpu.buffer(2 * padded(channels) * steps)
    }

    /// A tensor in singles.
    pub fn singles(&self, channels: usize, steps: usize) -> Result<Buffer> {
        self.gpu.buffer(4 * padded(channels) * (steps + 2 * HALO))
    }

    /// One number for each channel.
    pub fn channels(&self, values: &[f32]) -> Result<Buffer> {
        let mut buffer = self.gpu.buffer(4 * padded(values.len()))?;
        buffer.singles_mut()[..values.len()].copy_from_slice(values);
        Ok(buffer)
    }
}

impl Kernels {
    fn new(gpu: &Gpu, convs: &[Shape], linears: &[(Shape, Active)]) -> Result<Self> {
        let mut source = source(convs, STREAMS);
        source += &format!("constant int KEYS = {KEYS}, SIMD_WIDTH = {SIMD_WIDTH}, HEADS = {HEADS}, HEAD = {HEAD};\n");
        source += include_str!("../../accel/metal/chatterbox.metal");
        let mut names: Vec<_> = convs.iter().map(|shape| shape.name()).collect();
        for (shape, active) in linears {
            let Shape { inputs, outputs, .. } = shape;
            let name = format!("linear_{inputs}_{outputs}_{}", *active as i32);
            instantiate(
                &mut source,
                &name,
                &format!("linear<{inputs}, {outputs}, {}, {}>", shape.width(), *active as i32),
            );
            names.push(name);
        }
        let exact = EXACT.map(shape);
        for shape in &exact {
            let Shape { inputs, outputs, taps } = shape;
            let name = format!("{}_exact", shape.name());
            instantiate(&mut source, &name, &format!("conv<{inputs}, {outputs}, {taps}, {}, float>", shape.width()));
            names.push(name);
        }
        for (name, instance) in [
            ("norm_halves", "normalize<half4, false>"),
            ("norm_singles", "normalize<float4, false>"),
            ("mish_halves", "normalize<half4, true>"),
            ("mish_singles", "normalize<float4, true>"),
            ("halve", "transfer<float4>"),
            ("copy_halves", "transfer<half4>"),
            ("attend", "attend<false>"),
            ("attend_relative", "attend<true>"),
        ] {
            instantiate(&mut source, name, instance);
            names.push(name.to_owned());
        }
        names.extend(["snake", "average", "average_singles", "add", "copy", "repeat"].map(str::to_owned));
        let mut kernels = compile_all(&gpu.library(&source)?, &names)?.into_iter();
        let mut next = || kernels.next().expect("one for each name");
        Ok(Self {
            convs: convs.iter().map(|shape| (*shape, next())).collect(),
            linears: linears.iter().map(|linear| (*linear, next())).collect(),
            exact: exact.into_iter().map(|shape| (shape, next())).collect(),
            norms: [next(), next(), next(), next()],
            halve: next(),
            copy: next(),
            attend: [next(), next()],
            snake: next(),
            average: next(),
            average_singles: next(),
            add: next(),
            duplicate: next(),
            repeat: next(),
        })
    }
}

impl GpuLayer {
    /// `weights` are `[out][in][tap]`.
    pub fn new(device: &Device, weights: &[f32], bias: Option<&[f32]>, size: [usize; 3]) -> Result<Self> {
        let ([outputs, inputs, taps], shape) = (size, shape(size));
        check!(weights.len() == outputs * inputs * taps, "wrong number of weights");
        let Kernels { convs, exact, linears, .. } = &device.kernels;
        let is = |(known, _): &(Shape, Kernel)| *known == shape;
        let is_exact = exact.iter().any(is);
        let is_known = is_exact || convs.iter().any(is) || linears.iter().any(|((known, _), _)| *known == shape);
        check!(is_known, "no kernel for a layer with {inputs} inputs, {outputs} outputs and {taps} taps");
        let count = shape.outputs * shape.inputs * taps;
        let place = |o: usize, at: usize| (at % taps * shape.inputs + at / taps) * shape.outputs + o;
        let bias = bias.map_or_else(|| device.channels(&vec![0.0; outputs]), |bias| device.channels(bias))?;
        if is_exact {
            let mut buffer = device.gpu.buffer(4 * count)?;
            let to = buffer.singles_mut();
            for (o, weights) in weights.chunks_exact(inputs * taps).enumerate() {
                weights.iter().enumerate().for_each(|(at, weight)| to[place(o, at)] = *weight);
            }
            return Ok(Self { weights: buffer, bias, shape });
        }
        let mut buffer = device.gpu.buffer(2 * count)?;
        let to = buffer.halves_mut();
        let mut row = vec![0; inputs * taps];
        for (o, weights) in weights.chunks_exact(inputs * taps).enumerate() {
            half::from_singles(weights, &mut row);
            for (at, weight) in row.iter().enumerate() {
                to[place(o, at)] = *weight;
            }
        }
        Ok(Self { weights: buffer, bias, shape })
    }

    pub fn bytes(&self) -> usize {
        self.weights.size() + self.bias.size()
    }
}

impl GpuNorm {
    pub fn new(device: &Device, gain: &[f32], offset: &[f32], least: f32) -> Result<Self> {
        let channels = gain.len();
        check!(offset.len() == channels && padded(channels) == channels, "wrong size of a normalisation");
        Ok(Self { gain: device.channels(gain)?, offset: device.channels(offset)?, channels, least })
    }

    pub fn bytes(&self) -> usize {
        self.gain.size() + self.offset.size()
    }
}

impl Axis {
    pub fn new(len: usize) -> Self {
        Self { len, stride: len.next_multiple_of(KEYS) }
    }

    fn push(self) -> Push {
        Push { len: self.len as i32, stride: 1, dilation: 1, ..Push::default() }
    }
}

impl Place {
    /// In a tensor of so many channels, with halos. `step` may be in the one in front.
    pub fn inside(step: isize, channel: usize, channels: usize) -> Self {
        let row = HALO.checked_add_signed(step).expect("a step in the halo");
        Self { at: row * channels + channel, width: channels }
    }

    /// The first step of one without halos.
    pub fn bare(channels: usize) -> Self {
        Self { at: 0, width: channels }
    }
}

impl Distances {
    pub fn new(device: &Device, rt: &mut Runtime, relative: &Relative) -> Result<Self> {
        let mut table = device.bare_halves(WIDTH, relative.distances.len())?;
        write_rows(rt, relative.distances, table.halves_mut());
        let biases = device.channels(&relative.biases.concat())?;
        Ok(Self { table, reach: relative.reach, biases })
    }

    pub fn bytes(&self) -> usize {
        self.table.size() + self.biases.size()
    }
}

impl AttentionRoom {
    /// For up to `steps` steps, a multiple of [`KEYS`], that see up to `keys`.
    pub fn new(device: &Device, steps: usize, keys: usize) -> Result<Self> {
        // The clip's and the new ones are rounded up each by itself.
        let scores = HEADS * steps * (keys.next_multiple_of(KEYS) + KEYS);
        Ok(Self {
            scores: device.gpu.buffer(4 * scores)?,
            shares: device.gpu.buffer(2 * scores)?,
            context: device.halves(WIDTH, steps)?,
        })
    }

    pub fn bytes(&self) -> usize {
        [&self.scores, &self.shares, &self.context].map(Buffer::size).iter().sum()
    }
}

/// `y = active(layer(x))`, from halves to halves.
pub fn linear<'a>(
    kernels: &'a Kernels,
    x: &'a Buffer,
    layer: &'a GpuLayer,
    active: Active,
    y: &'a Buffer,
    axis: Axis,
) -> Dispatch<'a> {
    let known = kernels.linears.iter().find(|(known, _)| *known == (layer.shape, active));
    Dispatch {
        kernel: &known.expect("a linear layer that has a kernel").1,
        bindings: [x, &layer.weights, &layer.bias, y].map(|buffer| (buffer, 0)).into(),
        push: axis.push(),
        grid: layer.tiles(axis.stride),
    }
}

/// `y = layer(x)`, or with `add` `y += layer(x)`, from halves to singles.
pub fn linear_add<'a>(
    kernels: &'a Kernels,
    x: &'a Buffer,
    layer: &'a GpuLayer,
    y: &'a Buffer,
    axis: Axis,
    add: bool,
) -> Dispatch<'a> {
    causal(kernels, x, layer, y, axis, 0, add)
}

/// `y = conv(x)`, or with `add` `y += conv(x)`, from halves to singles. Looks `back` steps back, where the halo has what
/// [`front`] put there.
pub fn causal<'a>(
    kernels: &'a Kernels,
    x: &'a Buffer,
    layer: &'a GpuLayer,
    y: &'a Buffer,
    axis: Axis,
    back: usize,
    add: bool,
) -> Dispatch<'a> {
    conv(kernels, x, layer, y, axis.stride, Push { pad: back as i32, flag: add.into(), ..axis.push() })
}

/// The `conv` of `vocoder.metal` for so many steps, which are rounded up to a multiple of [`TILE`]. `x` is in halves, or in
/// singles for [`EXACT`].
pub fn conv<'a>(
    kernels: &'a Kernels,
    x: &'a Buffer,
    layer: &'a GpuLayer,
    y: &'a Buffer,
    steps: usize,
    push: Push,
) -> Dispatch<'a> {
    let known = kernels.convs.iter().chain(&kernels.exact).find(|(known, _)| *known == layer.shape);
    Dispatch {
        kernel: &known.expect("a convolution that has a kernel").1,
        bindings: [x, &layer.weights, &layer.bias, y].map(|buffer| (buffer, 0)).into(),
        push: Push { width: layer.shape.outputs as i32, ..push },
        grid: layer.tiles(steps),
    }
}

/// Puts the end of the clip in front of the input of a convolution, or else zeros.
pub fn front<'a>(kernels: &'a Kernels, tail: Option<&'a Buffer>, x: &'a Buffer, layer: &'a GpuLayer) -> Dispatch<'a> {
    let (back, channels) = (layer.shape.taps - 1, layer.shape.inputs);
    let len = if tail.is_some() { back } else { 0 };
    let what = Stretch { channels, len, padded: back, twice: false, slope: 1.0 };
    // Something must be bound where there is no tail.
    let from = (tail.unwrap_or(&layer.bias), Place::bare(channels));
    copy(kernels, from, (x, Place::inside(-(back as isize), 0, channels)), what)
}

/// From singles. `extra` is added to every step at the end.
pub fn norm<'a>(
    kernels: &'a Kernels,
    x: &'a Buffer,
    norm: &'a GpuNorm,
    kind: NormKind,
    extra: Option<&'a Buffer>,
    y: &'a Buffer,
    axis: Axis,
) -> Dispatch<'a> {
    let extra_or_any = extra.unwrap_or(&norm.gain);
    Dispatch {
        kernel: &kernels.norms[kind as usize],
        bindings: [x, &norm.gain, &norm.offset, extra_or_any, y].map(|buffer| (buffer, 0)).into(),
        push: Push { width: norm.channels as i32, flag: extra.is_some().into(), scale: norm.least, ..axis.push() },
        grid: Grid::SimdGroups(axis.stride),
    }
}

/// From singles to halves.
pub fn halve<'a>(
    kernels: &'a Kernels,
    from: (&'a Buffer, Place),
    to: (&'a Buffer, Place),
    what: Stretch,
) -> Dispatch<'a> {
    copy_with(&kernels.halve, from, to, what)
}

/// From halves to halves.
pub fn copy<'a>(
    kernels: &'a Kernels,
    from: (&'a Buffer, Place),
    to: (&'a Buffer, Place),
    what: Stretch,
) -> Dispatch<'a> {
    copy_with(&kernels.copy, from, to, what)
}

fn copy_with<'a>(
    kernel: &'a Kernel,
    (x, from): (&'a Buffer, Place),
    (y, to): (&'a Buffer, Place),
    what: Stretch,
) -> Dispatch<'a> {
    debug_assert!([from.at, from.width, to.at, to.width, what.channels].iter().all(|at| at.is_multiple_of(4)));
    let push = Push {
        len: what.len as i32,
        flag: what.twice.into(),
        scale: what.slope,
        start: from.at as i32,
        input_width: from.width as i32,
        shift: to.at as i32,
        width: to.width as i32,
        ..Push::default()
    };
    let grid = Grid::Invocations([what.channels / 4, what.padded]);
    Dispatch { kernel, bindings: vec![(x, 0), (y, 0)], push, grid }
}

/// The attention's result goes to [`AttentionRoom::context`]. `projected` has queries, keys and values; `stored` the
/// clip's keys and values without halos, or if it has none, anything.
pub fn attend<'a>(
    kernels: &'a Kernels,
    projected: &'a Buffer,
    stored: &'a Buffer,
    distances: Option<&'a Distances>,
    room: &'a AttentionRoom,
    axis: Axis,
    heads: Heads,
) -> Dispatch<'a> {
    assert!(heads.clip < heads.keys && heads.keys <= heads.clip + axis.stride);
    let (table, biases, reach) =
        distances.map_or((stored, stored, 0), |distances| (&distances.table, &distances.biases, distances.reach));
    assert!(distances.is_none() || reach >= heads.clip + axis.stride + KEYS, "the table of the distances is too short");
    Dispatch {
        kernel: &kernels.attend[usize::from(distances.is_some())],
        bindings: [projected, stored, table, biases, &room.scores, &room.shares, &room.context]
            .map(|buffer| (buffer, 0))
            .into(),
        push: Push {
            len: heads.keys as i32,
            stride: axis.stride as i32,
            start: heads.clip as i32,
            input_width: reach as i32,
            scale: 1.0 / (HEAD as f32).sqrt(),
            ..Push::default()
        },
        grid: Grid::SimdGroups(axis.stride / TILE * HEADS),
    }
}

/// Writes a tensor in halves, with zeros from its end to the next multiple of [`KEYS`] steps.
pub fn write_halves(rt: &mut Runtime, x: &Tensor, buffer: &mut Buffer) {
    let channels = padded(x.channels());
    write_rows(rt, x, &mut buffer.halves_mut()[HALO * channels..][..Axis::new(x.len()).stride * channels]);
}

/// Writes a tensor in halves to a buffer without halos, and zeros behind it.
pub fn write_rows(rt: &mut Runtime, x: &Tensor, out: &mut [u16]) {
    let channels = padded(x.channels());
    let mut parts: Vec<_> = out.chunks_mut(WRITTEN * channels).collect();
    rt.pool.for_each_mut(&mut parts, |i, out| {
        out.fill(0);
        for (c, row) in x.rows().enumerate() {
            let to = out[c..].iter_mut().step_by(channels);
            to.zip(row.iter().skip(i * WRITTEN)).for_each(|(to, x)| *to = half::from_f32(*x));
        }
    });
}

impl GpuLayer {
    /// A SIMD group for every [`TILE`] steps and [`Shape::width`] outputs.
    fn tiles(&self, steps: usize) -> Grid {
        Grid::SimdGroups(steps.div_ceil(TILE) * self.shape.outputs / self.shape.width())
    }
}

#[cfg(test)]
pub mod tests;
