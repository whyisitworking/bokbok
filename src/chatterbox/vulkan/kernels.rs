//! The shaders, and one function for each kind of step.
use super::super::attention::{Relative, HEAD, HEADS, WIDTH};
use super::super::decoder::FRAMES;
use crate::accel::vulkan::device::{
    Binding, Buffer, Dispatch, Gpu, Kernel, Kind, Placement, Priority, Push, Texels, MAX_DISPATCHES,
};
use crate::check;
use crate::error::Result;
use crate::kernels::half;
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use std::sync::Arc;
use std::time::Duration;
use Binding::{AllStorage, AllTexels};

/// Steps that one invocation computes, `STEPS` in the shaders.
const STEPS: usize = 4;
/// Invocations per workgroup.
const WORKGROUP: usize = 64;
/// Groups of inputs of a linear layer that are summed in half precision, `RUN` in `linear.comp`.
const RUN: usize = 16;
/// The convolutions have these many taps.
const TAPS: [usize; 3] = [3, 4, 5];

macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!("../../accel/vulkan/shaders/chatterbox/", $name, ".spv"))
    };
}

pub struct Kernels {
    /// For each of [`Active`].
    linear: [Kernel; 3],
    linear_add: Kernel,
    /// For each of [`TAPS`].
    causal: [Kernel; 3],
    /// For each of [`NormKind`].
    norm: [Kernel; 4],
    copy: Kernel,
    copy_halves: Kernel,
    scores: Kernel,
    scores_relative: Kernel,
    softmax: Kernel,
    context: Kernel,
}

pub struct Device {
    pub gpu: Arc<Gpu>,
    pub kernels: Kernels,
    #[cfg(test)]
    pub costs: tests::Costs,
}

/// A linear layer or a convolution. Counts are groups of four channels.
pub struct GpuLayer {
    pub weights: Texels,
    bias: Buffer,
    pub outputs: usize,
    pub inputs: usize,
    pub taps: usize,
    bytes: usize,
}

pub struct GpuNorm {
    gain: Buffer,
    offset: Buffer,
    /// Groups of four channels.
    groups: usize,
    /// Keeps the variance above 0.
    least: f32,
}

/// The time axis: its steps, and how far apart the groups of channels lie, which is the next multiple of four.
#[derive(Clone, Copy)]
pub struct Axis {
    pub len: usize,
    pub stride: usize,
}

/// What follows a linear layer.
#[derive(Clone, Copy)]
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

/// A place in a buffer: a step and a group of four channels, and how far apart the groups lie.
#[derive(Clone, Copy)]
pub struct Place {
    pub step: usize,
    pub group: usize,
    pub stride: usize,
}

/// What to copy.
#[derive(Clone, Copy)]
pub struct Stretch {
    pub groups: usize,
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
    /// Steps of the clip whose keys and values are stored: a multiple of four.
    pub clip: usize,
    /// All that can be seen, those of the clip included.
    pub keys: usize,
}

/// See [`Relative`].
pub struct Distances {
    table: Buffer,
    reach: usize,
    stride: usize,
    /// For the keys, then for the distances.
    biases: Buffer,
}

/// Working memory of the attention.
pub struct AttentionRoom {
    scores: Buffer,
    shares: Buffer,
    sums: Buffer,
    pub context: Buffer,
}

impl Device {
    #[cfg(test)]
    pub fn open() -> Result<Self> {
        Self::new(Gpu::open(Priority::Normal)?)
    }

    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        Ok(Self {
            kernels: Kernels::new(&gpu)?,
            gpu,
            #[cfg(test)]
            costs: tests::Costs::default(),
        })
    }

    /// How long to wait for the GPU, once for each submission of a piece of so many frames. It may be busy drawing. At low
    /// priority there is something better to do than to wait: see [`VulkanSound`](super::VulkanSound).
    pub fn patience(&self, frames: usize) -> Duration {
        const TOKENS_PER_SECOND: usize = 25;
        let speech = Duration::from_secs_f64(frames as f64 / (FRAMES * TOKENS_PER_SECOND) as f64);
        match self.gpu.priority() {
            Priority::Low => Duration::from_secs(1) + speech / 8,
            Priority::Normal => Duration::from_secs(10) + speech / 2,
        }
    }

    /// Does all of it, in as many submissions as it takes, and waits. None of these may take longer than `patience`.
    pub fn run(&self, steps: &[Dispatch], patience: Duration) -> Result<()> {
        #[cfg(test)]
        self.measure(steps, patience, |kernel| self.kernels.name(kernel))?;
        for part in steps.chunks(MAX_DISPATCHES as usize) {
            self.gpu.submit(part, patience)?;
        }
        self.gpu.wait()
    }

    /// Memory for the GPU alone, for shaders to read as halves.
    pub fn halves(&self, groups: usize, stride: usize) -> Result<Buffer> {
        self.gpu.buffer(8 * groups * stride, Placement::Device, true)
    }

    /// Memory for the GPU alone.
    pub fn singles(&self, groups: usize, stride: usize) -> Result<Buffer> {
        self.gpu.buffer(16 * groups * stride, Placement::Device, false)
    }

    /// One number for each channel, and zeros up to a multiple of four.
    pub fn channels(&self, values: &[f32]) -> Result<Buffer> {
        let mut buffer = self.gpu.buffer(4 * values.len().next_multiple_of(4), Placement::Upload, false)?;
        let all = buffer.singles_mut();
        all.fill(0.0);
        all[..values.len()].copy_from_slice(values);
        Ok(buffer)
    }
}

impl Kernels {
    fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        const T: Kind = Kind::Texels;
        const S: Kind = Kind::Storage;
        let linear = |active: Active| gpu.kernel(shader!("linear"), &[T, T, S, S], &[active as i32]);
        let causal = |taps: usize| gpu.kernel(shader!("causal"), &[T, T, T, S, S], &[taps as i32]);
        let norm = |kind: NormKind| {
            let (spirv, mish): (&[u8], _) = match kind {
                NormKind::Halves => (shader!("norm"), 0),
                NormKind::Singles => (shader!("norm_single"), 0),
                NormKind::MishHalves => (shader!("norm"), 1),
                NormKind::MishSingles => (shader!("norm_single"), 1),
            };
            gpu.kernel(spirv, &[S; 5], &[mish])
        };
        Ok(Self {
            linear: [linear(Active::None)?, linear(Active::Gelu)?, linear(Active::Silu)?],
            linear_add: gpu.kernel(shader!("linear_add"), &[T, T, S, S], &[])?,
            causal: [causal(TAPS[0])?, causal(TAPS[1])?, causal(TAPS[2])?],
            norm: [
                norm(NormKind::Halves)?,
                norm(NormKind::Singles)?,
                norm(NormKind::MishHalves)?,
                norm(NormKind::MishSingles)?,
            ],
            copy: gpu.kernel(shader!("copy"), &[S; 2], &[])?,
            copy_halves: gpu.kernel(shader!("copy_half"), &[S; 2], &[])?,
            scores: gpu.kernel(shader!("scores"), &[T, T, S], &[])?,
            scores_relative: gpu.kernel(shader!("scores_relative"), &[T, T, S, T, S], &[])?,
            softmax: gpu.kernel(shader!("softmax"), &[S; 3], &[])?,
            context: gpu.kernel(shader!("context"), &[T, T, T, S, S], &[])?,
        })
    }
}

impl GpuLayer {
    /// `weights` are `[out][in][tap]`.
    pub fn new(
        device: &Device,
        weights: &[f32],
        bias: Option<&[f32]>,
        [outputs, inputs, taps]: [usize; 3],
    ) -> Result<Self> {
        check!(weights.len() == outputs * inputs * taps, "wrong number of weights");
        check!(taps > 1 || inputs % (4 * RUN) == 0, "no shader for a layer with {inputs} inputs");
        let (o_groups, i_groups) = (outputs.div_ceil(4), inputs.div_ceil(4));
        let size = 32 * o_groups * i_groups * taps;
        let mut buffer = device.gpu.buffer(size, Placement::Upload, true)?;
        let mut fours = buffer.halves_mut().as_chunks_mut::<4>().0.iter_mut();
        for o in 0..o_groups {
            for i in 0..i_groups {
                for (tap, i) in (0..taps).flat_map(|tap| (0..4).map(move |i4| (tap, 4 * i + i4))) {
                    let weight = |o: usize| {
                        if o < outputs && i < inputs {
                            weights[(o * inputs + i) * taps + tap]
                        } else {
                            0.0
                        }
                    };
                    let four: [f32; 4] = std::array::from_fn(|o4| weight(4 * o + o4));
                    half::from_singles(&four, fours.next().expect("room for all weights"));
                }
            }
        }
        let bias = bias.map_or_else(|| device.channels(&vec![0.0; outputs]), |bias| device.channels(bias))?;
        let bytes = buffer.size() + bias.size();
        let weights = Arc::new(buffer).texels(0..size)?;
        Ok(Self { weights, bias, outputs: o_groups, inputs: i_groups, taps, bytes })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl GpuNorm {
    pub fn new(device: &Device, gain: &[f32], offset: &[f32], least: f32) -> Result<Self> {
        check!(gain.len() == offset.len() && gain.len().is_multiple_of(4), "wrong size of a normalisation");
        Ok(Self { gain: device.channels(gain)?, offset: device.channels(offset)?, groups: gain.len() / 4, least })
    }

    pub fn bytes(&self) -> usize {
        self.gain.size() + self.offset.size()
    }
}

impl Axis {
    pub fn new(len: usize) -> Self {
        Self { len, stride: len.next_multiple_of(STEPS) }
    }

    /// The first step of a group in a tensor with this axis.
    pub fn group(self, group: usize) -> Place {
        Place { step: 0, group, stride: self.stride }
    }

    fn push(self, outputs: usize, inputs: usize) -> Push {
        let [len, stride, outputs, inputs] = [self.len, self.stride, outputs, inputs].map(|n| n as i32);
        Push { len, stride, outputs, inputs, ..Push::default() }
    }
}

impl Distances {
    pub fn new(device: &Device, rt: &mut Runtime, relative: &Relative) -> Result<Self> {
        let stride = relative.distances.len();
        let mut table = device.gpu.buffer(8 * WIDTH / 4 * stride, Placement::Upload, true)?;
        write(rt, relative.distances, &mut table, 0, stride);
        let biases = device.channels(&relative.biases.concat())?;
        Ok(Self { table, reach: relative.reach, stride, biases })
    }

    pub fn bytes(&self) -> usize {
        self.table.size() + self.biases.size()
    }
}

impl AttentionRoom {
    /// For up to `stride` steps that see up to `keys`, both multiples of four.
    pub fn new(device: &Device, stride: usize, keys: usize) -> Result<Self> {
        let scores = HEADS * keys / 4;
        Ok(Self {
            scores: device.halves(scores, stride)?,
            shares: device.halves(scores, stride)?,
            sums: device.singles(HEADS / 4, stride)?,
            context: device.halves(WIDTH / 4, stride)?,
        })
    }

    pub fn bytes(&self) -> usize {
        [&self.scores, &self.shares, &self.sums, &self.context].map(Buffer::size).iter().sum()
    }
}

fn step<'a>(
    kernel: &'a Kernel,
    bindings: Vec<Binding<'a>>,
    push: Push,
    invocations: usize,
    products: usize,
) -> Dispatch<'a> {
    Dispatch { kernel, bindings, push, workgroups: [invocations.div_ceil(WORKGROUP) as u32, 1, 1], products }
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
    multiply(&kernels.linear[active as usize], x, layer, y, axis, false)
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
    multiply(&kernels.linear_add, x, layer, y, axis, add)
}

fn multiply<'a>(
    kernel: &'a Kernel,
    x: &'a Buffer,
    layer: &'a GpuLayer,
    y: &'a Buffer,
    axis: Axis,
    add: bool,
) -> Dispatch<'a> {
    let bindings = vec![AllTexels(x), Binding::Texels(&layer.weights), AllStorage(&layer.bias), AllStorage(y)];
    let push = Push { flag: add.into(), ..axis.push(layer.outputs, layer.inputs) };
    step(kernel, bindings, push, axis.stride / STEPS * layer.outputs, layer.inputs)
}

/// `y = conv(x)`, or with `add` `y += conv(x)`, from halves to singles. Looks `back` steps back, where the end of the clip
/// lies in `tail`, or else zeros.
#[expect(clippy::too_many_arguments, reason = "one for each part of the step")]
pub fn causal<'a>(
    kernels: &'a Kernels,
    x: &'a Buffer,
    layer: &'a GpuLayer,
    tail: Option<&'a Buffer>,
    y: &'a Buffer,
    axis: Axis,
    back: usize,
    add: bool,
) -> Dispatch<'a> {
    let kernel = TAPS.iter().position(|taps| *taps == layer.taps).expect("a convolution that has a shader");
    // Something must be bound where there is no tail.
    let bindings = vec![
        AllTexels(x),
        Binding::Texels(&layer.weights),
        AllTexels(tail.unwrap_or(x)),
        AllStorage(&layer.bias),
        AllStorage(y),
    ];
    let flag = i32::from(tail.is_some()) | (2 * i32::from(add));
    let push = Push { pad: back as i32, flag, ..axis.push(layer.outputs, layer.inputs) };
    let invocations = axis.stride / STEPS * layer.outputs;
    step(&kernels.causal[kernel], bindings, push, invocations, layer.inputs * layer.taps)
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
    let bindings = [x, &norm.gain, &norm.offset, extra_or_any, y].map(AllStorage).into();
    let push = Push { flag: extra.is_some().into(), slope: norm.least, ..axis.push(norm.groups, norm.groups) };
    step(&kernels.norm[kind as usize], bindings, push, axis.stride, 0)
}

/// From singles to halves.
pub fn halve<'a>(
    kernels: &'a Kernels,
    from: (&'a Buffer, Place),
    to: (&'a Buffer, Place),
    what: Stretch,
) -> Dispatch<'a> {
    copy_with(&kernels.copy, from, to, what)
}

/// From halves to halves.
pub fn copy<'a>(
    kernels: &'a Kernels,
    from: (&'a Buffer, Place),
    to: (&'a Buffer, Place),
    what: Stretch,
) -> Dispatch<'a> {
    copy_with(&kernels.copy_halves, from, to, what)
}

fn copy_with<'a>(
    kernel: &'a Kernel,
    (x, from): (&'a Buffer, Place),
    (y, to): (&'a Buffer, Place),
    what: Stretch,
) -> Dispatch<'a> {
    let push = Push {
        len: what.len as i32,
        groups: what.padded as i32,
        inputs: what.groups as i32,
        flag: what.twice.into(),
        slope: what.slope,
        pad: from.step as i32,
        taps: from.group as i32,
        input_stride: from.stride as i32,
        dilation: to.step as i32,
        outputs: to.group as i32,
        stride: to.stride as i32,
        ..Push::default()
    };
    step(kernel, [x, y].map(AllStorage).into(), push, what.padded * what.groups, 0)
}

/// The attention's result goes to [`AttentionRoom::context`]. `projected` has queries, keys and values; `stored` the
/// clip's keys and values, or if it has none, anything that shaders can read as halves.
pub fn attend<'a>(
    kernels: &'a Kernels,
    projected: &'a Buffer,
    stored: &'a Buffer,
    distances: Option<&'a Distances>,
    room: &'a AttentionRoom,
    axis: Axis,
    heads: Heads,
) -> [Dispatch<'a>; 3] {
    let (groups, all) = (WIDTH / 4, heads.clip + axis.stride);
    debug_assert!(heads.clip.is_multiple_of(4) && heads.keys <= all);
    let push = Push {
        input_stride: heads.clip as i32,
        groups: heads.keys as i32,
        heads: HEADS as i32,
        scale: 1.0 / (HEAD as f32).sqrt(),
        ..axis.push(groups, groups)
    };
    let mut scores_push = push;
    let mut bindings = vec![AllTexels(projected), AllTexels(stored), AllStorage(&room.scores)];
    let (kernel, products) = match distances {
        None => (&kernels.scores, all / 4),
        Some(distances) => {
            assert!(distances.reach >= all, "the table of the distances is too short");
            bindings.extend([AllTexels(&distances.table), AllStorage(&distances.biases)]);
            (scores_push.pad, scores_push.taps) = (distances.reach as i32, distances.stride as i32);
            (&kernels.scores_relative, 2 * (all / 4))
        }
    };
    let softmax = [&room.scores, &room.shares, &room.sums].map(AllStorage).into();
    let context = vec![
        AllTexels(projected),
        AllTexels(stored),
        AllTexels(&room.shares),
        AllStorage(&room.sums),
        AllStorage(&room.context),
    ];
    [
        step(kernel, bindings, scores_push, axis.stride / STEPS * (all / 4) * HEADS, products),
        step(&kernels.softmax, softmax, push, axis.stride * HEADS, all * HEADS / groups / 4),
        step(&kernels.context, context, push, axis.stride / STEPS * groups, all / 4),
    ]
}

/// Writes a tensor in halves from group `first` of four channels on, with zeros past its end.
pub fn write(rt: &mut Runtime, x: &Tensor, buffer: &mut Buffer, first: usize, stride: usize) {
    let groups = buffer.halves_mut().chunks_exact_mut(4 * stride);
    let mut groups: Vec<_> = groups.skip(first).take(x.channels().div_ceil(4)).collect();
    rt.pool.for_each_mut(&mut groups, |group, out| {
        let rows: [Option<&[f32]>; 4] =
            std::array::from_fn(|c| (4 * group + c < x.channels()).then(|| x.row(4 * group + c)));
        for (t, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let four = rows.map(|row| row.and_then(|row| row.get(t)).copied().unwrap_or(0.0));
            half::from_singles(&four, out);
        }
    });
}

/// Reads singles from step `first` on.
pub fn read(rt: &mut Runtime, buffer: &mut Buffer, first: usize, stride: usize, x: &mut Tensor) {
    let from = buffer.singles();
    rt.pool.for_each_row(x, |c, row| {
        let group = &from[4 * (c / 4 * stride + first)..][..4 * row.len()];
        row.iter_mut().zip(group.as_chunks::<4>().0).for_each(|(x, group)| *x = group[c % 4]);
    });
}

#[cfg(test)]
pub mod tests;
