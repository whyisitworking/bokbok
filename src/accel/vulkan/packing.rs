//! The weights and parameters of a model, in the layout that the shaders take.
use super::device::{Buffer, Gpu, Placement, ALIGNMENT};
use super::{
    ConvShape, GpuBigConv, GpuBlock, GpuConv, GpuDecoder, GpuLayer, GpuResidualBlock, GpuStage, Kernels, HALO,
};
use crate::accel::common::{blocks, layers, residual_blocks, RESIDUAL_SCALE};
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::half;
use crate::model::{ConvLayer, ResidualBlock, SnakeBlock, Stage, VocoderCore};
use crate::simd::F32x4;
use std::ops::Range;
use std::sync::Arc;

pub fn conv_shape(conv: &ConvLayer) -> ConvShape {
    let weights = conv.singles();
    [weights.in_channels.div_ceil(4), weights.taps]
}

/// Data gathered for one buffer, in parts that shaders can bind by themselves.
pub struct Packed<T> {
    pub data: Vec<T>,
}

impl<T> Default for Packed<T> {
    fn default() -> Self {
        Self { data: Vec::new() }
    }
}

impl<T: Copy + Default> Packed<T> {
    /// Appends a part and returns where it is, in bytes.
    pub fn push(&mut self, part: impl IntoIterator<Item = T>) -> Range<usize> {
        self.data.resize(self.data.len().next_multiple_of(ALIGNMENT / size_of::<T>()), T::default());
        let start = self.data.len();
        self.data.extend(part);
        start * size_of::<T>()..self.data.len() * size_of::<T>()
    }
}

impl Packed<f32> {
    /// Appends one value per channel, filled up to groups of four.
    pub fn push_channels(&mut self, values: &[f32]) -> Range<usize> {
        self.push(padded(values))
    }

    pub fn upload(&self, gpu: &Arc<Gpu>) -> Result<Buffer> {
        let mut buffer = gpu.buffer(size_of_val(&*self.data), Placement::Upload, false)?;
        buffer.singles_mut()[..self.data.len()].copy_from_slice(&self.data);
        Ok(buffer)
    }
}

impl Packed<u16> {
    /// Without parts, but with room for these weights. A copy that grows leaves its old buffers with the system's
    /// allocator, see `tests/memory.rs`.
    pub fn with_room_for<'a>(convs: impl Iterator<Item = &'a ConvLayer>) -> Self {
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
pub fn interleaved(conv: &ConvLayer) -> impl Iterator<Item = f32> + '_ {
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
pub struct ResidualPlan {
    conv1: Range<usize>,
    conv2: Range<usize>,
    shortcut: Option<Range<usize>>,
}

impl ResidualPlan {
    pub fn new(block: &ResidualBlock, halves: &mut Packed<u16>) -> Self {
        let mut push = |conv, scale| halves.push_weights(conv, scale);
        Self {
            conv1: push(&block.conv1, 1.0),
            conv2: push(&block.conv2, RESIDUAL_SCALE),
            shortcut: block.shortcut.as_ref().map(|conv| push(conv, RESIDUAL_SCALE)),
        }
    }
}

impl GpuDecoder {
    pub fn new(
        kernels: &Kernels,
        core: &VocoderCore,
        plans: &[ResidualPlan],
        weights: &Arc<Buffer>,
        singles: &mut Packed<f32>,
        params: &mut Packed<f32>,
    ) -> Result<Self> {
        let blocks = residual_blocks(core).zip(plans);
        let blocks = blocks.map(|(block, plan)| GpuResidualBlock::new(kernels, block, plan, weights, singles, params));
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
    pub fn channels(&self) -> usize {
        self.blocks.iter().map(|block| block.inputs.max(block.outputs)).max().unwrap_or(0)
    }
}

impl GpuResidualBlock {
    fn new(
        kernels: &Kernels,
        block: &ResidualBlock,
        plan: &ResidualPlan,
        weights: &Arc<Buffer>,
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
                weights: weights.texels(plan.clone())?,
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
pub struct StagePlan {
    upsample: Range<usize>,
    blocks: Vec<Vec<Range<usize>>>,
}

impl StagePlan {
    pub fn new(stage: &Stage, halves: &mut Packed<u16>) -> Self {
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
    pub fn new(
        kernels: &Kernels,
        stage: &Stage,
        plan: &StagePlan,
        weights: &Arc<Buffer>,
        singles: &mut Packed<f32>,
        params: &mut Packed<f32>,
    ) -> Result<Self> {
        let phase = stage.upsample.phases[0].singles();
        let mut block = |i: usize, block| GpuBlock::new(kernels, block, &plan.blocks[i], weights, params);
        Ok(Self {
            channels: phase.out_channels.div_ceil(4),
            inputs: phase.in_channels.div_ceil(4),
            rate: stage.upsample.phases.len(),
            excitation: GpuConv::new(&stage.excitation, singles),
            excitation_block: block(0, &stage.excitation_block)?,
            blocks: stage.blocks.iter().enumerate().map(|(i, snakes)| block(i + 1, snakes)).collect::<Result<_>>()?,
            upsample: weights.texels(plan.upsample.clone())?,
            upsample_bias: singles.push_channels(&stage.upsample.bias),
        })
    }

    /// In the same order as [`blocks`].
    pub fn blocks(&self) -> impl Iterator<Item = &GpuBlock> {
        [&self.excitation_block].into_iter().chain(&self.blocks)
    }
}

impl GpuBlock {
    fn new(
        kernels: &Kernels,
        block: &SnakeBlock,
        weights: &[Range<usize>],
        buffer: &Arc<Buffer>,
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
            Ok(GpuLayer { weights: buffer.texels(weights.clone())?, params, dilation })
        });
        Ok(Self {
            layers: layers.collect::<Result<_>>()?,
            conv: kernels.big_conv(conv_shape(&block.rounds[0].plain.conv))?,
            taps: block.kernel,
        })
    }
}

impl GpuConv {
    pub fn new(conv: &ConvLayer, singles: &mut Packed<f32>) -> Self {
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

#[cfg(test)]
mod tests {
    use super::*;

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
