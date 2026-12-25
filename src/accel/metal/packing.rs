//! The weights and parameters of a model, in the layout that the kernels take.
use super::device::{Buffer, Gpu, ALIGNMENT};
use super::{GpuBlock, GpuConv, GpuDecoder, GpuResidualBlock, GpuStage, Shape, CHANNELS, HALO, TILE, WIDTH};
use crate::accel::common::{layers, residual_blocks, RESIDUAL_SCALE};
use crate::check;
use crate::error::{Error, Result};
use crate::model::{ConvLayer, ResidualBlock, SnakeBlock, Stage, VocoderCore};
use crate::simd::F32x4;
use std::sync::Arc;

pub fn padded(channels: usize) -> usize {
    channels.next_multiple_of(CHANNELS)
}

impl Shape {
    pub fn of(conv: &ConvLayer) -> Self {
        let weights = conv.singles();
        Self { inputs: padded(weights.in_channels), outputs: padded(weights.out_channels), taps: weights.taps }
    }

    /// Output channels that one SIMD group computes: `WIDTH` of `conv` in `vocoder.metal`.
    pub fn width(self) -> usize {
        if self.outputs.is_multiple_of(WIDTH) {
            WIDTH
        } else {
            self.outputs
        }
    }

    pub fn name(self) -> String {
        format!("conv_{}_{}_{}", self.inputs, self.outputs, self.taps)
    }
}

/// Gathers the weights and parameters of a model for its two buffers.
#[derive(Default)]
pub struct Packer {
    weights: Vec<u16>,
    pub params: Vec<f32>,
    /// Of all convolutions, without duplicates.
    pub shapes: Vec<Shape>,
}

impl Packer {
    /// Without contents, but with room for these weights. A copy that grows leaves its old buffers with the system's
    /// allocator, see `tests/memory.rs`.
    pub fn with_room_for<'a>(convs: impl Iterator<Item = &'a ConvLayer>) -> Self {
        let room = |conv| {
            let Shape { inputs, outputs, taps } = Shape::of(conv);
            inputs * outputs * taps + ALIGNMENT / size_of::<u16>()
        };
        Self { weights: Vec::with_capacity(convs.map(room).sum()), ..Self::default() }
    }

    /// Makes room at the next offset that a buffer can be bound at, and returns that in bytes.
    pub fn align<T: Copy + Default>(values: &mut Vec<T>) -> usize {
        values.resize(values.len().next_multiple_of(ALIGNMENT / size_of::<T>()), T::default());
        size_of_val(&**values)
    }

    pub fn conv(&mut self, conv: &ConvLayer, bias: Option<&[f32]>) -> GpuConv {
        self.scaled_conv(conv, bias, 1.0)
    }

    /// A convolution whose result is multiplied by `scale`.
    pub fn scaled_conv(&mut self, conv: &ConvLayer, bias: Option<&[f32]>, scale: f32) -> GpuConv {
        let shape = Shape::of(conv);
        let kernel = self.shapes.iter().position(|known| *known == shape).unwrap_or_else(|| {
            self.shapes.push(shape);
            self.shapes.len() - 1
        });
        let params = Self::align(&mut self.params);
        self.params.extend(bias.unwrap_or_default().iter().map(|b| scale * b));
        self.params.resize(params / 4 + shape.outputs, 0.0);

        let weights = Self::align(&mut self.weights);
        let from = conv.singles();
        self.weights.resize(weights / 2 + shape.taps * shape.inputs * shape.outputs, 0);
        // Mini and Kokoro have 48 million of them in the decoder, so this converts four at a time.
        for (k, tap) in self.weights[weights / 2..].chunks_exact_mut(shape.inputs * shape.outputs).enumerate() {
            for (i, row) in tap.chunks_exact_mut(shape.outputs).take(from.in_channels).enumerate() {
                for (group, halves) in row.as_chunks_mut().0.iter_mut().take(from.out_channels.div_ceil(4)).enumerate()
                {
                    *halves = (F32x4::load(from.four(group, i, k)) * F32x4::splat(scale)).to_half();
                }
            }
        }
        GpuConv { kernel, shape, weights, params }
    }

    /// The weights, in half precision, and the parameters.
    pub fn upload(&self, gpu: &Arc<Gpu>) -> Result<(Buffer, Buffer)> {
        let mut weights = gpu.buffer(size_of_val(&*self.weights))?;
        weights.halves_mut()[..self.weights.len()].copy_from_slice(&self.weights);
        let mut params = gpu.buffer(size_of_val(&*self.params))?;
        params.singles_mut()[..self.params.len()].copy_from_slice(&self.params);
        Ok((weights, params))
    }

    fn block(&mut self, block: &SnakeBlock) -> Result<GpuBlock> {
        let layers = layers(block).map(|(layer, dilation)| {
            let bias = layer.conv.singles().bias;
            let conv = self.conv(&layer.conv, bias);
            let channels = conv.shape.outputs;
            check!(
                layer.alpha.len() == channels && conv.shape.inputs == channels,
                "channels that the GPU cannot group"
            );
            check!((conv.shape.taps - 1) * dilation / 2 + TILE <= HALO, "a convolution reaches too far for the GPU");
            self.params.extend(&*layer.alpha);
            // The gain and offset come later, with the style.
            self.params.resize(conv.params / 4 + 4 * channels, 0.0);
            Ok((conv, dilation))
        });
        Ok(GpuBlock { layers: layers.collect::<Result<_>>()? })
    }
}

impl GpuDecoder {
    pub fn new(core: &VocoderCore, packer: &mut Packer) -> Result<Self> {
        let blocks = residual_blocks(core).map(|block| GpuResidualBlock::new(block, packer));
        let blocks = blocks.collect::<Result<Vec<_>>>()?;
        // The channels that join each block are put behind the outputs of the one before.
        let fills_groups = core.decoder.encode.conv2.singles().out_channels.is_multiple_of(CHANNELS);
        check!(fills_groups && is_chain(&blocks), "no kernels for this decoder");
        let channels = most_channels(&blocks);
        let mut per_channel = |values: &[f32]| {
            let at = Packer::align(&mut packer.params);
            packer.params.extend((0..channels / 4).flat_map(|_| values.iter().flat_map(|&value| [value; 4])));
            at
        };
        Ok(Self { identity: per_channel(&[1.0, 0.0]), repeat: per_channel(&[0.0, 1.0, 1.0, 0.0]), blocks })
    }
}

/// Whether these blocks can be run as [`Recorder::decoder`] does it.
fn is_chain(blocks: &[GpuResidualBlock]) -> bool {
    let leaves_room = |pair: &[GpuResidualBlock]| {
        let [own, next] = [&pair[0].conv2.shape, &pair[1].conv1.shape];
        own.outputs == blocks[0].conv2.shape.outputs && own.outputs < next.inputs
    };
    let doubles = |block: &GpuResidualBlock| block.upsample.is_some();
    let doubles_last = blocks.split_last().is_some_and(|(last, rest)| doubles(last) && !rest.iter().any(doubles));
    doubles_last && blocks.windows(2).all(leaves_room)
}

/// The most that any signal in these blocks has.
pub fn most_channels(blocks: &[GpuResidualBlock]) -> usize {
    blocks.iter().map(|block| block.conv1.shape.inputs.max(block.conv2.shape.outputs)).max().unwrap_or(0)
}

impl GpuResidualBlock {
    fn new(block: &ResidualBlock, packer: &mut Packer) -> Result<Self> {
        let Some(shortcut) = &block.shortcut else {
            return Err(Error::new("no kernels for a residual block without a shortcut"));
        };
        let mut conv = |conv: &ConvLayer, scale| packer.scaled_conv(conv, conv.singles().bias, scale);
        let conv1 = conv(&block.conv1, 1.0);
        let conv2 = conv(&block.conv2, RESIDUAL_SCALE);
        let shortcut = conv(shortcut, RESIDUAL_SCALE);
        // The style fills these in.
        let mut norm = |channels: usize| {
            let at = Packer::align(&mut packer.params);
            packer.params.resize(at / 4 + 4 * channels, 0.0);
            at
        };
        let (norm1, norm2) = (norm(conv1.shape.inputs), norm(conv2.shape.inputs));
        let upsample = block.upsample.as_ref().map(|(weights, bias)| {
            let value = |c: usize, k: usize| if k < 3 { weights.get(3 * c + k) } else { bias.get(c) };
            let at = Packer::align(&mut packer.params);
            let order = (0..conv1.shape.inputs / 4).flat_map(|c| (0..16).map(move |i| (4 * c + i % 4, i / 4)));
            packer.params.extend(order.map(|(c, k)| value(c, k).copied().unwrap_or(0.0)));
            at
        });
        Ok(Self { norm1, upsample, conv1, norm2, conv2, shortcut })
    }
}

impl GpuStage {
    pub fn new(stage: &Stage, packer: &mut Packer) -> Result<Self> {
        let excitation = packer.conv(&stage.excitation, stage.excitation.singles().bias);
        let phases = stage.upsample.phases.iter();
        Ok(Self {
            channels: excitation.shape.outputs,
            excitation,
            excitation_block: packer.block(&stage.excitation_block)?,
            upsample: phases.map(|phase| packer.conv(phase, Some(&stage.upsample.bias))).collect(),
            blocks: stage.blocks.iter().map(|block| packer.block(block)).collect::<Result<_>>()?,
        })
    }

    /// In the same order as [`blocks`].
    pub fn blocks(&self) -> impl Iterator<Item = &GpuBlock> {
        [&self.excitation_block].into_iter().chain(&self.blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{rows, MetalVocoder, Sizes, ROWS};
    use super::*;
    use crate::accel::job::VocoderJob;
    use crate::accel::self_test::made_up_inputs;
    use crate::accel::tests::model;
    use crate::model::Runtime;

    /// Residual blocks with these channels: the first one's inputs, and what each puts out.
    fn chain(inputs: usize, outputs: &[usize]) -> Vec<GpuResidualBlock> {
        let conv = |inputs, outputs, taps| GpuConv {
            kernel: 0,
            shape: Shape { inputs: padded(inputs), outputs: padded(outputs), taps },
            weights: 0,
            params: 0,
        };
        let block = |(i, &out): (usize, &usize)| {
            let inputs = if i == 0 { inputs } else { outputs[i - 1] + 66 };
            GpuResidualBlock {
                norm1: 0,
                upsample: (i + 1 == outputs.len()).then_some(0),
                conv1: conv(inputs, out, 3),
                norm2: 0,
                conv2: conv(out, out, 3),
                shortcut: conv(inputs, out, 1),
            }
        };
        outputs.iter().enumerate().map(block).collect()
    }

    #[test]
    fn only_a_decoder_that_the_recorder_can_run_is_accepted() {
        assert!(is_chain(&chain(258, &[64, 64, 64, 64, 1024])), "the last may put out anything");
        assert!(!is_chain(&chain(258, &[64, 80, 64, 64, 64])), "the relay has one place for what joins");
        let mut blocks = chain(258, &[64, 64, 64]);
        blocks[1].conv1.shape.inputs = 64;
        assert!(!is_chain(&blocks), "no room for what joins");
        blocks = chain(258, &[64, 64, 64]);
        blocks[1].upsample = Some(0);
        assert!(!is_chain(&blocks), "doubles twice");
        assert!(!is_chain(&[]));
    }

    /// No such model exists, but a file may ask for it.
    #[test]
    fn a_decoder_that_widens_at_the_end_gets_large_enough_buffers() {
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        let Ok(mut backend) = MetalVocoder::new(core) else { return };
        let rt = &mut Runtime::new(1).unwrap();
        backend.plan.decoder.blocks = chain(258, &[64, 64, 64, 64, 1024]);
        for frames in [1, 4, 129] {
            let inputs = made_up_inputs(rt, core, frames, 3);
            let sizes = Sizes::new(&backend.plan, &inputs);
            assert!(sizes.affine >= 8 * 1024 && sizes.moments >= 8 * 1024 * (2 * frames).div_ceil(ROWS));
            assert!(sizes.signal >= 4 * 1024 * rows(2 * frames) && sizes.activated >= 2 * 1024 * rows(2 * frames));
        }
    }
}
