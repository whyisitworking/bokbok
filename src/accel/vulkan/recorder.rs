//! The steps of one run of the vocoder core.
use super::device::{Binding, Buffer, Dispatch, Kernel, Push};
use super::{
    stride, GpuBigConv, GpuBlock, GpuConv, GpuResidualBlock, GpuStage, VulkanVocoder, Work, GROUP_STEPS, WORKGROUP,
};
use crate::model::{ResidualBlock, OUTPUT_SLOPE, UPSAMPLE_SLOPE};
use std::ops::Range;

/// Lists the steps of one run.
pub struct Recorder<'a> {
    pub core: &'a VulkanVocoder,
    pub work: &'a Work,
    pub steps: Vec<Dispatch<'a>>,
}

impl<'a> Recorder<'a> {
    /// See [`crate::model::VocoderCore::decoder`]. From [`Work::front`] and [`Work::relay`] to [`Work::features`].
    pub fn decoder(&mut self, frames: usize) {
        let (work, blocks) = (self.work, &self.core.decoder.blocks);
        let mut from = &work.front;
        for (i, block) in blocks.iter().enumerate() {
            let to = if i + 1 < blocks.len() { &work.relay[i % 2] } else { &work.features };
            self.residual_block(block, from, to, frames);
            from = to;
        }
    }

    /// See [`ResidualBlock`]. `len` is that of the input.
    fn residual_block(&mut self, block: &'a GpuResidualBlock, from: &'a Buffer, to: &'a Buffer, len: usize) {
        let (core, work) = (self.core, self.work);
        let decoder = &core.decoder;
        let output_len = if block.upsample.is_some() { 2 * len } else { len };
        self.moments(from, block.inputs, len);
        self.affine(&block.norm1, block.inputs, len);

        let identity = Binding::Storage(&core.singles, decoder.identity.clone());
        let repeat = block.upsample.is_some().then_some(&decoder.repeat);
        self.leaky((from, len), identity, repeat, block.inputs, 1.0);
        self.big_conv(&block.shortcut, to, block.outputs, output_len, false);

        let affine = || Binding::AllStorage(&work.affine);
        self.leaky((from, len), affine(), block.upsample.as_ref(), block.inputs, ResidualBlock::SLOPE);
        self.big_conv(&block.conv1, &work.middle, block.outputs, output_len, false);
        self.affine(&block.norm2, block.outputs, output_len);
        self.leaky((&work.middle, output_len), affine(), None, block.outputs, ResidualBlock::SLOPE);
        self.big_conv(&block.conv2, to, block.outputs, output_len, true);
    }

    /// Activates into [`Work::activated`]. `double` has the weights for doubling the time axis, if that is to happen.
    fn leaky(
        &mut self,
        (from, len): (&'a Buffer, usize),
        affine: Binding<'a>,
        double: Option<&Range<usize>>,
        channels: usize,
        slope: f32,
    ) {
        let kernels = &self.core.kernels;
        let mut bindings = vec![Binding::AllStorage(from), affine, Binding::AllStorage(&self.work.activated)];
        bindings.extend(double.map(|weights| Binding::Storage(&self.core.singles, weights.clone())));
        let output_len = if double.is_some() { 2 * len } else { len };
        self.steps.push(Dispatch {
            kernel: if double.is_some() { &kernels.leaky_double } else { &kernels.leaky },
            bindings,
            push: Push { input_stride: stride(len) as i32, slope, ..shape(output_len, channels) },
            workgroups: workgroups(stride(output_len), channels),
            products: 0,
        });
    }

    /// From [`Work::activated`] to `to`, adding to what is there if `residual`. Leaves the result's moments.
    fn big_conv(&mut self, conv: &'a GpuBigConv, to: &'a Buffer, outputs: usize, len: usize, residual: bool) {
        let work = self.work;
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.big_convs[conv.conv].1,
            bindings: vec![
                Binding::AllTexels(&work.activated),
                Binding::Texels(&conv.weights),
                Binding::AllStorage(to),
                Binding::Storage(&self.core.singles, conv.bias.clone()),
                Binding::AllStorage(&work.moments),
            ],
            push: Push { dilation: 1, pad: (conv.taps / 2) as i32, flag: residual.into(), ..shape(len, outputs) },
            workgroups: [len.div_ceil(GROUP_STEPS) as u32, outputs as u32, 1],
            products: self.core.kernels.products(conv.conv),
        });
    }

    fn moments(&mut self, from: &'a Buffer, channels: usize, len: usize) {
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.moments,
            bindings: vec![Binding::AllStorage(from), Binding::AllStorage(&self.work.moments)],
            push: shape(len, channels),
            workgroups: [len.div_ceil(GROUP_STEPS) as u32, channels as u32, 1],
            products: 0,
        });
    }

    /// Folds [`Work::moments`] into [`Work::affine`]. `params` are bytes in [`VulkanVocoder::params`].
    fn affine(&mut self, params: &Range<usize>, channels: usize, len: usize) {
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.affine,
            bindings: vec![
                Binding::Storage(&self.core.params, params.clone()),
                Binding::AllStorage(&self.work.moments),
                Binding::AllStorage(&self.work.affine),
            ],
            push: Push { groups: len.div_ceil(GROUP_STEPS) as i32, ..shape(len, channels) },
            workgroups: [channels.div_ceil(WORKGROUP) as u32, 1, 1],
            products: 0,
        });
    }

    /// See [`Stage`](crate::model::Stage). `from` is the length of the input and as many buffers as there are
    /// streams, whose average it is.
    pub fn stage(
        &mut self,
        stage: &'a GpuStage,
        (input_len, from): (usize, &[&'a Buffer]),
        (excitation, excitation_len): (&'a Buffer, usize),
        len: usize,
        mirror: bool,
    ) {
        let (kernels, work) = (&self.core.kernels, self.work);
        let (stream, other) = (&work.streams[0], &work.streams[1]);
        self.average(&kernels.average_half, from, &work.activated_features, stage.inputs, input_len, UPSAMPLE_SLOPE);

        // The steering signal is made where the upsampled signal is added to it.
        self.conv(&stage.excitation, (excitation, excitation_len), stream, len, 0);
        self.block(&stage.excitation_block, stream, stage.channels, len);
        self.steps.push(Dispatch {
            kernel: &kernels.upsample,
            bindings: vec![
                Binding::AllTexels(&work.activated_features),
                Binding::Texels(&stage.upsample),
                Binding::Storage(&self.core.singles, stage.upsample_bias.clone()),
                Binding::AllStorage(stream),
                Binding::AllStorage(other),
            ],
            push: Push {
                inputs: stage.inputs as i32,
                input_stride: stride(input_len) as i32,
                taps: stage.rate as i32,
                pad: (stage.rate / 2) as i32,
                flag: mirror.into(),
                ..shape(len, stage.channels)
            },
            // One more step of the input than there is: the second half of its last filter.
            workgroups: [(input_len + 1).div_ceil(GROUP_STEPS) as u32, stage.channels as u32, stage.rate as u32],
            products: 2 * stage.inputs,
        });
        for copy in &work.streams[2..] {
            // The average of a signal with itself, and a leaky ReLU that does nothing.
            let same = vec![stream; work.streams.len()];
            self.average(&kernels.average, &same, copy, stage.channels, len, 1.0);
        }
        for (block, stream) in stage.blocks.iter().zip(&work.streams) {
            self.block(block, stream, stage.channels, len);
        }
    }

    /// The last convolution, from the streams to the spectrum.
    pub fn output(&mut self, len: usize) {
        let (work, conv) = (self.work, &self.core.spectrum);
        let average = &self.core.kernels.average;
        let streams: Vec<_> = work.streams.iter().collect();
        self.average(average, &streams, &work.middle, conv.inputs, len, OUTPUT_SLOPE);
        self.conv(conv, (&work.middle, len), &work.spectrum, len, conv.taps / 2);
    }

    /// See [`SnakeBlock`](crate::model::SnakeBlock). Works in place.
    fn block(&mut self, block: &'a GpuBlock, stream: &'a Buffer, channels: usize, len: usize) {
        let (work, kernels) = (self.work, &self.core.kernels);
        let groups = len.div_ceil(GROUP_STEPS);
        let push = Push { groups: groups as i32, ..shape(len, channels) };
        self.moments(stream, channels, len);
        for (i, layer) in block.layers.iter().enumerate() {
            let residual = i % 2 == 1;
            let (from, to) = if residual { (&work.middle, stream) } else { (stream, &work.middle) };
            let params = || Binding::Storage(&self.core.params, layer.params.clone());
            self.affine(&layer.params, channels, len);
            self.steps.push(Dispatch {
                kernel: &kernels.snake,
                bindings: vec![
                    Binding::AllStorage(from),
                    params(),
                    Binding::AllStorage(&work.affine),
                    Binding::AllStorage(&work.activated),
                ],
                push,
                workgroups: workgroups(stride(len), channels),
                products: 0,
            });
            self.steps.push(Dispatch {
                kernel: &kernels.big_convs[block.conv].1,
                bindings: vec![
                    Binding::AllTexels(&work.activated),
                    Binding::Texels(&layer.weights),
                    Binding::AllStorage(to),
                    params(),
                    Binding::AllStorage(&work.moments),
                ],
                push: Push {
                    dilation: layer.dilation as i32,
                    pad: ((block.taps - 1) * layer.dilation / 2) as i32,
                    flag: residual.into(),
                    ..push
                },
                workgroups: [groups as u32, channels as u32, 1],
                products: kernels.products(block.conv),
            });
        }
    }

    fn average(
        &mut self,
        kernel: &'a Kernel,
        from: &[&'a Buffer],
        to: &'a Buffer,
        channels: usize,
        len: usize,
        slope: f32,
    ) {
        self.steps.push(Dispatch {
            kernel,
            // The shader has room for three, and does not look at the last if there are only two.
            bindings: vec![
                Binding::AllStorage(from[0]),
                Binding::AllStorage(from[1]),
                Binding::AllStorage(from[from.len() - 1]),
                Binding::AllStorage(to),
            ],
            push: Push { slope, ..shape(len, channels) },
            workgroups: workgroups(stride(len), channels),
            products: 0,
        });
    }

    fn conv(&mut self, conv: &GpuConv, (from, input_len): (&'a Buffer, usize), to: &'a Buffer, len: usize, pad: usize) {
        let singles = &self.core.singles;
        self.steps.push(Dispatch {
            kernel: &self.core.kernels.conv,
            bindings: vec![
                Binding::AllStorage(from),
                Binding::Storage(singles, conv.weights.clone()),
                Binding::Storage(singles, conv.bias.clone()),
                Binding::AllStorage(to),
            ],
            push: Push {
                inputs: conv.inputs as i32,
                input_stride: stride(input_len) as i32,
                taps: conv.taps as i32,
                pad: pad as i32,
                ..shape(len, conv.outputs)
            },
            workgroups: [len.div_ceil(GROUP_STEPS) as u32, conv.outputs as u32, 1],
            products: conv.inputs * conv.taps,
        });
    }
}

fn shape(len: usize, channels: usize) -> Push {
    Push { len: len as i32, stride: stride(len) as i32, outputs: channels as i32, ..Push::default() }
}

/// For shaders that compute one element per invocation.
fn workgroups(elements: usize, channels: usize) -> [u32; 3] {
    [elements.div_ceil(WORKGROUP) as u32, channels as u32, 1]
}
