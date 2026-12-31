//! What a voice is like, for the sound part: 3D-Speaker's CAM++, convolutions and then the average over time.
use super::super::layers::Layer;
use crate::error::Result;
use crate::kernels::{sigmoid, Residual};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::{View, Weights};

/// Channels of the convolutions over bands and time.
const CHANNELS: usize = 32;
const BANDS: usize = 80;
/// Channels that each layer of a dense block adds.
const GROWTH: usize = 32;
/// Layers and dilation of the dense blocks.
const BLOCKS: [(usize, usize); 3] = [(12, 1), (24, 2), (16, 2)];
/// Steps that share what they know of their surroundings.
const SEGMENT: usize = 100;

pub(super) struct Campplus {
    first: Conv2d,
    pairs: Vec<Pair>,
    last: Conv2d,
    halve: (Layer, Norm),
    /// Dense layers, and then one that halves the channels.
    blocks: Vec<(Vec<Dense>, Norm, Layer)>,
    norm: Norm,
    out: (Layer, Norm),
}

/// A batch normalisation whose statistics are known.
struct Norm {
    gain: View<f32>,
    offset: View<f32>,
}

/// A convolution over three bands, or one, and as many steps.
struct Conv2d {
    /// Its inputs are the channels of all these bands.
    layer: Layer,
    norm: Norm,
    /// From one band to the next.
    stride: usize,
}

struct Pair {
    first: Conv2d,
    second: Conv2d,
    shortcut: Option<Conv2d>,
}

struct Dense {
    norm: Norm,
    narrow: Layer,
    inner_norm: Norm,
    local: Layer,
    context: [Layer; 2],
}

impl Campplus {
    pub fn new(weights: &Weights) -> Result<Self> {
        let norm = |name: &str, channels: usize| {
            let part = |part: &str| weights.f32(&format!("campplus.{name}.{part}"), channels);
            Ok::<_, crate::error::Error>(Norm { gain: part("gain")?, offset: part("offset")? })
        };
        let layer = |name: &str, shape: [usize; 3]| Layer::new(weights, &format!("campplus.{name}"), shape);
        let conv = |name: &str, norm_name: &str, inputs: usize, taps: usize, stride: usize| -> Result<_> {
            let layer = layer(&format!("head.{name}"), [CHANNELS, taps * inputs, taps])?;
            Ok(Conv2d { layer, norm: norm(&format!("head.{norm_name}"), CHANNELS)?, stride })
        };
        let pair = |i: usize| -> Result<_> {
            let (name, stride) = (format!("layer{}.{}", i / 2 + 1, i % 2), 2 - i % 2);
            let part = |conv_name: &str, norm: &str, taps, stride| {
                conv(&format!("{name}.{conv_name}"), &format!("{name}.{norm}"), CHANNELS, taps, stride)
            };
            Ok(Pair {
                first: part("conv1", "bn1", 3, stride)?,
                second: part("conv2", "bn2", 3, 1)?,
                shortcut: (stride > 1).then(|| part("shortcut.0", "shortcut.1", 1, stride)).transpose()?,
            })
        };
        let dense = |name: String, channels: usize| -> Result<_> {
            let layer = |part: &str, shape| layer(&format!("{name}.{part}"), shape);
            Ok(Dense {
                norm: norm(&format!("{name}.nonlinear1.batchnorm"), channels)?,
                narrow: layer("linear1", [4 * GROWTH, channels, 1])?,
                inner_norm: norm(&format!("{name}.nonlinear2.batchnorm"), 4 * GROWTH)?,
                local: layer("cam_layer.linear_local", [GROWTH, 4 * GROWTH, 3])?,
                context: [
                    layer("cam_layer.linear1", [2 * GROWTH, 4 * GROWTH, 1])?,
                    layer("cam_layer.linear2", [GROWTH, 2 * GROWTH, 1])?,
                ],
            })
        };
        let mut channels = 4 * GROWTH;
        let mut blocks = Vec::new();
        for (i, (layers, _)) in (1..).zip(BLOCKS) {
            let name = |n: usize| format!("xvector.block{i}.tdnnd{}", n + 1);
            let all = (0..layers).map(|n| dense(name(n), channels + n * GROWTH)).collect::<Result<_>>()?;
            channels += layers * GROWTH;
            let norm = norm(&format!("xvector.transit{i}.nonlinear.batchnorm"), channels)?;
            blocks.push((all, norm, layer(&format!("xvector.transit{i}.linear"), [channels / 2, channels, 1])?));
            channels /= 2;
        }
        Ok(Self {
            first: conv("conv1", "bn1", 1, 3, 1)?,
            pairs: (0..4).map(pair).collect::<Result<_>>()?,
            last: conv("conv2", "bn2", CHANNELS, 3, 2)?,
            halve: (
                layer("xvector.tdnn.linear", [4 * GROWTH, CHANNELS * BANDS / 8, 5])?,
                norm("xvector.tdnn.nonlinear.batchnorm", 4 * GROWTH)?,
            ),
            blocks,
            norm: norm("xvector.out_nonlinear.batchnorm", channels)?,
            out: (
                layer("xvector.dense.linear", [192, 2 * channels, 1])?,
                norm("xvector.dense.nonlinear.batchnorm", 192)?,
            ),
        })
    }

    pub fn run(&self, rt: &mut Runtime, mel: &Tensor) -> Vec<f32> {
        let mut x = self.first.run(rt, mel);
        relu(rt, &mut x);
        for pair in &self.pairs {
            x = pair.run(rt, x);
        }
        x = self.last.run(rt, &x);
        relu(rt, &mut x);
        // From here on every channel has bands of its own.
        let bands = x.channels() / CHANNELS;
        x = Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |i, row| {
            row.copy_from_slice(x.row(i % bands * CHANNELS + i / bands));
        });
        rt.observe("campplus.head", &x);
        x = self.halve.0.every_second(rt, &x);
        self.halve.1.run(rt, &mut x);
        relu(rt, &mut x);
        rt.observe("campplus.tdnn", &x);
        for (i, ((layers, norm, narrow), (_, dilation))) in self.blocks.iter().zip(BLOCKS).enumerate() {
            for layer in layers {
                let more = layer.run(rt, &x, dilation);
                let mut all = Tensor::new(&rt.scratch, x.channels() + GROWTH, x.len());
                all.copy_rows(0, &x);
                all.copy_rows(x.channels(), &more);
                x = all;
            }
            norm.run(rt, &mut x);
            relu(rt, &mut x);
            x = along(rt, narrow, &x, 1);
            rt.observe(&format!("campplus.transit{}", i + 1), &x);
        }
        self.norm.run(rt, &mut x);
        relu(rt, &mut x);
        // Mean and standard deviation over time.
        let steps = x.len() as f64;
        let mean = |row: &[f32]| row.iter().map(|x| f64::from(*x)).sum::<f64>() / steps;
        let deviation = |row: &[f32]| {
            let mean = mean(row);
            (row.iter().map(|x| (f64::from(*x) - mean).powi(2)).sum::<f64>() / (steps - 1.0)).sqrt()
        };
        let channels = x.channels();
        let statistics = Tensor::from_rows(&rt.scratch, 2 * channels, 1, |i, y| {
            y[0] = if i < channels { mean(x.row(i)) } else { deviation(x.row(i - channels)) } as f32;
        });
        let mut voice = along(rt, &self.out.0, &statistics, 1);
        self.out.1.run(rt, &mut voice);
        voice.rows().map(|row| row[0]).collect()
    }
}

impl Norm {
    /// The rows are the channels, once or for one band after the other.
    fn run(&self, rt: &mut Runtime, x: &mut Tensor) {
        rt.pool.for_each_row(x, |i, row| {
            let channel = i % self.gain.len();
            let (gain, offset) = (self.gain[channel], self.offset[channel]);
            row.iter_mut().for_each(|x| *x = *x * gain + offset);
        });
    }
}

fn relu(rt: &mut Runtime, x: &mut Tensor) {
    rt.pool.for_each_row(x, |_, row| row.iter_mut().for_each(|x| *x = x.max(0.0)));
}

/// A convolution over time, with as many steps as before.
fn along(rt: &mut Runtime, layer: &Layer, x: &Tensor, dilation: usize) -> Tensor {
    let mut y = Tensor::new(&rt.scratch, layer.shape()[0], x.len());
    layer.run(rt, x, &mut y, dilation, layer.taps() / 2 * dilation, Residual::None);
    y
}

impl Conv2d {
    /// The rows are the channels of the first band, then those of the second, and so on. The bands next to a band are
    /// just more channels for a convolution over time.
    fn run(&self, rt: &mut Runtime, x: &Tensor) -> Tensor {
        let [outputs, inputs, taps] = self.layer.shape();
        let channels = inputs / taps;
        let bands = x.channels() / channels;
        let mut y = Tensor::new(&rt.scratch, bands.div_ceil(self.stride) * outputs, x.len());
        for (i, band) in (0..bands).step_by(self.stride).enumerate() {
            let near = Tensor::from_rows(&rt.scratch, inputs, x.len(), |c, row| {
                match (band * channels + c).checked_sub(taps / 2 * channels).filter(|c| *c < x.channels()) {
                    Some(c) => row.copy_from_slice(x.row(c)),
                    None => row.fill(0.0),
                }
            });
            y.copy_rows(i * outputs, &along(rt, &self.layer, &near, 1));
        }
        self.norm.run(rt, &mut y);
        y
    }
}

impl Pair {
    fn run(&self, rt: &mut Runtime, x: Tensor) -> Tensor {
        let mut y = self.first.run(rt, &x);
        relu(rt, &mut y);
        y = self.second.run(rt, &y);
        let x = self.shortcut.as_ref().map(|shortcut| shortcut.run(rt, &x)).unwrap_or(x);
        rt.pool.for_each_row(&mut y, |c, row| row.iter_mut().zip(x.row(c)).for_each(|(y, x)| *y = (*y + x).max(0.0)));
        y
    }
}

impl Dense {
    fn run(&self, rt: &mut Runtime, x: &Tensor, dilation: usize) -> Tensor {
        let mut normed = Tensor::new(&rt.scratch, x.channels(), x.len());
        normed.copy_rows(0, x);
        self.norm.run(rt, &mut normed);
        relu(rt, &mut normed);
        let mut x = along(rt, &self.narrow, &normed, 1);
        self.inner_norm.run(rt, &mut x);
        relu(rt, &mut x);
        // Each segment knows its own mean and that of everything.
        let context = Tensor::from_rows(&rt.scratch, x.channels(), x.len().div_ceil(SEGMENT), |c, row| {
            let mean = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
            let all = mean(x.row(c));
            row.iter_mut().zip(x.row(c).chunks(SEGMENT)).for_each(|(y, segment)| *y = all + mean(segment));
        });
        let mut context = along(rt, &self.context[0], &context, 1);
        relu(rt, &mut context);
        let context = along(rt, &self.context[1], &context, 1);
        let mut y = along(rt, &self.local, &x, dilation);
        for (y, context) in y.rows_mut().zip(context.rows()) {
            for (segment, context) in y.chunks_mut(SEGMENT).zip(context) {
                let gate = sigmoid(*context);
                segment.iter_mut().for_each(|y| *y *= gate);
            }
        }
        y
    }
}
