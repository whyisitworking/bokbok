//! From sound to speech tokens, 25 a second: a transformer, and then eight digits that are 0, 1 or 2.
use super::super::layers::{Layer, Norm};
use crate::error::Result;
use crate::kernels::{attend, gelu_exact, Residual};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::{View, Weights};

const WIDTH: usize = 1280;
const HEAD: usize = 64;
const BANDS: usize = 128;
const LAYERS: usize = 6;
/// Steps that the memory of a layer sees at once, half of them ahead.
const MEMORY: usize = 31;

pub(super) struct SpeechTokenizer {
    /// Each halves the steps.
    halve: [Layer; 2],
    blocks: Vec<Block>,
    digits: Layer,
}

struct Block {
    norm: Norm,
    /// To queries, keys and values.
    projections: Layer,
    /// Of every channel, `[channel][step]`.
    memory: View<f32>,
    out: Layer,
    inner_norm: Norm,
    inner: Layer,
    inner_out: Layer,
}

impl SpeechTokenizer {
    pub fn new(weights: &Weights) -> Result<Self> {
        let block = |i: usize| {
            let name = |part: &str| format!("s3.encoder.blocks.{i}.{part}");
            let layer = |part: &str, outputs, inputs| Layer::new(weights, &name(part), [outputs, inputs, 1]);
            Ok(Block {
                norm: Norm::new(weights, &name("attn_ln"), WIDTH, 1e-5)?,
                projections: layer("attn.qkv", 3 * WIDTH, WIDTH)?,
                memory: weights.f32(&name("attn.fsmn_block"), WIDTH * MEMORY)?,
                out: layer("attn.out", WIDTH, WIDTH)?,
                inner_norm: Norm::new(weights, &name("mlp_ln"), WIDTH, 1e-5)?,
                inner: layer("mlp.0", 4 * WIDTH, WIDTH)?,
                inner_out: layer("mlp.2", WIDTH, 4 * WIDTH)?,
            })
        };
        Ok(Self {
            halve: [
                Layer::new(weights, "s3.encoder.conv1", [WIDTH, BANDS, 3])?,
                Layer::new(weights, "s3.encoder.conv2", [WIDTH, WIDTH, 3])?,
            ],
            blocks: (0..LAYERS).map(block).collect::<Result<_>>()?,
            digits: Layer::new(weights, "s3.quantizer._codebook.project_down", [8, WIDTH, 1])?,
        })
    }

    pub fn run(&self, rt: &mut Runtime, mel: &Tensor) -> Vec<u32> {
        let mut x = self.halve[0].every_second(rt, mel);
        gelu_exact(&mut rt.pool, &mut x);
        x = self.halve[1].every_second(rt, &x);
        gelu_exact(&mut rt.pool, &mut x);
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.run(rt, &x);
            rt.observe(&format!("s3.block.{i}"), &x);
        }
        let mut digits = Tensor::new(&rt.scratch, 8, x.len());
        self.digits.run(rt, &x, &mut digits, 1, 0, Residual::None);
        // The first digit counts least.
        let token = |step: usize| {
            digits.rows().collect::<Vec<_>>().iter().rev().fold(0, |token, row| {
                let digit = (row[step].tanh() * 0.999).round() + 1.0;
                3 * token + digit as u32
            })
        };
        (0..x.len()).map(token).collect()
    }
}

impl Block {
    fn run(&self, rt: &mut Runtime, x: &Tensor) -> Tensor {
        let layer = |rt: &mut Runtime, layer: &Layer, x: &Tensor, residual: Residual| {
            let mut y = Tensor::new(&rt.scratch, layer.shape()[0], x.len());
            layer.run(rt, x, &mut y, 1, 0, residual);
            y
        };
        let normed = self.norm.of(rt, x);
        let mut projected = layer(rt, &self.projections, &normed, Residual::None);
        drop(normed);
        rotate(rt, &mut projected);
        let context = attend(&mut rt.pool, &rt.scratch, &projected, WIDTH / HEAD);
        let mut x = layer(rt, &self.out, &context, Residual::Add(x));
        drop(context);
        rt.pool.for_each_row(&mut x, |c, row| {
            let (filter, values) = (&self.memory[c * MEMORY..][..MEMORY], projected.padded_row(2 * WIDTH + c));
            let values = &values[crate::tensor::PAD - MEMORY / 2..];
            for (step, x) in row.iter_mut().enumerate() {
                let near = &values[step..][..MEMORY];
                *x += near.iter().zip(filter).map(|(x, w)| x * w).sum::<f32>() + near[MEMORY / 2];
            }
        });
        drop(projected);
        let normed = self.inner_norm.of(rt, &x);
        let mut inner = layer(rt, &self.inner, &normed, Residual::None);
        drop(normed);
        gelu_exact(&mut rt.pool, &mut inner);
        layer(rt, &self.inner_out, &inner, Residual::Add(&x))
    }
}

/// Turns queries and keys by an angle that grows with the step, so that their products depend on how far apart they are.
fn rotate(rt: &mut Runtime, projected: &mut Tensor) {
    let mut heads: Vec<_> = projected.row_groups_mut(HEAD).take(2 * WIDTH / HEAD).collect();
    rt.pool.for_each_mut(&mut heads, |_, head| {
        let mut rows: Vec<_> = head.iter_mut().collect();
        let (left, right) = rows.split_at_mut(HEAD / 2);
        for (i, (left, right)) in left.iter_mut().zip(right).enumerate() {
            let speed = 10_000f64.powf(-2.0 * i as f64 / HEAD as f64);
            for (step, (x, y)) in left.iter_mut().zip(right.iter_mut()).enumerate() {
                let (sin, cos) = (step as f64 * speed).sin_cos();
                let (sin, cos) = (sin as f32, cos as f32);
                (*x, *y) = (*x * cos - *y * sin, *y * cos + *x * sin);
            }
        }
    });
}
