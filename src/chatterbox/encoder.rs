//! From speech tokens to a first idea of the spectrogram, with two frames for each token.
use super::attention::{Relative, HEAD, HEADS, WIDTH};
use super::layers::{Context, Layer, Norm, Transformer};
use super::voice::{BANDS, SOUNDS};
use crate::error::Result;
use crate::kernels::{leaky_relu, Residual};
use crate::runtime::Runtime;
use crate::tensor::{Scratch, Tensor};
use crate::weights::{View, Weights};
use std::sync::{Mutex, PoisonError};

/// Steps that the first convolution looks ahead.
const AHEAD: usize = 3;
/// Layers before and after the steps are doubled.
pub(super) const LAYERS: [usize; 2] = [6, 4];
/// Tables for distances are made for this many tokens at least, enough for pieces of 15 seconds, and then for a
/// multiple of [`REACH_STEP`].
const REACH: usize = 768;
const REACH_STEP: usize = 256;

pub(super) struct Encoder {
    embedding: View<f32>,
    pub(super) embed: [(Layer, Norm); 2],
    pub(super) ahead: [Layer; 2],
    pub(super) layers: Vec<(Transformer, Heads)>,
    pub(super) double: Layer,
    pub(super) norm: Norm,
    pub(super) project: Layer,
    distances: Mutex<Distances>,
}

/// What a layer needs for [`Relative`] scores.
pub(super) struct Heads {
    project: Layer,
    pub(super) biases: [View<f32>; 2],
}

/// The tables of all layers.
#[derive(Default)]
pub(super) struct Distances {
    /// Tokens they are made for.
    pub(super) reach: usize,
    pub(super) tables: Vec<Tensor>,
}

impl Encoder {
    pub fn new(weights: &Weights) -> Result<Self> {
        const NAME: &str = "flow.encoder";
        let embed = |name: &str| -> Result<_> {
            let name = format!("{NAME}.{name}.out");
            let layer = Layer::new(weights, &format!("{name}.0"), [WIDTH, WIDTH, 1])?;
            Ok((layer, Norm::new(weights, &format!("{name}.1"), WIDTH, 1e-5)?))
        };
        let layer = |name: String| {
            let linear = |part: &str, [outputs, inputs]: [usize; 2]| {
                Layer::new(weights, &format!("{name}.{part}"), [outputs, inputs, 1])
            };
            let bias = |part: &str| weights.f32(&format!("{name}.self_attn.pos_bias_{part}"), WIDTH);
            let transformer = Transformer {
                norm: Norm::new(weights, &format!("{name}.norm_mha"), WIDTH, 1e-12)?,
                projections: linear("self_attn.qkv", [3 * WIDTH, WIDTH])?,
                out: linear("self_attn.linear_out", [WIDTH, WIDTH])?,
                inner_norm: Norm::new(weights, &format!("{name}.norm_ff"), WIDTH, 1e-12)?,
                inner: linear("feed_forward.w_1", [4 * WIDTH, WIDTH])?,
                inner_out: linear("feed_forward.w_2", [WIDTH, 4 * WIDTH])?,
            };
            let project = linear("self_attn.linear_pos", [WIDTH, WIDTH])?;
            Ok((transformer, Heads { project, biases: [bias("u")?, bias("v")?] }))
        };
        let names = |kind: &'static str, count| (0..count).map(move |i| format!("{NAME}.{kind}.{i}"));
        let ahead =
            |i: usize, taps| Layer::new(weights, &format!("{NAME}.pre_lookahead_layer.conv{i}"), [WIDTH, WIDTH, taps]);
        Ok(Self {
            embedding: weights.f32("flow.input_embedding.weight", SOUNDS as usize * WIDTH)?,
            embed: [embed("embed")?, embed("up_embed")?],
            ahead: [ahead(1, AHEAD + 1)?, ahead(2, 3)?],
            layers: names("encoders", LAYERS[0])
                .chain(names("up_encoders", LAYERS[1]))
                .map(layer)
                .collect::<Result<_>>()?,
            double: Layer::new(weights, &format!("{NAME}.up_layer.conv"), [WIDTH, WIDTH, 5])?,
            norm: Norm::new(weights, &format!("{NAME}.after_norm"), WIDTH, 1e-5)?,
            project: Layer::new(weights, "flow.encoder_proj", [BANDS, WIDTH, 1])?,
            distances: Mutex::default(),
        })
    }

    /// Tokens that the tables of the distances are made for now.
    #[cfg(test)]
    pub fn reach(&self) -> usize {
        self.distances.lock().unwrap_or_else(PoisonError::into_inner).reach
    }

    /// Drops the tables of the distances, 44 MB and more. They are made again when needed.
    pub fn trim(&mut self) {
        *self.distances.get_mut().unwrap_or_else(PoisonError::into_inner) = Distances::default();
    }

    /// `[BANDS][2 * tokens]`. `before` tokens came earlier and are in the context's past.
    pub fn run(&self, cx: &mut Context, tokens: &[u32], before: usize) -> Tensor {
        let mut distances = self.distances.lock().unwrap_or_else(PoisonError::into_inner);
        // Also when they are longer than needed: those for 40 seconds take 73 MB instead of 44.
        let reach = (before + tokens.len()).next_multiple_of(REACH_STEP).max(REACH);
        if distances.reach != reach {
            // The old ones go first.
            *distances = Distances::default();
            *distances = self.distances(cx.rt, reach);
        }
        let x = self.vectors(cx.rt, tokens);
        let x = self.embed(cx, 0, &x);
        cx.rt.observe("encoder.embedded", &x);
        let mut y = Tensor::new(&cx.rt.scratch, WIDTH, x.len());
        self.ahead[0].run(cx.rt, &x, &mut y, 1, 0, Residual::None);
        leaky_relu(&mut cx.rt.pool, &mut y, 0.01);
        let mut x = self.ahead[1].causal(cx, &y, Residual::Add(&x));
        drop(y);
        cx.rt.observe("encoder.ahead", &x);
        for (i, name) in (0..LAYERS[0]).zip(["encoder.first", "", "", "", "", "encoder.sixth"]) {
            x = self.layer(cx, i, &x, &distances.tables[i], distances.reach);
            cx.rt.observe(name, &x);
        }
        let twice = Tensor::from_rows(&cx.rt.scratch, WIDTH, 2 * x.len(), |c, row| {
            row.as_chunks_mut::<2>().0.iter_mut().zip(x.row(c)).for_each(|(pair, x)| *pair = [*x; 2]);
        });
        cx.double();
        x = self.double.causal(cx, &twice, Residual::None);
        drop(twice);
        x = self.embed(cx, 1, &x);
        cx.rt.observe("encoder.doubled", &x);
        for i in LAYERS[0]..self.layers.len() {
            x = self.layer(cx, i, &x, &distances.tables[i], 2 * distances.reach);
        }
        cx.rt.observe("encoder.last", &x);
        self.norm.run(cx.rt, &mut x);
        let x = self.project.causal(cx, &x, Residual::None);
        cx.rt.observe("encoded", &x);
        x
    }

    /// The vector of each token.
    pub(super) fn vectors(&self, rt: &Runtime, tokens: &[u32]) -> Tensor {
        Tensor::from_rows(&rt.scratch, WIDTH, tokens.len(), |c, row| {
            row.iter_mut().zip(tokens).for_each(|(x, token)| *x = self.embedding[*token as usize * WIDTH + c]);
        })
    }

    fn embed(&self, cx: &mut Context, i: usize, x: &Tensor) -> Tensor {
        let (layer, norm) = &self.embed[i];
        let mut x = layer.causal(cx, x, Residual::None);
        norm.run(cx.rt, &mut x);
        x.rows_mut().flatten().for_each(|x| *x *= embedding_scale());
        x
    }

    fn layer(&self, cx: &mut Context, i: usize, x: &Tensor, distances: &Tensor, reach: usize) -> Tensor {
        let (transformer, heads) = &self.layers[i];
        let biases = [&*heads.biases[0], &*heads.biases[1]];
        transformer.run(cx, x, Some(&Relative { distances, reach, biases }))
    }

    /// Every distance is a set of sines and cosines, which each layer projects in its own way.
    pub(super) fn distances(&self, rt: &mut Runtime, reach: usize) -> Distances {
        const { assert!(WIDTH == HEADS * HEAD) };
        let scratch = Scratch::new();
        let waves = |reach: usize| {
            Tensor::from_rows(&scratch, WIDTH, 2 * reach + 1, |c, row| {
                let frequency = (-((c / 2 * 2) as f64) * 10_000f64.ln() / WIDTH as f64).exp();
                for (i, x) in row.iter_mut().enumerate() {
                    let angle = (reach as f64 - i as f64) * frequency;
                    *x = if c % 2 == 0 { angle.sin() } else { angle.cos() } as f32;
                }
            })
        };
        let mut tables = Vec::new();
        for (layers, reach) in [(&self.layers[..LAYERS[0]], reach), (&self.layers[LAYERS[0]..], 2 * reach)] {
            let waves = waves(reach);
            for (_, heads) in layers {
                let mut table = Tensor::new(&scratch, WIDTH, waves.len());
                heads.project.run(rt, &waves, &mut table, 1, 0, Residual::None);
                tables.push(table);
            }
        }
        Distances { reach, tables }
    }
}

/// What the embeddings are multiplied by after their normalisation.
pub(super) fn embedding_scale() -> f32 {
    (WIDTH as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::super::decoder::tests::{check_stages, FP32};

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn encoder_matches_pytorch() {
        let stages = ["embedded", "ahead", "first", "sixth", "doubled", "last"].map(|stage| format!("encoder.{stage}"));
        let stages: Vec<_> = stages.iter().map(String::as_str).chain(["encoded"]).collect();
        check_stages(FP32, &["short", "medium"], &stages, 90.0);
    }
}
