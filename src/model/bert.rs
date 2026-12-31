//! The phoneme-level language model: an ALBERT, which applies one transformer layer over and over.
use super::layers::{ConvLayer, Loader};
use super::text_encoder::embed;
use super::Config;
use crate::error::Result;
use crate::kernels::{attend, gelu, layer_norm, Conv, Residual};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::View;

const EPS: f32 = 1e-12;

pub(crate) struct Bert {
    tokens: View<f32>,
    positions: View<f32>,
    segment: View<f32>,
    embedding_norm: (View<f32>, View<f32>),
    widen: ConvLayer,
    /// Queries, keys and values in one projection.
    pub projections: ConvLayer,
    pub attention_out: ConvLayer,
    pub attention_norm: (View<f32>, View<f32>),
    pub ffn_in: ConvLayer,
    pub ffn_out: ConvLayer,
    pub ffn_norm: (View<f32>, View<f32>),
    pub config: Config,
}

impl Bert {
    pub(super) fn load(loader: &Loader, config: &Config) -> Result<Self> {
        let (embedding, hidden, ffn) = (config.bert_embedding, config.bert_hidden, config.bert_ffn);
        Ok(Self {
            tokens: loader.values("word", config.vocabulary * embedding)?,
            positions: loader.values("pos", config.max_tokens * embedding)?,
            segment: loader.values("type", 2 * embedding)?,
            embedding_norm: loader.pair("emb_ln.g", "emb_ln.b", embedding)?,
            widen: loader.conv("map", [hidden, embedding, 1])?,
            projections: loader.conv("qkv", [3 * hidden, hidden, 1])?,
            attention_out: loader.conv("dense", [hidden, hidden, 1])?,
            attention_norm: loader.pair("attn_ln.g", "attn_ln.b", hidden)?,
            ffn_in: loader.conv("ffn", [ffn, hidden, 1])?,
            ffn_out: loader.conv("ffn_out", [hidden, ffn, 1])?,
            ffn_norm: loader.pair("ffn_ln.g", "ffn_ln.b", hidden)?,
            config: *config,
        })
    }

    /// All of it, in the runtime's precision.
    pub fn run(&self, rt: &mut Runtime, tokens: &[usize]) -> Tensor {
        let embedded = self.look_up(rt, tokens);
        let hidden = linear(rt, &self.widen, &embedded, Residual::None);
        drop(embedded);
        self.layers(rt, hidden)
    }

    /// What goes into [`Bert::layers`], in single precision.
    pub fn embed(&self, rt: &mut Runtime, tokens: &[usize]) -> Tensor {
        let embedded = self.look_up(rt, tokens);
        let mut hidden = Tensor::new(&rt.scratch, self.config.bert_hidden, tokens.len());
        Conv::new(self.widen.singles()).run(&mut rt.pool, &embedded, &mut hidden);
        hidden
    }

    fn look_up(&self, rt: &mut Runtime, tokens: &[usize]) -> Tensor {
        let width = self.config.bert_embedding;
        let mut embedded = embed(rt, &self.tokens, width, tokens);
        for (c, row) in embedded.rows_mut().enumerate() {
            let positions = self.positions[c..].iter().step_by(width);
            row.iter_mut().zip(positions).for_each(|(x, position)| *x = (*x + self.segment[c]) + position);
        }
        layer_norm(&mut rt.pool, &mut embedded, Some((&self.embedding_norm.0, &self.embedding_norm.1)), EPS);
        embedded
    }

    /// The transformer, which is nearly all of the work and the part that an accelerator can do.
    pub fn layers(&self, rt: &mut Runtime, mut hidden: Tensor) -> Tensor {
        for _ in 0..self.config.bert_layers {
            hidden = self.layer(rt, hidden);
        }
        hidden
    }

    fn layer(&self, rt: &mut Runtime, x: Tensor) -> Tensor {
        let projected = linear(rt, &self.projections, &x, Residual::None);
        let context = attend(&mut rt.pool, &rt.scratch, &projected, self.config.bert_heads);
        drop(projected);
        let mut attended = linear(rt, &self.attention_out, &context, Residual::Add(&x));
        drop((context, x));
        layer_norm(&mut rt.pool, &mut attended, Some((&self.attention_norm.0, &self.attention_norm.1)), EPS);

        let mut inner = linear(rt, &self.ffn_in, &attended, Residual::None);
        gelu(&mut rt.pool, &mut inner);
        let mut out = linear(rt, &self.ffn_out, &inner, Residual::Add(&attended));
        layer_norm(&mut rt.pool, &mut out, Some((&self.ffn_norm.0, &self.ffn_norm.1)), EPS);
        out
    }
}

/// `layer(x) + residual`, in the runtime's precision.
fn linear(rt: &mut Runtime, layer: &ConvLayer, x: &Tensor, residual: Residual) -> Tensor {
    let singles = layer.singles();
    let mut y = Tensor::new(&rt.scratch, singles.out_channels, x.len());
    if rt.int8_text {
        Conv::new(layer.int8()).residual(residual).run(&mut rt.pool, &rt.scratch, x, &mut y);
    } else {
        Conv::new(singles).residual(residual).run(&mut rt.pool, x, &mut y);
    }
    y
}
