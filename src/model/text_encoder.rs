//! `TextEncoder`: three convolutions and an LSTM over phoneme embeddings.
use super::layers::{ConvLayer, Loader, LstmLayer};
use super::Config;
use crate::error::Result;
use crate::kernels::{layer_norm, leaky_relu, Conv};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::View;

pub(super) struct TextEncoder {
    embedding: View<f32>,
    layers: Vec<ConvolutionLayer>,
    lstm: LstmLayer,
    hidden: usize,
}

struct ConvolutionLayer {
    conv: ConvLayer,
    norm: (View<f32>, View<f32>),
}

impl TextEncoder {
    pub fn load(loader: &Loader, config: &Config) -> Result<Self> {
        let hidden = config.hidden;
        let layer = |i| {
            Ok(ConvolutionLayer {
                conv: loader.conv(&format!("cnn{i}"), [hidden, hidden, config.text_kernel])?,
                norm: loader.pair(&format!("ln{i}.g"), &format!("ln{i}.b"), hidden)?,
            })
        };
        Ok(Self {
            embedding: loader.values("emb", config.vocabulary * hidden)?,
            layers: (0..config.layers).map(layer).collect::<Result<_>>()?,
            lstm: loader.lstm("lstm", hidden, hidden)?,
            hidden,
        })
    }

    pub fn run(&self, rt: &mut Runtime, tokens: &[usize]) -> Tensor {
        let mut x = embed(rt, &self.embedding, self.hidden, tokens);
        for layer in &self.layers {
            let conv = layer.conv.singles();
            let mut y = Tensor::new(&rt.scratch, self.hidden, tokens.len());
            Conv::new(conv).pad(conv.taps / 2).run(&mut rt.pool, &x, &mut y);
            layer_norm(&mut rt.pool, &mut y, Some((&layer.norm.0, &layer.norm.1)), 1e-5);
            leaky_relu(&mut rt.pool, &mut y, 0.2);
            x = y;
        }
        self.lstm.run(rt, &x)
    }
}

/// Looks up each token's vector in a `[vocabulary][width]` table.
pub(super) fn embed(rt: &Runtime, table: &[f32], width: usize, tokens: &[usize]) -> Tensor {
    Tensor::from_rows(&rt.scratch, width, tokens.len(), |c, row| {
        row.iter_mut().zip(tokens).for_each(|(x, token)| *x = table[token * width + c]);
    })
}
