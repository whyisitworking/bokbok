//! en_core_web_sm's part-of-speech tagger.
//!
//! The network embeds six hashed features of every token (96 values each), mixes them with a maxout layer,
//! runs four residual convolutions over windows of three tokens, and scores the 50 tags with a linear
//! layer. The convolutions see the sequence padded with four zero rows on each side (thinc's
//! `with_array(pad=4)`), which changes the result near the ends.
//!
//! Sums are accumulated in `f32` as in [`linalg`](crate::fe::linalg). numpy's BLAS differs in the last
//! bits, which could only matter for a near-tie between two tags.
use super::hash::{embedding_hashes, murmur64a};
use super::Token;
use crate::check;
use crate::error::{Error, Result};
use crate::fe::data::{text, StrTable};
use crate::fe::linalg::{argmax, dot_rows, Linear};
use crate::fe::unicode;
use crate::weights::{View, Weights};
use std::collections::HashMap;

const FEATURES: usize = 6;
const WIDTH: usize = 96;
const PIECES: usize = 3;
const WINDOW: usize = 3;
const PADDING: usize = 4;
const TAGS: usize = 50;

/// The features of a token as spaCy numbers them: NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE.
pub type FeatureIds = [u64; FEATURES];

/// The tagger network with its vocabulary.
pub struct Tagger {
    vocabulary: Vocabulary,
    vectors: TokenVectors,
    encoder: Vec<MaxoutLayer>,
    output: Linear,
    labels: Vec<String>,
}

impl Tagger {
    /// Loads the network from the front end's data file.
    pub fn load(weights: &Weights) -> Result<Self> {
        let labels: Vec<String> = text(&weights.raw("tagger.labels")?).split('\n').map(str::to_string).collect();
        check!(labels.len() == TAGS, "unexpected tagger labels");
        Ok(Tagger {
            vocabulary: Vocabulary::load(weights)?,
            vectors: TokenVectors::load(weights)?,
            encoder: (1..=4).map(|i| MaxoutLayer::load(weights, i, WINDOW * WIDTH)).collect::<Result<_>>()?,
            output: Linear::load(weights, "tagger.W", "tagger.b", TAGS, WIDTH)?,
            labels,
        })
    }

    /// The Penn Treebank tag of every token, such as "NN", "VBD" or "-LRB-".
    pub fn tag(&mut self, tokens: &[Token]) -> Vec<&str> {
        let encoded = self.encode(tokens);
        let mut scores = [0.0; TAGS];
        let best_label = |row: &[f32; WIDTH]| {
            self.output.apply(row, &mut scores);
            self.labels[argmax(&scores)].as_str()
        };
        encoded.as_chunks::<WIDTH>().0.iter().map(best_label).collect()
    }

    /// The features the network sees, for the comparison with Python.
    #[cfg(feature = "probes")]
    pub fn features(&self, tokens: &[Token]) -> Vec<FeatureIds> {
        tokens.iter().map(|token| self.vocabulary.features(token)).collect()
    }

    /// The tok2vec output: one row of [`WIDTH`] values per token.
    fn encode(&mut self, tokens: &[Token]) -> Vec<f32> {
        let padding = PADDING * WIDTH;
        let mut rows = vec![0.0; tokens.len() * WIDTH + 2 * padding];
        let tokens_end = rows.len() - padding;
        for (token, row) in tokens.iter().zip(rows[padding..tokens_end].as_chunks_mut::<WIDTH>().0) {
            *row = *self.vectors.get(self.vocabulary.features(token));
        }

        let mut residual = vec![0.0; rows.len()];
        // one more zero row on each side, so that every row has a full window
        let mut padded = vec![0.0; rows.len() + 2 * WIDTH];
        for layer in &self.encoder {
            padded[WIDTH..][..rows.len()].copy_from_slice(&rows);
            let windows = padded.windows(WINDOW * WIDTH).step_by(WIDTH);
            for (window, out) in windows.zip(residual.as_chunks_mut::<WIDTH>().0) {
                layer.apply(window, out);
            }
            for (x, y) in rows.iter_mut().zip(&residual) {
                *x += y;
            }
        }
        rows.truncate(tokens_end);
        rows.drain(..padding);
        rows
    }
}

/// The first stage of the network: a vector for every token by itself.
struct TokenVectors {
    embeddings: Vec<Embedding>,
    mix: MaxoutLayer,
    /// The vectors of earlier tokens. Texts repeat their words, and long texts are tagged twice.
    known: HashMap<FeatureIds, [f32; WIDTH]>,
}

impl TokenVectors {
    /// Bounds the memory for `known` to about a megabyte.
    const MAX_KNOWN: usize = 1792;

    fn load(weights: &Weights) -> Result<Self> {
        let seeds = weights.raw("t2v.seeds")?;
        let (seeds, _) = seeds.as_chunks::<4>();
        check!(seeds.len() == FEATURES, "bad tok2vec seeds");
        let embedding = |(i, seed): (usize, &[u8; 4])| Embedding::load(weights, i, u32::from_le_bytes(*seed));
        Ok(TokenVectors {
            embeddings: seeds.iter().enumerate().map(embedding).collect::<Result<_>>()?,
            mix: MaxoutLayer::load(weights, 0, FEATURES * WIDTH)?,
            known: HashMap::new(),
        })
    }

    fn get(&mut self, ids: FeatureIds) -> &[f32; WIDTH] {
        if self.known.len() >= Self::MAX_KNOWN && !self.known.contains_key(&ids) {
            self.known.clear();
        }
        let TokenVectors { embeddings, mix, known } = self;
        known.entry(ids).or_insert_with(|| {
            let mut embedded = [0.0; FEATURES * WIDTH];
            for ((embedding, id), out) in embeddings.iter().zip(ids).zip(embedded.as_chunks_mut::<WIDTH>().0) {
                embedding.add_to(id, out);
            }
            let mut vector = [0.0; WIDTH];
            mix.apply(&embedded, &mut vector);
            vector
        })
    }
}

/// thinc's HashEmbed: a feature is the sum of four rows picked by its hash.
struct Embedding {
    seed: u32,
    rows: View<f32>,
}

impl Embedding {
    fn load(weights: &Weights, index: usize, seed: u32) -> Result<Self> {
        let name = format!("t2v.embed{index}");
        let &[count @ 1..=usize::MAX, WIDTH] = weights.shape(&name)? else {
            return Err(Error::new(format!("bad shape of tok2vec embedding {name}")));
        };
        Ok(Embedding { seed, rows: weights.f32(&name, count * WIDTH)? })
    }

    fn add_to(&self, id: u64, out: &mut [f32]) {
        let count = self.rows.len() / WIDTH;
        for hash in embedding_hashes(id, self.seed) {
            let row = &self.rows[hash as usize % count * WIDTH..][..WIDTH];
            for (x, y) in out.iter_mut().zip(row) {
                *x += y;
            }
        }
    }
}

/// A maxout layer (the largest of three linear pieces per output) followed by layer normalization.
struct MaxoutLayer {
    inputs: usize,
    weight: View<f32>,
    bias: View<f32>,
    norm_scale: View<f32>,
    norm_shift: View<f32>,
}

impl MaxoutLayer {
    fn load(weights: &Weights, index: usize, inputs: usize) -> Result<Self> {
        Ok(MaxoutLayer {
            inputs,
            weight: weights.f32(&format!("t2v.mx{index}.W"), WIDTH * PIECES * inputs)?,
            bias: weights.f32(&format!("t2v.mx{index}.b"), WIDTH * PIECES)?,
            norm_scale: weights.f32(&format!("t2v.ln{index}.G"), WIDTH)?,
            norm_shift: weights.f32(&format!("t2v.ln{index}.b"), WIDTH)?,
        })
    }

    fn apply(&self, x: &[f32], y: &mut [f32; WIDTH]) {
        self.maxout(x, y);
        self.normalize(y);
    }

    fn maxout(&self, x: &[f32], y: &mut [f32; WIDTH]) {
        // two outputs at a time keep the CPU's vector registers busy
        const OUTPUTS: usize = 2;
        const ROWS: usize = OUTPUTS * PIECES;
        let rows = self.weight.chunks_exact(ROWS * self.inputs);
        let (outputs, _) = y.as_chunks_mut::<OUTPUTS>();
        let (biases, _) = self.bias.as_chunks::<ROWS>();
        for ((y, bias), rows) in outputs.iter_mut().zip(biases).zip(rows) {
            let sums = dot_rows::<ROWS>(rows, x);
            for ((y, sums), bias) in y.iter_mut().zip(sums.as_chunks::<PIECES>().0).zip(bias.as_chunks::<PIECES>().0) {
                let pieces = sums.iter().zip(bias).map(|(sum, bias)| sum + bias);
                *y = pieces.fold(f32::NEG_INFINITY, |max, piece| if max < piece { piece } else { max });
            }
        }
    }

    /// Rounds the mean and the scale to `f32` before they are used, as thinc does. The layer norm in
    /// [`bart`](crate::fe::bart) follows PyTorch and keeps them in `f64` for longer; the two are not interchangeable.
    fn normalize(&self, y: &mut [f32; WIDTH]) {
        const EPSILON: f64 = 1e-8;
        let mean = y.iter().fold(0.0, |sum, &v| sum + f64::from(v)) / WIDTH as f64;
        let squares = y.iter().fold(0.0, |sum, &v| sum + (f64::from(v) - mean) * (f64::from(v) - mean));
        let variance = (squares / WIDTH as f64 + EPSILON) as f32;
        let scale = f64::from(variance).powf(-0.5) as f32;
        let mean = mean as f32;
        for ((y, gain), shift) in y.iter_mut().zip(&*self.norm_scale).zip(&*self.norm_shift) {
            *y = (*y - mean) * scale * gain + shift;
        }
    }
}

/// spaCy's string store and lexeme attributes, as far as the features need them.
struct Vocabulary {
    /// Strings with a fixed id (`spacy.symbols`).
    symbols: StrTable,
    /// The `lexeme_norm` table, keyed by the big-endian id of the word.
    norms: StrTable,
    base_norms: StrTable,
}

impl Vocabulary {
    fn load(weights: &Weights) -> Result<Self> {
        let symbols = StrTable::open(weights, "spacy.symbols")?;
        check!(symbols.iter().all(|(_, id)| id.len() == 8), "bad symbol table entry");
        Ok(Vocabulary {
            symbols,
            norms: StrTable::open(weights, "spacy.norm")?,
            base_norms: StrTable::open(weights, "spacy.base_norms")?,
        })
    }

    /// `StringStore.add(s)`: the id of a string.
    fn id(&self, s: &str) -> u64 {
        if s.is_empty() {
            return 0;
        }
        match self.symbols.get(s).and_then(|id| id.first_chunk()) {
            Some(id) => u64::from_le_bytes(*id),
            None => murmur64a(s.as_bytes(), 1),
        }
    }

    /// The id of the token's norm: from its tokenizer rule, else the lexeme norm table, else the base
    /// exceptions, else its lower case.
    fn norm_id(&self, token: &Token) -> u64 {
        if let Some(norm) = &token.norm {
            return self.id(norm);
        }
        let known = self.norms.get(self.id(&token.text).to_be_bytes());
        match known.or_else(|| self.base_norms.get(&token.text)) {
            Some(norm) => self.id(&text(norm)),
            None => self.id(&unicode::lower(&token.text)),
        }
    }

    fn features(&self, token: &Token) -> FeatureIds {
        let s = token.text.as_str();
        let prefix_end = s.chars().next().map_or(0, char::len_utf8);
        let suffix_start = s.char_indices().rev().nth(2).map_or(0, |(at, _)| at);
        [
            self.norm_id(token),
            self.id(&s[..prefix_end]),
            self.id(&s[suffix_start..]),
            self.id(&word_shape(s)),
            token.space_after.into(),
            unicode::all(s, unicode::is_space).into(),
        ]
    }
}

/// `spacy.lang.lex_attrs.word_shape`: letters become `x` or `X` and digits `d`, and runs are cut to four.
fn word_shape(s: &str) -> String {
    const LONG: usize = 100;
    const MAX_RUN: usize = 4;
    if s.chars().nth(LONG - 1).is_some() {
        return "LONG".to_string();
    }
    let mut shape = String::with_capacity(s.len());
    let mut last = None;
    let mut run = 0;
    for c in s.chars() {
        let class = match c {
            _ if unicode::is_alpha(c) && unicode::is_upper(c) => 'X',
            _ if unicode::is_alpha(c) => 'x',
            _ if unicode::is_digit(c) => 'd',
            _ => c,
        };
        run = if last == Some(class) { run + 1 } else { 1 };
        last = Some(class);
        if run <= MAX_RUN {
            shape.push(class);
        }
    }
    shape
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_cut_long_runs() {
        assert_eq!(word_shape("Hippopotamus"), "Xxxxx");
        assert_eq!(word_shape("C3PO-12345"), "XdXX-dddd");
        assert_eq!(word_shape(&"a".repeat(100)), "LONG");
    }
}
