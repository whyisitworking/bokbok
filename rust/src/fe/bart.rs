//! The character-level BART (PeterReid/graphemes_to_phonemes_en_us, 0.75 M parameters) that pronounces
//! words no lexicon knows.
//!
//! One encoder and one decoder layer with a single attention head, run as transformers'
//! `BartForConditionalGeneration.generate(max_length=64, num_beams=1)`: post-layer normalization, learned
//! positions offset by two, exact GELU, and an end token forced at the length limit. The decoder caches
//! its self-attention keys and values, which gives the same result as running the whole causal decoder
//! again for every step.
//!
//! Runs the Apache-2.0 BART G2P model the way KittenTTS english.py does (Copyright KittenML, Apache-2.0).
//! See THIRD_PARTY_NOTICES.md.
use super::data::text;
use super::linalg::{argmax, dot, Linear};
use crate::check;
use crate::error::Result;
use crate::weights::{View, Weights};

/// Model width.
const D: usize = 128;
const FFN_WIDTH: usize = 1024;
const VOCAB: usize = 63;
/// Tokens below this are special: padding, start, end and unknown.
const FIRST_CHARACTER: usize = 4;
const START: usize = 1;
const END: usize = 2;
/// The position table starts with two unused rows.
const POSITION_OFFSET: usize = 2;

/// The grapheme-to-phoneme model.
pub struct Bart {
    /// The characters with a token, starting with token [`FIRST_CHARACTER`].
    graphemes: Vec<char>,
    /// The phoneme of every token.
    phonemes: Vec<char>,
    /// The most tokens in a sequence, start and end included.
    max_len: usize,
    embeddings: View<f32>,
    /// The output layer; its weights are the embeddings.
    output: Linear,
    encoder: Encoder,
    decoder: Decoder,
    gelu: Gelu,
}

impl Bart {
    /// Loads the model from the front end's data file.
    pub fn load(weights: &Weights) -> Result<Self> {
        let max_len = weights.raw("bart.max_len")?;
        let max_len = max_len.first_chunk().map_or(0, |bytes| u32::from_le_bytes(*bytes) as usize);
        check!((3..=64).contains(&max_len), "unexpected BART max length");
        let characters = |name| -> Result<Vec<char>> {
            let characters: Vec<char> = text(&weights.raw(name)?).chars().collect();
            check!((FIRST_CHARACTER + 1..=VOCAB).contains(&characters.len()), "unexpected BART vocabulary");
            Ok(characters)
        };
        Ok(Bart {
            graphemes: characters("bart.graphemes")?.split_off(FIRST_CHARACTER),
            phonemes: characters("bart.phonemes")?,
            max_len,
            embeddings: weights.f32("bart.shared.weight", VOCAB * D)?,
            output: Linear::load(weights, "bart.shared.weight", "bart.final_logits_bias", VOCAB, D)?,
            encoder: Encoder::load(weights, max_len)?,
            decoder: Decoder::load(weights, max_len)?,
            gelu: Gelu::new(),
        })
    }

    /// The characters the model can read.
    pub fn graphemes(&self) -> &[char] {
        &self.graphemes
    }

    /// Pronounces a word. Characters without a token are ignored; long words are read in pieces.
    pub fn pronounce(&self, word: &str) -> String {
        let token = |c| self.graphemes.iter().position(|&grapheme| grapheme == c).map(|i| i + FIRST_CHARACTER);
        let tokens: Vec<usize> = word.chars().filter_map(token).collect();
        tokens
            .chunks(self.max_len - 2)
            .flat_map(|piece| self.generate(piece))
            .filter(|&token| token >= FIRST_CHARACTER)
            .filter_map(|token| self.phonemes.get(token))
            .collect()
    }

    /// Greedy decoding. The result ends with [`END`].
    fn generate(&self, input: &[usize]) -> Vec<usize> {
        let mut tokens = vec![START];
        tokens.extend_from_slice(input);
        tokens.push(END);
        let encoded = self.encoder.run(&tokens, &self.embeddings, &self.gelu);

        let mut state = DecoderState::new(&self.decoder, &encoded);
        let mut output = Vec::with_capacity(self.max_len);
        let mut last = START;
        let mut scores = [0.0; VOCAB];
        for position in 0..self.max_len - 1 {
            let is_last_step = position + 2 == self.max_len;
            last = if is_last_step {
                END
            } else {
                let x = self.decoder.step(position, last, &self.embeddings, &self.gelu, &mut state);
                self.output.apply(&x, &mut scores);
                argmax(&scores)
            };
            output.push(last);
            if last == END {
                break;
            }
        }
        output
    }
}

// ---- layers ---------------------------------------------------------------------------------------

struct LayerNorm {
    gain: View<f32>,
    shift: View<f32>,
}

impl LayerNorm {
    fn load(weights: &Weights, name: &str) -> Result<Self> {
        Ok(LayerNorm {
            gain: weights.f32(&format!("{name}.weight"), D)?,
            shift: weights.f32(&format!("{name}.bias"), D)?,
        })
    }

    /// Subtracts and scales in `f64` and rounds once, which gives PyTorch's result. The layer norm in
    /// [`spacy`](crate::fe::spacy) rounds the mean and the scale first, as thinc does; the two are not
    /// interchangeable.
    fn apply(&self, x: &mut [f32]) {
        const EPSILON: f64 = 1e-5;
        let mean = x.iter().fold(0.0, |sum, &v| sum + f64::from(v)) / D as f64;
        let squares = x.iter().fold(0.0, |sum, &v| sum + (f64::from(v) - mean) * (f64::from(v) - mean));
        let scale = f64::from((1.0 / (squares / D as f64 + EPSILON).sqrt()) as f32);
        for ((x, gain), shift) in x.iter_mut().zip(&*self.gain).zip(&*self.shift) {
            *x = ((f64::from(*x) - mean) * scale) as f32 * gain + shift;
        }
    }

    /// A residual connection: `x = norm(x + y)` for every row.
    fn add_and_apply(&self, xs: &mut [f32], ys: &[f32]) {
        for (x, y) in xs.iter_mut().zip(ys) {
            *x += y;
        }
        xs.as_chunks_mut::<D>().0.iter_mut().for_each(|x| self.apply(x));
    }
}

fn load_linear(weights: &Weights, name: &str, outputs: usize, inputs: usize) -> Result<Linear> {
    Linear::load(weights, &format!("{name}.weight"), &format!("{name}.bias"), outputs, inputs)
}

/// Token embeddings plus learned positions, normalized.
struct Embedder {
    positions: View<f32>,
    norm: LayerNorm,
}

impl Embedder {
    fn load(weights: &Weights, name: &str, max_len: usize) -> Result<Self> {
        Ok(Embedder {
            positions: weights.f32(&format!("{name}.embed_positions.weight"), (max_len + POSITION_OFFSET) * D)?,
            norm: LayerNorm::load(weights, &format!("{name}.layernorm_embedding"))?,
        })
    }

    fn embed(&self, embeddings: &[f32], token: usize, position: usize) -> [f32; D] {
        let token = &embeddings[token * D..][..D];
        let position = &self.positions[(position + POSITION_OFFSET) * D..][..D];
        let mut x = std::array::from_fn(|i| token[i] + position[i]);
        self.norm.apply(&mut x);
        x
    }
}

struct FeedForward {
    expand: Linear,
    contract: Linear,
    norm: LayerNorm,
}

impl FeedForward {
    fn load(weights: &Weights, name: &str) -> Result<Self> {
        Ok(FeedForward {
            expand: load_linear(weights, &format!("{name}.fc1"), FFN_WIDTH, D)?,
            contract: load_linear(weights, &format!("{name}.fc2"), D, FFN_WIDTH)?,
            norm: LayerNorm::load(weights, &format!("{name}.final_layer_norm"))?,
        })
    }

    fn apply(&self, xs: &mut [f32], gelu: &Gelu) {
        let mut hidden = [0.0; FFN_WIDTH];
        let mut out = [0.0; D];
        for x in xs.as_chunks_mut::<D>().0 {
            self.expand.apply(x, &mut hidden);
            hidden.iter_mut().for_each(|h| *h = gelu.apply(*h));
            self.contract.apply(&hidden, &mut out);
            self.norm.add_and_apply(x, &out);
        }
    }
}

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    norm: LayerNorm,
}

impl Attention {
    fn load(weights: &Weights, name: &str) -> Result<Self> {
        let projection = |part: &str| load_linear(weights, &format!("{name}.{part}"), D, D);
        Ok(Attention {
            query: projection("q_proj")?,
            key: projection("k_proj")?,
            value: projection("v_proj")?,
            output: projection("out_proj")?,
            norm: LayerNorm::load(weights, &format!("{name}_layer_norm"))?,
        })
    }

    /// Query vector of `x`, scaled as scaled dot-product attention does.
    fn scaled_query(&self, x: &[f32]) -> [f32; D] {
        let mut query = [0.0; D];
        self.query.apply(x, &mut query);
        let scale = 1.0 / (D as f32).sqrt();
        query.map(|q| q * scale)
    }

    /// Replaces the row `x` by its attention over `memory`, scoring keys with `score`.
    fn attend(&self, x: &mut [f32], memory: &Memory, score: fn(&[f32], &[f32]) -> f32) {
        let query = self.scaled_query(x);
        let scores: Vec<f64> = memory.keys.as_chunks::<D>().0.iter().map(|key| f64::from(score(&query, key))).collect();
        let max = scores.iter().copied().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = scores.iter().map(|score| (score - max).exp()).collect();
        let total: f64 = weights.iter().fold(0.0, |sum, weight| sum + weight);
        let mut context = [0.0; D];
        for (weight, value) in weights.iter().zip(memory.values.as_chunks::<D>().0) {
            let weight = f64::from((weight / total) as f32);
            for (sum, &v) in context.iter_mut().zip(value) {
                *sum += weight * f64::from(v);
            }
        }
        let mut out = [0.0; D];
        self.output.apply(&context.map(|sum: f64| sum as f32), &mut out);
        self.norm.add_and_apply(x, &out);
    }
}

/// The keys and values of the positions something attends to, one row each.
#[derive(Default)]
struct Memory {
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl Memory {
    fn of(attention: &Attention, xs: &[f32]) -> Self {
        let mut memory = Memory::default();
        memory.extend(attention, xs);
        memory
    }

    fn extend(&mut self, attention: &Attention, xs: &[f32]) {
        for (layer, rows) in [(&attention.key, &mut self.keys), (&attention.value, &mut self.values)] {
            let old_len = rows.len();
            rows.resize(old_len + xs.len(), 0.0);
            layer.apply_rows(xs, &mut rows[old_len..]);
        }
    }
}

/// A dot product accumulated in `f64`, which is how the reference scores encoder self-attention (the
/// decoder uses [`dot`]).
fn wide_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |sum, (&a, &b)| sum + f64::from(a) * f64::from(b)) as f32
}

// ---- encoder and decoder --------------------------------------------------------------------------

struct Encoder {
    embedder: Embedder,
    self_attention: Attention,
    feed_forward: FeedForward,
}

impl Encoder {
    fn load(weights: &Weights, max_len: usize) -> Result<Self> {
        Ok(Encoder {
            embedder: Embedder::load(weights, "bart.encoder", max_len)?,
            self_attention: Attention::load(weights, "bart.encoder.self_attn")?,
            feed_forward: FeedForward::load(weights, "bart.encoder")?,
        })
    }

    /// Encodes `tokens` to one row each.
    fn run(&self, tokens: &[usize], embeddings: &[f32], gelu: &Gelu) -> Vec<f32> {
        let mut xs: Vec<f32> = Vec::with_capacity(tokens.len() * D);
        for (position, &token) in tokens.iter().enumerate() {
            xs.extend(self.embedder.embed(embeddings, token, position));
        }
        let memory = Memory::of(&self.self_attention, &xs);
        xs.as_chunks_mut::<D>().0.iter_mut().for_each(|x| self.self_attention.attend(x, &memory, wide_dot));
        self.feed_forward.apply(&mut xs, gelu);
        xs
    }
}

struct Decoder {
    embedder: Embedder,
    self_attention: Attention,
    cross_attention: Attention,
    feed_forward: FeedForward,
}

/// What the decoder attends to: its own earlier positions, and the encoded word.
struct DecoderState {
    own: Memory,
    encoded: Memory,
}

impl DecoderState {
    fn new(decoder: &Decoder, encoded: &[f32]) -> Self {
        DecoderState { own: Memory::default(), encoded: Memory::of(&decoder.cross_attention, encoded) }
    }
}

impl Decoder {
    fn load(weights: &Weights, max_len: usize) -> Result<Self> {
        Ok(Decoder {
            embedder: Embedder::load(weights, "bart.decoder", max_len)?,
            self_attention: Attention::load(weights, "bart.decoder.self_attn")?,
            cross_attention: Attention::load(weights, "bart.decoder.encoder_attn")?,
            feed_forward: FeedForward::load(weights, "bart.decoder")?,
        })
    }

    /// Reads the token at `position` and returns the features of the next one.
    fn step(
        &self,
        position: usize,
        token: usize,
        embeddings: &[f32],
        gelu: &Gelu,
        state: &mut DecoderState,
    ) -> [f32; D] {
        let mut x = self.embedder.embed(embeddings, token, position);
        state.own.extend(&self.self_attention, &x);
        self.self_attention.attend(&mut x, &state.own, dot);
        self.cross_attention.attend(&mut x, &state.encoded, dot);
        self.feed_forward.apply(&mut x, gelu);
        x
    }
}

// ---- GELU -----------------------------------------------------------------------------------------

/// The exact GELU, `x * (1 + erf(x / sqrt(2))) / 2`, evaluated in `f64`.
///
/// The standard library has no `erf`. This one tabulates it at multiples of 1/32 and expands it around the
/// nearest one, which is accurate to about the last bit of an `f64`; the result is then rounded to `f32`.
struct Gelu {
    /// For every point, the Taylor coefficients of erf from degree 0 on.
    table: Vec<[f64; Gelu::TERMS]>,
}

impl Gelu {
    const TERMS: usize = 9;
    const STEPS_PER_UNIT: f64 = 32.0;
    /// From here on erf is 1 to within an `f64`.
    const LIMIT: f64 = 6.0;

    fn new() -> Self {
        let points = (Self::LIMIT * Self::STEPS_PER_UNIT) as u32;
        Gelu { table: (0..=points).map(|i| Self::expand(f64::from(i) / Self::STEPS_PER_UNIT)).collect() }
    }

    /// The Taylor coefficients of erf around `x`.
    fn expand(x: f64) -> [f64; Self::TERMS] {
        let slope = std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp();
        // erf(x) = slope * sum of 2^n x^(2n+1) / (2n+1)!!, whose terms are all positive
        let mut term = x;
        let mut sum = 0.0;
        let mut odd = 1.0;
        while term > sum * 1e-18 {
            sum += term;
            odd += 2.0;
            term *= 2.0 * x * x / odd;
        }
        // from y'' = -2 x y': (n+2)(n+1) c[n+2] = -2 (x (n+1) c[n+1] + n c[n])
        let mut c = [0.0; Self::TERMS];
        c[0] = slope * sum;
        c[1] = slope;
        for n in 0..Self::TERMS - 2 {
            let k = n as f64;
            c[n + 2] = -2.0 * (x * (k + 1.0) * c[n + 1] + k * c[n]) / ((k + 2.0) * (k + 1.0));
        }
        c
    }

    fn erf(&self, x: f64) -> f64 {
        let magnitude = x.abs();
        let nearest = (magnitude * Self::STEPS_PER_UNIT).round();
        let value = match self.table.get(nearest as usize) {
            Some(coefficients) => {
                let offset = magnitude - nearest / Self::STEPS_PER_UNIT;
                coefficients.iter().rev().fold(0.0, |sum, c| sum * offset + c)
            }
            None => 1.0,
        };
        value.copysign(x)
    }

    fn apply(&self, x: f32) -> f32 {
        let x = f64::from(x);
        (0.5 * x * (1.0 + self.erf(x / std::f64::consts::SQRT_2))) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_is_accurate_to_the_last_bits() {
        let gelu = Gelu::new();
        // values from mpmath
        for (x, expected) in [
            (0.0, 0.0),
            (0.1, 0.112_462_916_018_284_89),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (-3.0, -0.999_977_909_503_001_4),
            (7.0, 1.0),
        ] {
            assert!((gelu.erf(x) - expected).abs() <= 2.0 * f64::EPSILON, "erf({x}) = {}", gelu.erf(x));
        }
    }
}
