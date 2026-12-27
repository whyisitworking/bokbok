//! The language part: a GPT-2 that turns text into speech tokens, one at a time.
//!
//! One pass reads all weights once, however many tokens it is given. Several sentences side by side, or several tokens
//! of one text, therefore cost little more than one. The voice comes first in every sentence, so its keys and values are
//! computed once and shared.
use super::voice::Voice;
use crate::check;
use crate::cpu;
use crate::error::{Error, Result};
use crate::kernels::{Cell, Int8Matrix, OwnInt8Matrix, COLUMN};
use crate::math;
use crate::pool::ThreadPool;
use crate::runtime::Runtime;
use crate::simd::{map_in_place, F32x4};
use crate::weights::{Int8Data, View, Weights};
use std::iter;

/// Text tokens that the model knows.
pub(super) const TEXTS: usize = 50276;
/// Speech tokens that the model knows, with [`START`] and [`STOP`].
pub(super) const SPEECHES: usize = 6563;
/// Comes before the first speech token.
pub(super) const START: u32 = 6561;
/// Comes after the last speech token.
pub(super) const STOP: u32 = 6562;
/// Tokens that are best read in one pass.
pub(super) const TOGETHER: usize = 8;

const WIDTH: usize = 768;
const LAYERS: usize = 12;
const HEADS: usize = 12;
const HEAD: usize = WIDTH / HEADS;
/// The longest input that the model has seen.
const POSITIONS: usize = 8196;
/// Attention heads that follow the text.
const TIMING: usize = 4;

pub(super) struct Language {
    layers: Vec<Layer>,
    norm: Norm,
    head: Linear,
    speaker: Linear,
    texts: Table,
    speeches: View<f32>,
    positions: View<f32>,
    /// Layer and head, counted together.
    timing: [usize; TIMING],
}

struct Layer {
    norms: [Norm; 2],
    projections: Linear,
    attention_out: Linear,
    inner: Linear,
    out: Linear,
}

/// Gain and bias.
struct Norm(View<f32>, View<f32>);

struct Linear {
    matrix: Matrix,
    bias: View<f32>,
    inputs: usize,
}

enum Matrix {
    Int8(Int8Data),
    /// `[out / 8][in][8]`
    Floats(View<f32>),
}

enum Table {
    Halves(View<u16>),
    Floats(View<f32>),
}

/// The voice's keys and values, which every sentence starts with.
pub(super) struct Prefix {
    len: usize,
    store: PrefixStore,
}

enum PrefixStore {
    /// Keys `[position][feature]` and values `[feature][position]` of every head.
    Int8(Vec<[OwnInt8Matrix; 2]>),
    /// To compare with PyTorch.
    Floats(Cache),
}

impl Prefix {
    /// Outputs and inputs of the matrices of a head.
    fn shapes(len: usize) -> [(usize, usize); 2] {
        [(len, HEAD), (HEAD, len)]
    }

    /// The length of [`to_bytes`](Self::to_bytes) for so many positions.
    pub fn file_bytes(len: usize) -> usize {
        LAYERS
            * HEADS
            * Self::shapes(len)
                .map(|(outputs, inputs)| OwnInt8Matrix::file_bytes(outputs, inputs))
                .iter()
                .sum::<usize>()
    }

    /// Only in int8.
    pub fn to_bytes(&self) -> Option<Vec<u8>> {
        let PrefixStore::Int8(heads) = &self.store else { return None };
        let mut bytes = Vec::with_capacity(Self::file_bytes(self.len));
        heads.iter().flatten().for_each(|matrix| matrix.write(&mut bytes));
        Some(bytes)
    }

    /// None if that is not the right number of bytes.
    pub fn from_bytes(len: usize, mut bytes: &[u8]) -> Option<Self> {
        let mut next = |(outputs, inputs)| {
            let matrix;
            (matrix, bytes) = bytes.split_at_checked(OwnInt8Matrix::file_bytes(outputs, inputs))?;
            OwnInt8Matrix::read(outputs, inputs, matrix)
        };
        let [keys, values] = Self::shapes(len);
        let heads = (0..LAYERS * HEADS).map(|_| Some([next(keys)?, next(values)?])).collect::<Option<_>>()?;
        bytes.is_empty().then_some(Self { len, store: PrefixStore::Int8(heads) })
    }
}

/// The keys and values of one sentence, after those of the voice.
pub(super) struct Cache {
    store: Store,
    len: usize,
    /// Text tokens among them, which come first.
    texts: usize,
}

enum Store {
    Halves(Vec<Block<u16>>),
    Floats(Vec<Block<f32>>),
}

/// [`BLOCK`] positions of every head: keys `[position / 64][feature][64 positions]`, then values `[position][feature]`.
struct Block<T>(Vec<[T; COLUMN]>);

/// A cache grows by this many positions, 4.7 MB in half precision.
const BLOCK: usize = 128;
/// Columns of one head in a block.
const HEAD_COLUMNS: usize = BLOCK / COLUMN * HEAD + BLOCK;

#[derive(Clone, Copy)]
pub(super) enum Id {
    Text(u32),
    Speech(u32),
}

/// A token for [`Language::pass`].
#[derive(Clone, Copy)]
pub(super) struct Input {
    pub id: Id,
    /// The sentence it belongs to.
    pub of: usize,
    /// Whether to say what comes next.
    pub wants: bool,
}

/// What [`Language::pass`] says about the tokens that want it, in their order.
#[derive(Default)]
pub(super) struct Output {
    /// `[wanted][SPEECHES]`
    pub logits: Vec<f32>,
    /// For every wanted token, how much the timing heads look at each text token of its sentence. Every head is divided
    /// by its own sum over the text first, or the ones that mostly look elsewhere would not count.
    pub shares: Vec<f32>,
}

impl Language {
    pub fn new(weights: &Weights) -> Result<Self> {
        let layer = |i: usize| {
            let linear = |name: &str, [outputs, inputs]: [usize; 2]| {
                Linear::new(weights, &format!("t3.tfmr.h.{i}.{name}"), [outputs, inputs])
            };
            Ok(Layer {
                norms: [
                    Norm::new(weights, &format!("t3.tfmr.h.{i}.ln_1"))?,
                    Norm::new(weights, &format!("t3.tfmr.h.{i}.ln_2"))?,
                ],
                projections: linear("attn.c_attn", [3 * WIDTH, WIDTH])?,
                attention_out: linear("attn.c_proj", [WIDTH, WIDTH])?,
                inner: linear("mlp.c_fc", [4 * WIDTH, WIDTH])?,
                out: linear("mlp.c_proj", [WIDTH, 4 * WIDTH])?,
            })
        };
        let head = Linear::new(weights, "t3.speech_head", [SPEECHES, WIDTH])?;
        let is_int8 = matches!(head.matrix, Matrix::Int8(_));
        check!(!is_int8 || cpu::has_dotprod(), "Chatterbox Nano needs a CPU with int8 dot products (ARMv8.2)");
        let texts = "t3.text_emb.weight";
        let timing = weights.i32("timing.heads")?;
        let is_known =
            |&[layer, head]: &[i32; 2]| (0..LAYERS as i32).contains(&layer) && (0..HEADS as i32).contains(&head);
        let timing: Vec<_> = timing.as_chunks().0.iter().filter(|pair| is_known(pair)).collect();
        let timing =
            timing.into_iter().map(|&[layer, head]| layer as usize * HEADS + head as usize).collect::<Vec<_>>();
        Ok(Self {
            layers: (0..LAYERS).map(layer).collect::<Result<_>>()?,
            norm: Norm::new(weights, "t3.tfmr.ln_f")?,
            head,
            speaker: Linear::new(weights, "t3.cond_enc.spkr_enc", [WIDTH, 256])?,
            texts: if is_int8 {
                Table::Halves(weights.halves(texts, TEXTS * WIDTH)?)
            } else {
                Table::Floats(weights.f32(texts, TEXTS * WIDTH)?)
            },
            speeches: weights.f32("t3.speech_emb.weight", SPEECHES * WIDTH)?,
            positions: weights.f32("t3.tfmr.wpe.weight", POSITIONS * WIDTH)?,
            timing: timing.try_into().map_err(|_| Error::new("timing.heads does not name four heads"))?,
        })
    }

    pub fn is_int8(&self) -> bool {
        matches!(self.head.matrix, Matrix::Int8(_))
    }

    /// An empty cache.
    pub fn cache(&self) -> Cache {
        let store =
            if self.is_int8() && cpu::has_fp16() { Store::Halves(Vec::new()) } else { Store::Floats(Vec::new()) };
        Cache { store, len: 0, texts: 0 }
    }

    /// How many positions a voice takes: how it sounds, then what it says.
    pub fn positions(voice: &Voice) -> usize {
        1 + voice.prompt.len()
    }

    /// Reads a voice.
    pub fn prefix(&self, rt: &mut Runtime, voice: &Voice) -> Prefix {
        let len = Self::positions(voice);
        let mut embedded = vec![0.0; len * WIDTH];
        let (speaker, prompt) = embedded.split_at_mut(WIDTH);
        self.speaker.run(&mut rt.pool, &voice.speaker, speaker);
        for (x, &id) in prompt.as_chunks_mut::<WIDTH>().0.iter_mut().zip(&voice.prompt) {
            self.embed(Id::Speech(id), x);
        }
        let nothing = Prefix { len: 0, store: PrefixStore::Int8(Vec::new()) };
        let mut cache = self.cache();
        for x in embedded.chunks_mut(TOGETHER * WIDTH) {
            let positions = cache.extend(x.len() / WIDTH);
            let of = vec![0; positions.len()];
            self.layers(rt, &nothing, &mut [&mut cache], &Tokens { of, positions, wanted: Vec::new() }, x);
        }
        let store =
            if self.is_int8() { PrefixStore::Int8(cache.to_int8(&mut rt.pool)) } else { PrefixStore::Floats(cache) };
        Prefix { len, store }
    }

    fn embed(&self, id: Id, x: &mut [f32]) {
        match (id, &self.texts) {
            (Id::Speech(id), _) => x.copy_from_slice(row(&self.speeches, id as usize)),
            (Id::Text(id), Table::Floats(texts)) => x.copy_from_slice(row(texts, id as usize)),
            (Id::Text(id), Table::Halves(texts)) => {
                let numbers = row(texts, id as usize).as_chunks().0;
                x.as_chunks_mut().0.iter_mut().zip(numbers).for_each(|(x, half)| F32x4::from_half(half).store(x));
            }
        }
    }

    /// Reads one or more tokens. Those of one sentence are in order, and its text comes before its speech. What it says
    /// about a sentence does not depend on the others.
    pub fn pass(
        &self,
        rt: &mut Runtime,
        prefix: &Prefix,
        caches: &mut [&mut Cache],
        inputs: &[Input],
        out: &mut Output,
    ) {
        let mut x = vec![0.0; inputs.len() * WIDTH];
        let mut positions = Vec::with_capacity(inputs.len());
        for (input, x) in inputs.iter().zip(x.as_chunks_mut::<WIDTH>().0.iter_mut()) {
            self.embed(input.id, x);
            let cache = &mut *caches[input.of];
            if matches!(input.id, Id::Text(_)) {
                assert_eq!(cache.texts, cache.len, "text after speech");
                cache.texts += 1;
            }
            positions.extend(cache.extend(1));
        }
        let of: Vec<_> = inputs.iter().map(|input| input.of).collect();
        let wanted: Vec<_> = (0..inputs.len()).filter(|&t| inputs[t].wants).collect();
        let tokens = Tokens { of, positions, wanted };
        let heads = self.layers(rt, prefix, caches, &tokens, &mut x);
        out.shares.clear();
        out.shares.resize(heads[0].len(), 0.0);
        for head in heads {
            out.shares.iter_mut().zip(head).for_each(|(mean, share)| *mean += share / TIMING as f32);
        }
        let mut normed = vec![0.0; tokens.wanted.len() * WIDTH];
        for (y, &t) in normed.as_chunks_mut::<WIDTH>().0.iter_mut().zip(&tokens.wanted) {
            self.norm.run(row(&x, t), y);
        }
        out.logits.resize(tokens.wanted.len() * SPEECHES, 0.0);
        if !normed.is_empty() {
            self.head.run(&mut rt.pool, &normed, &mut out.logits);
        }
    }

    /// Takes embedded tokens through all layers. Returns the shares of each timing head.
    fn layers(
        &self,
        rt: &mut Runtime,
        prefix: &Prefix,
        caches: &mut [&mut Cache],
        tokens: &Tokens,
        x: &mut [f32],
    ) -> [Vec<f32>; TIMING] {
        for (x, position) in x.as_chunks_mut::<WIDTH>().0.iter_mut().zip(&tokens.positions) {
            let learned = row(&self.positions, prefix.len + position);
            x.iter_mut().zip(learned).for_each(|(x, learned)| *x += learned);
        }
        let count = tokens.of.len();
        let mut normed = vec![0.0; count * WIDTH];
        let mut projected = vec![0.0; count * 3 * WIDTH];
        let mut inner = vec![0.0; count * 4 * WIDTH];
        let mut out = vec![0.0; count * WIDTH];
        let mut shares = Default::default();
        let pool = &mut rt.pool;
        for (l, layer) in self.layers.iter().enumerate() {
            layer.norms[0].run_all(x, &mut normed);
            layer.projections.run(pool, &normed, &mut projected);
            let of_tokens =
                tokens.of.iter().zip(&tokens.positions).zip(projected.as_chunks::<{ 3 * WIDTH }>().0.iter());
            of_tokens.for_each(|((of, position), projected)| caches[*of].put(l, *position, projected));
            self.attend(pool, prefix, caches, tokens, l, &projected, &mut normed, &mut shares);
            layer.attention_out.run(pool, &normed, &mut out);
            x.iter_mut().zip(&out).for_each(|(x, y)| *x += y);
            layer.norms[1].run_all(x, &mut normed);
            layer.inner.run(pool, &normed, &mut inner);
            let mut parts: Vec<_> = inner.as_chunks_mut::<{ 4 * WIDTH }>().0.iter_mut().collect();
            pool.for_each_mut(&mut parts, |_, x| gelu(&mut **x));
            layer.out.run(pool, &inner, &mut out);
            x.iter_mut().zip(&out).for_each(|(x, y)| *x += y);
        }
        shares
    }

    /// `out` is `[token][768]`.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        pool: &mut ThreadPool,
        prefix: &Prefix,
        caches: &[&mut Cache],
        tokens: &Tokens,
        layer: usize,
        projected: &[f32],
        out: &mut [f32],
        shares: &mut [Vec<f32>; TIMING],
    ) {
        let count = tokens.of.len();
        let mut heads: [(Vec<f32>, Vec<f32>); HEADS] = Default::default();
        // With one token a head takes a few microseconds, so two threads get them in pairs.
        let per_task = if count == 1 && pool.threads() < 4 { 2 } else { 1 };
        let mut tasks: Vec<_> = heads.chunks_mut(per_task).collect();
        pool.for_each_mut(&mut tasks, |task, heads| {
            for (i, (context, shares)) in heads.iter_mut().enumerate() {
                let head = task * per_task + i;
                let follows_text = self.timing.contains(&(layer * HEADS + head));
                let queries = projected.as_chunks::<{ 3 * WIDTH }>().0.iter().flat_map(|p| &p[head * HEAD..][..HEAD]);
                let queries: Vec<f32> = queries.copied().collect();
                *context = head_context(
                    prefix,
                    caches,
                    tokens,
                    layer * HEADS + head,
                    &queries,
                    follows_text.then_some(shares),
                );
            }
        });
        for (head, (context, own_shares)) in heads.into_iter().enumerate() {
            for (out, context) in out.as_chunks_mut::<WIDTH>().0.iter_mut().zip(context.as_chunks::<HEAD>().0.iter()) {
                out[head * HEAD..][..HEAD].copy_from_slice(context);
            }
            if let Some(i) = self.timing.iter().position(|&timing| timing == layer * HEADS + head) {
                shares[i] = own_shares;
            }
        }
    }
}

/// The tokens of a pass.
struct Tokens {
    of: Vec<usize>,
    /// In their own sentence, after the voice.
    positions: Vec<usize>,
    /// Those that want to know what comes next.
    wanted: Vec<usize>,
}

/// What a head sees, `[token][64]`. Adds how it looks at the text to `shares`.
fn head_context(
    prefix: &Prefix,
    caches: &[&mut Cache],
    tokens: &Tokens,
    head: usize,
    queries: &[f32],
    mut shares: Option<&mut Vec<f32>>,
) -> Vec<f32> {
    let mut contexts = vec![[0.0; COLUMN]; tokens.of.len()];
    let mut of_voice = vec![0.0; tokens.of.len() * prefix.len];
    prefix.scores(head, queries, &mut of_voice);
    let scale = F32x4::splat(1.0 / (HEAD as f32).sqrt());
    for (t, (query, context)) in queries.as_chunks::<HEAD>().0.iter().zip(&mut contexts).enumerate() {
        let of_voice = &mut of_voice[t * prefix.len..][..prefix.len];
        let cache = &caches[tokens.of[t]];
        let mut own = vec![0.0; tokens.positions[t] + 1];
        cache.scores(head, query, &mut own);
        let top = largest(of_voice).max(largest(&own));
        let mut sum = 0.0;
        for scores in [&mut *of_voice, &mut own] {
            let weight = |x: F32x4| math::exp((x - F32x4::splat(top)) * scale);
            map_in_place(scores, weight, |x| first(weight(F32x4::splat(x))));
            sum += scores.iter().sum::<f32>();
        }
        of_voice.iter_mut().chain(&mut own).for_each(|weight| *weight /= sum);
        cache.add_values(head, &own, context);
        if let Some(shares) = shares.as_mut().filter(|_| tokens.wanted.contains(&t)) {
            let text = &own[..cache.texts];
            let sum = text.iter().sum::<f32>().max(f32::MIN_POSITIVE);
            shares.extend(text.iter().map(|weight| weight / sum));
        }
    }
    prefix.add_values(head, &of_voice, &mut contexts);
    contexts.into_flattened()
}

impl Prefix {
    /// How well every query fits to the keys of the voice, `[query][position]`.
    fn scores(&self, head: usize, queries: &[f32], scores: &mut [f32]) {
        match &self.store {
            _ if self.len == 0 => (),
            PrefixStore::Int8(heads) => heads[head][0].borrow().run_here(queries, scores),
            PrefixStore::Floats(cache) => {
                let queries = queries.as_chunks::<HEAD>().0.iter();
                queries
                    .zip(scores.chunks_exact_mut(self.len))
                    .for_each(|(query, scores)| cache.scores(head, query, scores));
            }
        }
    }

    fn add_values(&self, head: usize, weights: &[f32], contexts: &mut [[f32; COLUMN]]) {
        match &self.store {
            _ if self.len == 0 => (),
            PrefixStore::Int8(heads) => {
                let mut values = vec![0.0; contexts.len() * HEAD];
                heads[head][1].borrow().run_here(weights, &mut values);
                contexts.as_flattened_mut().iter_mut().zip(values).for_each(|(sum, value)| *sum += value);
            }
            PrefixStore::Floats(cache) => {
                let weights = weights.chunks_exact(self.len);
                weights.zip(contexts).for_each(|(weights, context)| cache.add_values(head, weights, context));
            }
        }
    }
}

impl Cache {
    /// Forgets the sentence and keeps the memory.
    pub fn clear(&mut self) {
        (self.len, self.texts) = (0, 0);
    }

    /// Makes room for more tokens and returns their positions.
    fn extend(&mut self, count: usize) -> Vec<usize> {
        let new = self.len..self.len + count;
        self.len = new.end;
        match &mut self.store {
            Store::Halves(blocks) => grow(blocks, new.end),
            Store::Floats(blocks) => grow(blocks, new.end),
        }
        new.collect()
    }

    /// Keeps the keys and values of a token, which follow its queries in `projected`.
    fn put(&mut self, layer: usize, position: usize, projected: &[f32]) {
        for head in 0..HEADS {
            let part = |part: usize| &projected[part * WIDTH + head * HEAD..][..HEAD];
            match &mut self.store {
                Store::Halves(blocks) => put(blocks, layer * HEADS + head, position, part(1), part(2)),
                Store::Floats(blocks) => put(blocks, layer * HEADS + head, position, part(1), part(2)),
            }
        }
    }

    /// How well a query fits to the first keys, as many as there is room for in `scores`.
    fn scores(&self, head: usize, query: &[f32; HEAD], scores: &mut [f32]) {
        match &self.store {
            Store::Halves(blocks) => fits(blocks, head, query, scores),
            Store::Floats(blocks) => fits(blocks, head, query, scores),
        }
    }

    fn add_values(&self, head: usize, weights: &[f32], context: &mut [f32; COLUMN]) {
        match &self.store {
            Store::Halves(blocks) => add_values(blocks, head, weights, context),
            Store::Floats(blocks) => add_values(blocks, head, weights, context),
        }
    }

    /// The keys and values of every head as int8.
    fn to_int8(&self, pool: &mut ThreadPool) -> Vec<[OwnInt8Matrix; 2]> {
        let mut heads: Vec<_> = iter::repeat_with(|| None).take(LAYERS * HEADS).collect();
        pool.for_each_mut(&mut heads, |head, matrices| {
            let [keys, values] = match &self.store {
                Store::Halves(blocks) => unpacked(blocks, head, self.len, |&x| first(F32x4::from_half(&[x; 4]))),
                Store::Floats(blocks) => unpacked(blocks, head, self.len, |&x| x),
            };
            *matrices = Some([
                OwnInt8Matrix::new(self.len, HEAD, |position, feature| keys[position * HEAD + feature]),
                OwnInt8Matrix::new(HEAD, self.len, |feature, position| values[position * HEAD + feature]),
            ]);
        });
        heads.into_iter().flatten().collect()
    }
}

fn grow<T: Cell>(blocks: &mut Vec<Block<T>>, len: usize) {
    while blocks.len() * BLOCK < len {
        blocks.push(Block(vec![[T::default(); COLUMN]; LAYERS * HEADS * HEAD_COLUMNS]));
    }
}

impl<T> Block<T> {
    /// Keys and values of a head.
    fn head(&self, head: usize) -> (&[[T; COLUMN]], &[[T; COLUMN]]) {
        self.0[head * HEAD_COLUMNS..][..HEAD_COLUMNS].split_at(HEAD_COLUMNS - BLOCK)
    }
}

fn put<T: Cell>(blocks: &mut [Block<T>], head: usize, position: usize, key: &[f32], value: &[f32]) {
    let columns = &mut blocks[position / BLOCK].0[head * HEAD_COLUMNS..][..HEAD_COLUMNS];
    let (keys, values) = columns.split_at_mut(HEAD_COLUMNS - BLOCK);
    let (position, mut rounded) = (position % BLOCK, [T::default(); HEAD]);
    T::round(key, &mut rounded);
    let columns = &mut keys[position / COLUMN * HEAD..][..HEAD];
    columns.iter_mut().zip(rounded).for_each(|(column, key)| column[position % COLUMN] = key);
    T::round(value, &mut values[position]);
}

fn fits<T: Cell>(blocks: &[Block<T>], head: usize, query: &[f32; HEAD], scores: &mut [f32]) {
    let mut rounded = [T::default(); HEAD];
    T::round(query, &mut rounded);
    let keys = blocks.iter().flat_map(|block| block.head(head).0.as_chunks::<HEAD>().0.iter());
    for (keys, scores) in keys.zip(scores.chunks_mut(COLUMN)) {
        let mut sums = [0.0; COLUMN];
        T::add_product(keys, &rounded, &mut sums);
        scores.copy_from_slice(&sums[..scores.len()]);
    }
}

fn add_values<T: Cell>(blocks: &[Block<T>], head: usize, weights: &[f32], context: &mut [f32; COLUMN]) {
    let mut rounded = [T::default(); BLOCK];
    for (block, weights) in blocks.iter().zip(weights.chunks(BLOCK)) {
        let rounded = &mut rounded[..weights.len()];
        T::round(weights, rounded);
        T::add_product(&block.head(head).1[..weights.len()], rounded, context);
    }
}

/// Keys and values of a head, `[position][feature]`.
fn unpacked<T>(blocks: &[Block<T>], head: usize, len: usize, value: impl Fn(&T) -> f32) -> [Vec<f32>; 2] {
    let mut out = [Vec::with_capacity(len * HEAD), Vec::with_capacity(len * HEAD)];
    for position in 0..len {
        let ((keys, values), at) = (blocks[position / BLOCK].head(head), position % BLOCK);
        out[0].extend(keys[at / COLUMN * HEAD..][..HEAD].iter().map(|column| value(&column[at % COLUMN])));
        out[1].extend(values[at].iter().map(&value));
    }
    out
}

fn row<T>(table: &[T], i: usize) -> &[T] {
    &table[i * WIDTH..][..WIDTH]
}

fn first(x: F32x4) -> f32 {
    let mut lanes = [0.0; 4];
    x.store(&mut lanes);
    lanes[0]
}

fn largest(x: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 16];
    let (chunks, rest) = x.as_chunks::<16>();
    for chunk in chunks {
        lanes.iter_mut().zip(chunk).for_each(|(largest, x)| *largest = if x > largest { *x } else { *largest });
    }
    lanes.iter().chain(rest).fold(f32::NEG_INFINITY, |largest, x| largest.max(*x))
}

/// The approximation of GELU that GPT-2 was made with.
fn gelu(x: &mut [f32]) {
    let s = F32x4::splat;
    let gelu = |x: F32x4| s(0.5) * x * (s(1.0) + math::tanh(s(0.797_884_6) * (x + s(0.044_715) * (x * x * x))));
    map_in_place(x, gelu, |x| first(gelu(s(x))));
}

impl Norm {
    fn new(weights: &Weights, name: &str) -> Result<Self> {
        Ok(Self(weights.f32(&format!("{name}.weight"), WIDTH)?, weights.f32(&format!("{name}.bias"), WIDTH)?))
    }

    fn run_all(&self, x: &[f32], out: &mut [f32]) {
        x.as_chunks::<WIDTH>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<WIDTH>().0.iter_mut())
            .for_each(|(x, out)| self.run(x, out));
    }

    /// Mean 0 and variance 1, then what was learned.
    fn run(&self, x: &[f32], out: &mut [f32]) {
        let sum = |value: &dyn Fn(f32) -> f32| {
            let mut lanes = [0.0; 16];
            for chunk in x.as_chunks::<16>().0 {
                lanes.iter_mut().zip(chunk).for_each(|(sum, x)| *sum += value(*x));
            }
            lanes.iter().sum::<f32>()
        };
        let mean = sum(&|x| x) / WIDTH as f32;
        let variance = sum(&|x| (x - mean) * (x - mean)) / WIDTH as f32;
        let scale = 1.0 / (variance + 1e-5).sqrt();
        let learned = self.0.iter().zip(self.1.iter());
        out.iter_mut().zip(x).zip(learned).for_each(|((y, x), (gain, bias))| *y = (x - mean) * scale * gain + bias);
    }
}

impl Linear {
    fn new(weights: &Weights, name: &str, [outputs, inputs]: [usize; 2]) -> Result<Self> {
        let weight = format!("{name}.weight");
        let matrix = if weights.is_int8(&weight) {
            Matrix::Int8(weights.int8(&weight, [outputs, inputs])?)
        } else {
            let (packed, shape) = weights.packed(&weight)?;
            check!(shape == [outputs, inputs, 1], "{weight} has the shape {shape:?}, not {:?}", [outputs, inputs]);
            Matrix::Floats(packed)
        };
        Ok(Self { matrix, bias: weights.f32(&format!("{name}.bias"), outputs)?, inputs })
    }

    /// `x` is `[token][in]`, `y` is `[token][out]`.
    fn run(&self, pool: &mut ThreadPool, x: &[f32], y: &mut [f32]) {
        let (outputs, inputs) = (self.bias.len(), self.inputs);
        match &self.matrix {
            Matrix::Int8(data) => {
                let matrix = Int8Matrix { packed: &data.packed, scales: &data.scales, outputs, inputs };
                matrix.run(pool, x, y);
            }
            Matrix::Floats(packed) => {
                for (x, y) in x.chunks_exact(inputs).zip(y.chunks_exact_mut(outputs)) {
                    let mut blocks: Vec<_> = y.chunks_mut(8).zip(packed.chunks_exact(8 * inputs)).collect();
                    pool.for_each_mut(&mut blocks, |_, (y, w)| product_of_floats(w, x, y));
                }
            }
        }
        let bias = &*self.bias;
        y.chunks_exact_mut(outputs).for_each(|y| y.iter_mut().zip(bias).for_each(|(y, bias)| *y += bias));
    }
}

/// Up to 8 outputs of a matrix `[in][8]`.
fn product_of_floats(w: &[f32], x: &[f32], y: &mut [f32]) {
    let mut sums = [F32x4::splat(0.0); 2];
    for (w, x) in w.as_chunks::<8>().0.iter().zip(x) {
        let parts = sums.iter_mut().zip(w.as_chunks::<4>().0);
        parts.for_each(|(sum, w)| *sum = sum.add_mul(F32x4::load(w), F32x4::splat(*x)));
    }
    let mut out = [0.0; 8];
    sums.iter().zip(out.as_chunks_mut::<4>().0).for_each(|(sum, out)| sum.store(out));
    y.copy_from_slice(&out[..y.len()]);
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::voice::Voices;
    use super::*;
    use crate::chatterbox::tests::model;

    pub const CASES: [&str; 5] = ["short", "medium", "long", "numbers", "question"];

    pub struct Case {
        pub text: Vec<u32>,
        /// With the one that ends them.
        pub tokens: Vec<u32>,
        pub logits: Vec<f32>,
        pub shares: Vec<f32>,
    }

    pub fn golden() -> Weights {
        Weights::open(model("chatterbox_nano_golden.ktw")).unwrap()
    }

    pub fn floats(golden: &Weights, name: &str) -> Vec<f32> {
        golden.f32(name, golden.shape(name).unwrap().iter().product()).unwrap().to_vec()
    }

    pub fn tokens(golden: &Weights, name: &str) -> Vec<u32> {
        golden.i32(name).unwrap().iter().map(|&token| token as u32).collect()
    }

    pub fn cases() -> Vec<Case> {
        let golden = golden();
        let case = |name: &str| Case {
            text: tokens(&golden, &format!("{name}.text")),
            tokens: tokens(&golden, &format!("{name}.tokens")),
            logits: floats(&golden, &format!("{name}.logits")),
            shares: floats(&golden, &format!("{name}.shares")),
        };
        CASES.map(case).into()
    }

    pub fn load(file: &str) -> (Runtime, Language, Prefix) {
        let mut rt = Runtime::new(4).unwrap();
        let language = Language::new(&Weights::open(model(file)).unwrap()).unwrap();
        let voice = Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("original").unwrap();
        let prefix = language.prefix(&mut rt, &voice);
        (rt, language, prefix)
    }

    /// Logits and shares of every token of the cases, which are read side by side.
    pub fn read(rt: &mut Runtime, language: &Language, prefix: &Prefix, cases: &[&Case]) -> Vec<[Vec<f32>; 2]> {
        let mut caches: Vec<_> = cases.iter().map(|_| language.cache()).collect();
        read_with(rt, language, prefix, cases, &mut caches)
    }

    fn read_with(
        rt: &mut Runtime,
        language: &Language,
        prefix: &Prefix,
        cases: &[&Case],
        caches: &mut [Cache],
    ) -> Vec<[Vec<f32>; 2]> {
        let mut caches: Vec<_> = caches.iter_mut().collect();
        let mut out = Output::default();
        for (of, case) in cases.iter().enumerate() {
            for text in case.text.chunks(TOGETHER) {
                let input = |&id: &u32| Input { id: Id::Text(id), of, wants: false };
                language.pass(rt, prefix, &mut caches, &text.iter().map(input).collect::<Vec<_>>(), &mut out);
            }
        }
        let mut results = vec![[Vec::new(), Vec::new()]; cases.len()];
        for step in 0..cases.iter().map(|case| case.tokens.len()).max().unwrap() {
            let reading: Vec<_> = (0..cases.len()).filter(|&of| step < cases[of].tokens.len()).collect();
            let id = |of: usize| Id::Speech(if step == 0 { START } else { cases[of].tokens[step - 1] });
            let input = |&of: &usize| Input { id: id(of), of, wants: true };
            language.pass(rt, prefix, &mut caches, &reading.iter().map(input).collect::<Vec<_>>(), &mut out);
            let mut shares = &*out.shares;
            for (&of, logits) in reading.iter().zip(out.logits.as_chunks::<SPEECHES>().0.iter()) {
                let own;
                (own, shares) = shares.split_at(cases[of].text.len());
                results[of][0].extend(logits);
                results[of][1].extend(own);
            }
            assert!(shares.is_empty());
        }
        results
    }

    /// Signal to noise in dB.
    pub fn closeness(expected: &[f32], actual: &[f32]) -> f64 {
        assert_eq!(expected.len(), actual.len());
        let square = |x: f32| f64::from(x) * f64::from(x);
        let noise: f64 = expected.iter().zip(actual).map(|(e, a)| square(e - a)).sum();
        10.0 * (expected.iter().map(|e| square(*e)).sum::<f64>() / noise).log10()
    }

    /// How far the probabilities at the model's temperature move, as Kullback and Leibler measure it.
    fn divergence(expected: &[f32], actual: &[f32]) -> f64 {
        let probabilities = |x: &[f32]| {
            let largest = x.iter().copied().fold(f32::MIN, f32::max);
            let p: Vec<_> = x.iter().map(|x| f64::from((x - largest) / 0.8).exp()).collect();
            let sum: f64 = p.iter().sum();
            p.into_iter().map(move |p| p / sum)
        };
        let both = probabilities(expected).zip(probabilities(actual));
        both.filter(|(p, _)| *p > 0.0).map(|(p, q)| p * (p / q.max(1e-300)).ln()).sum()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn logits_and_shares_match_pytorch() {
        let (mut rt, language, prefix) = load("chatterbox_nano_fp32.ktw");
        let cases = cases();
        let read = read(&mut rt, &language, &prefix, &cases.iter().collect::<Vec<_>>());
        for ((case, name), [logits, shares]) in cases.iter().zip(CASES).zip(&read) {
            let (logits, shares) = (closeness(&case.logits, logits), closeness(&case.shares, shares));
            println!("{name}: logits {logits:.1} dB, shares {shares:.1} dB");
            assert!(logits > 80.0 && shares > 60.0, "{name}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn int8_stays_close() {
        let (mut rt, language, prefix) = load("chatterbox_nano.ktw");
        let cases = cases();
        let read = read(&mut rt, &language, &prefix, &cases.iter().collect::<Vec<_>>());
        let rows = |x: &[f32]| x.as_chunks::<SPEECHES>().0.iter().map(|row| row.to_vec()).collect::<Vec<_>>();
        let pairs =
            cases.iter().zip(&read).flat_map(|(case, [logits, _])| rows(&case.logits).into_iter().zip(rows(logits)));
        let moved: Vec<_> = pairs.map(|(expected, actual)| divergence(&expected, &actual)).collect();
        let mean = moved.iter().sum::<f64>() / moved.len() as f64;
        println!(
            "{} tokens, divergence {mean:.5}, worst {:.4}",
            moved.len(),
            moved.iter().copied().fold(0.0, f64::max)
        );
        assert!(mean < 0.005);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn sentences_do_not_influence_each_other() {
        let (mut rt, language, prefix) = load("chatterbox_nano.ktw");
        let mut cases = cases();
        cases.iter_mut().for_each(|case| case.tokens.truncate(60));
        let four: Vec<_> = cases.iter().take(4).collect();
        let together = read(&mut rt, &language, &prefix, &four);
        for (case, together) in four.into_iter().zip(together) {
            assert!(read(&mut rt, &language, &prefix, &[case]) == [together]);
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_cache_can_be_used_again() {
        let (mut rt, language, prefix) = load("chatterbox_nano.ktw");
        let mut cases = cases();
        cases[1].tokens.truncate(150);
        let mut caches = [language.cache()];
        read_with(&mut rt, &language, &prefix, &[&cases[1]], &mut caches);
        caches[0].clear();
        let again = read_with(&mut rt, &language, &prefix, &[&cases[0]], &mut caches);
        assert!(again == read(&mut rt, &language, &prefix, &[&cases[0]]));
    }

    /// `cargo test --release --features chatterbox speed_of_language -- --ignored --nocapture`
    #[test]
    #[ignore = "prints times"]
    fn speed_of_language() {
        let (_, language, prefix) = load("chatterbox_nano.ktw");
        let cases = cases();
        for threads in [1, 2] {
            let mut rt = Runtime::new(threads).unwrap();
            for together in [1, 4] {
                let mut caches: Vec<_> = (0..together).map(|_| language.cache()).collect();
                let mut caches: Vec<_> = caches.iter_mut().collect();
                let mut out = Output::default();
                let mut best = f64::MAX;
                for _ in 0..5 {
                    caches.iter_mut().for_each(|cache| cache.clear());
                    let start = std::time::Instant::now();
                    for id in [START].iter().chain(&cases[1].tokens) {
                        let input = |of| Input { id: Id::Speech(*id), of, wants: true };
                        let inputs: Vec<_> = (0..together).map(input).collect();
                        language.pass(&mut rt, &prefix, &mut caches, &inputs, &mut out);
                    }
                    best = best.min(start.elapsed().as_secs_f64());
                }
                let tokens = (cases[1].tokens.len() + 1) * together;
                println!("{threads} threads, {together} together: {:.3} ms a token", best * 1e3 / tokens as f64);
            }
        }
    }
}
