//! From speech tokens to the spectrogram: starting from noise, a network says in which direction to go.
use super::attention::WIDTH as ATTENTION;
use super::encoder::Encoder;
use super::layers::{Context, Kept, Layer, Norm, Past, Transformer};
use super::sampling::Random;
use super::voice::{Voice, BANDS};
use crate::error::Result;
use crate::kernels::{matvec, mish, Residual};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::{View, Weights};

pub(super) const WIDTH: usize = 256;
const MIDDLE: usize = 12;
/// Transformers after each residual block.
const TRANSFORMERS: usize = 4;
/// Frames for each speech token.
pub(super) const FRAMES: usize = 2;
/// Of the noise that a voice's clip starts from. It is always the same, or the voice would not be.
const CLIP_SEED: u64 = 0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Method {
    /// One step, with the clip computed beforehand.
    Fast,
    /// Two steps, with the clip computed beforehand.
    Balanced,
    /// Two steps, and the clip is computed with every piece.
    Original,
}

impl Method {
    /// Which of a [`Block`]'s times to go through, and how far to go each time.
    pub(super) fn steps(self) -> (std::ops::Range<usize>, f32) {
        match self {
            Self::Original | Self::Balanced => (0..2, 0.5),
            Self::Fast => (2..3, 1.0),
        }
    }

    /// Whether it uses a [`Clip`] that is computed beforehand.
    pub(super) fn prepares(self) -> bool {
        self != Self::Original
    }
}

pub(super) struct Decoder {
    pub(super) encoder: Encoder,
    speaker: [View<f32>; 2],
    pub(super) first: Block,
    pub(super) middle: Vec<Block>,
    pub(super) last: Block,
    /// Convolutions after the first and the last block.
    pub(super) down: Layer,
    pub(super) up: Layer,
    pub(super) end: (Layer, Norm),
    pub(super) project: Layer,
    pub(super) halves: bool,
}

/// A residual block, and then transformers.
pub(super) struct Block {
    pub(super) layers: [(Layer, Norm); 2],
    pub(super) skip: Layer,
    /// What is added between the layers in each step: the two of the original, then the single one of the fast method.
    pub(super) times: [View<f32>; 3],
    pub(super) transformers: Vec<Transformer>,
}

/// What pieces need of the voice's clip, for a method that [`prepares`](Method::prepares), and only for that one.
pub(super) struct Clip {
    pub method: Method,
    kept: Kept,
}

impl Decoder {
    #[cfg(test)]
    pub fn reach(&self) -> usize {
        self.encoder.reach()
    }

    pub fn new(weights: &Weights) -> Result<Self> {
        const NAME: &str = "flow.decoder.estimator";
        let conv = |name: &str, [outputs, inputs, taps]: [usize; 3]| {
            Layer::new(weights, &format!("{NAME}.{name}"), [outputs, inputs, taps])
        };
        let with_norm = |name: &str, inputs: usize| -> Result<_> {
            let norm = Norm::new(weights, &format!("{NAME}.{name}.block.2"), WIDTH, 1e-5)?;
            Ok((conv(&format!("{name}.block.0"), [WIDTH, inputs, 3])?, norm))
        };
        let block = |kind: &str, i: usize, inputs: usize| {
            let name = format!("{kind}_blocks.{i}");
            let transformer = |j: usize| {
                let name = format!("{name}.1.{j}");
                Ok(Transformer {
                    norm: Norm::new(weights, &format!("{NAME}.{name}.norm1"), WIDTH, 1e-5)?,
                    projections: conv(&format!("{name}.attn1.qkv"), [3 * ATTENTION, WIDTH, 1])?,
                    out: conv(&format!("{name}.attn1.to_out.0"), [WIDTH, ATTENTION, 1])?,
                    inner_norm: Norm::new(weights, &format!("{NAME}.{name}.norm3"), WIDTH, 1e-5)?,
                    inner: conv(&format!("{name}.ff.net.0.proj"), [4 * WIDTH, WIDTH, 1])?,
                    inner_out: conv(&format!("{name}.ff.net.2"), [WIDTH, 4 * WIDTH, 1])?,
                })
            };
            let time = |step: usize| weights.f32(&format!("time.{step}.{kind}.{i}"), WIDTH);
            Ok(Block {
                layers: [
                    with_norm(&format!("{name}.0.block1"), inputs)?,
                    with_norm(&format!("{name}.0.block2"), WIDTH)?,
                ],
                skip: conv(&format!("{name}.0.res_conv"), [WIDTH, inputs, 1])?,
                times: [time(0)?, time(1)?, time(2)?],
                transformers: (0..TRANSFORMERS).map(transformer).collect::<Result<_>>()?,
            })
        };
        let speaker = "flow.spk_embed_affine_layer";
        Ok(Self {
            encoder: Encoder::new(weights)?,
            speaker: [
                weights.f32(&format!("{speaker}.weight"), BANDS * 192)?,
                weights.f32(&format!("{speaker}.bias"), BANDS)?,
            ],
            first: block("down", 0, 4 * BANDS)?,
            middle: (0..MIDDLE).map(|i| block("mid", i, WIDTH)).collect::<Result<_>>()?,
            last: block("up", 0, 2 * WIDTH)?,
            down: conv("down_blocks.0.2", [WIDTH, WIDTH, 3])?,
            up: conv("up_blocks.0.2", [WIDTH, WIDTH, 3])?,
            end: with_norm("final_block", WIDTH)?,
            project: conv("final_proj", [BANDS, WIDTH, 1])?,
            halves: conv("final_proj", [BANDS, WIDTH, 1])?.takes_halves(),
        })
    }

    /// Drops what the encoder keeps from one piece to the next.
    pub fn trim(&mut self) {
        self.encoder.trim();
    }

    /// Computes what all pieces with this voice have in common.
    pub fn clip(&self, rt: &mut Runtime, voice: &Voice, method: Method) -> Clip {
        self.clip_with(rt, voice, method, &clip_noise(rt, voice))
    }

    fn clip_with(&self, rt: &mut Runtime, voice: &Voice, method: Method, noise: &Tensor) -> Clip {
        let mut kept = Kept::new();
        let past = Past::Keep { to: &mut kept, end: voice.kept() };
        self.steps(&mut Context { rt, past, halves: self.halves }, voice, &voice.clip, 0, method, noise);
        Clip { method, kept }
    }

    /// `[BANDS][2 * tokens]`. The last three tokens should be silence, as the first layer looks ahead.
    pub fn spectrogram(
        &self,
        rt: &mut Runtime,
        voice: &Voice,
        clip: Option<&Clip>,
        tokens: &[u32],
        method: Method,
        random: &mut Random,
    ) -> Tensor {
        let noise = self.noise(rt, voice, tokens.len(), random);
        self.run(rt, voice, clip, tokens, method, &noise)
    }

    /// What a piece of so many tokens starts from, after the noise of the voice's clip.
    pub fn noise(&self, rt: &Runtime, voice: &Voice, tokens: usize, random: &mut Random) -> Tensor {
        let start = clip_noise(rt, voice);
        let mut noise = Tensor::new(&rt.scratch, BANDS, start.len() + FRAMES * tokens);
        for (row, start) in noise.rows_mut().zip(start.rows()) {
            row[..start.len()].copy_from_slice(start);
            random.normal(&mut row[start.len()..]);
        }
        noise
    }

    /// `noise` begins with the clip's.
    pub(super) fn run(
        &self,
        rt: &mut Runtime,
        voice: &Voice,
        clip: Option<&Clip>,
        tokens: &[u32],
        method: Method,
        noise: &Tensor,
    ) -> Tensor {
        debug_assert!(clip.is_none_or(|clip| clip.method == method), "a clip for another method");
        let (past, before) = match clip.filter(|clip| method.prepares() && clip.method == method) {
            Some(Clip { kept: from, .. }) => (Past::Follow { from, tail: 0, attention: 0 }, voice.kept()),
            None => (Past::None, 0),
        };
        let tokens = [&voice.clip[before..], tokens].concat();
        let mut cx = Context { rt, past, halves: self.halves };
        let x = self.steps(&mut cx, voice, &tokens, before, method, noise);
        let start = FRAMES * (voice.clip.len() - before);
        let scratch = &cx.rt.scratch;
        Tensor::from_rows(scratch, BANDS, x.len() - start, |c, row| row.copy_from_slice(&x.row(c)[start..]))
    }

    /// `tokens` follow the first `before` of the clip. The first [`BANDS`] rows of the result are their spectrogram.
    fn steps(
        &self,
        cx: &mut Context,
        voice: &Voice,
        tokens: &[u32],
        before: usize,
        method: Method,
        noise: &Tensor,
    ) -> Tensor {
        let encoded = self.encoder.run(cx, tokens, before);
        cx.rt.stage_done("encoder");
        let mut x = self.input(cx.rt, voice, Some(&encoded), encoded.len(), FRAMES * before, noise);
        drop(encoded);
        let (steps, size) = method.steps();
        for step in steps {
            let velocity = self.velocity(cx, &x, step);
            cx.rt.observe(&format!("step.{step}"), &velocity);
            for (x, velocity) in x.rows_mut().zip(velocity.rows()) {
                x.iter_mut().zip(velocity).for_each(|(x, velocity)| *x += size * velocity);
            }
        }
        cx.rt.stage_done("decoder");
        x
    }

    /// What a step starts from, for `len` frames after the first `before` of the clip: the spectrogram on its way from noise
    /// to speech, what the encoder made (zeros if it is not known yet), how the voice sounds, and the clip's spectrogram.
    pub(super) fn input(
        &self,
        rt: &mut Runtime,
        voice: &Voice,
        encoded: Option<&Tensor>,
        len: usize,
        before: usize,
        noise: &Tensor,
    ) -> Tensor {
        let speaker = self.speaker(voice);
        rt.observe_slice("speaker", &speaker, &[1, BANDS]);
        let clip_frames = FRAMES * voice.clip.len();
        Tensor::from_rows(&rt.scratch, 4 * BANDS, len, |c, row| match (c / BANDS, c % BANDS) {
            (0, band) => row.copy_from_slice(&noise.row(band)[before..before + len]),
            (1, band) => match encoded {
                Some(encoded) => row.copy_from_slice(encoded.row(band)),
                None => row.fill(0.0),
            },
            (2, band) => row.fill(speaker[band]),
            (_, band) => {
                let clip = &voice.clip_mel[band * clip_frames + before..(band + 1) * clip_frames];
                let clip = &clip[..clip.len().min(len)];
                row[..clip.len()].copy_from_slice(clip);
                row[clip.len()..].fill(0.0);
            }
        })
    }

    fn velocity(&self, cx: &mut Context, x: &Tensor, step: usize) -> Tensor {
        let skip = self.first.run(cx, x, step);
        let mut x = self.down.causal(cx, &skip, Residual::None);
        for block in &self.middle {
            x = block.run(cx, &x, step);
        }
        let mut both = Tensor::new(&cx.rt.scratch, 2 * WIDTH, x.len());
        both.copy_rows(0, &x);
        both.copy_rows(WIDTH, &skip);
        drop((x, skip));
        let x = self.last.run(cx, &both, step);
        drop(both);
        let x = self.up.causal(cx, &x, Residual::None);
        let mut x = self.end.0.causal(cx, &x, Residual::None);
        self.end.1.run(cx.rt, &mut x);
        mish(&mut cx.rt.pool, &mut x);
        self.project.causal(cx, &x, Residual::None)
    }

    fn speaker(&self, voice: &Voice) -> Vec<f32> {
        let length = voice.clip_speaker.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        let direction: Vec<_> = voice.clip_speaker.iter().map(|x| x / length).collect();
        matvec(&self.speaker[0], &self.speaker[1], &direction)
    }
}

impl Block {
    fn run(&self, cx: &mut Context, x: &Tensor, step: usize) -> Tensor {
        let [(first, first_norm), (second, second_norm)] = &self.layers;
        let mut y = first.causal(cx, x, Residual::None);
        first_norm.run(cx.rt, &mut y);
        mish(&mut cx.rt.pool, &mut y);
        let time = &self.times[step];
        cx.rt.pool.for_each_row(&mut y, |c, row| row.iter_mut().for_each(|x| *x += time[c]));
        let mut y = second.causal(cx, &y, Residual::None);
        second_norm.run(cx.rt, &mut y);
        mish(&mut cx.rt.pool, &mut y);
        let x = self.skip.causal(cx, x, Residual::Add(&y));
        self.transformers.iter().fold(x, |x, transformer| transformer.run(cx, &x, None))
    }
}

fn clip_noise(rt: &Runtime, voice: &Voice) -> Tensor {
    let mut random = Random::new(CLIP_SEED, 0);
    Tensor::from_rows(&rt.scratch, BANDS, FRAMES * voice.clip.len(), |_, row| random.normal(row))
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::language::tests::{closeness, floats, golden, tokens, CASES};
    use super::super::tests::model;
    use super::super::voice::Voices;
    use super::*;
    use crate::tensor::Scratch;
    use std::sync::mpsc;

    pub const FP32: &str = "chatterbox_nano_fp32.ktw";
    const MIXED: &str = "chatterbox_nano.ktw";
    const SILENCE: u32 = 4299;
    /// With the names of PyTorch's results.
    pub const METHODS: [(Method, &str); 3] = [
        (Method::Original, "mel.original"),
        (Method::Balanced, "mel.original.frozen"),
        (Method::Fast, "mel.fast.frozen"),
    ];

    fn load(file: &str) -> (Runtime, Decoder, Voice) {
        let rt = Runtime::new(4).unwrap();
        let weights = Weights::open(model(file)).unwrap();
        let decoder = Decoder::new(&weights).unwrap();
        (rt, decoder, Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("original").unwrap())
    }

    /// The speech tokens of a case with the silence behind them, and the noise that PyTorch started from.
    pub fn saved(golden: &Weights, case: &str) -> (Vec<u32>, Tensor) {
        let mut tokens = tokens(golden, &format!("{case}.tokens"));
        tokens.pop();
        tokens.extend([SILENCE; 3]);
        let noise = floats(golden, &format!("{case}.noise"));
        let frames = noise.len() / BANDS;
        let noise = Tensor::from_rows(&Scratch::new(), BANDS, frames, |c, row| {
            row.copy_from_slice(&noise[c * frames..][..frames]);
        });
        (tokens, noise)
    }

    pub fn flat(tensor: &Tensor) -> Vec<f32> {
        tensor.rows().flatten().copied().collect()
    }

    /// Runs the original method and compares what is observed on the way.
    pub fn check_stages(file: &str, cases: &[&str], stages: &[&str], limit: f64) {
        let ((mut rt, decoder, voice), golden) = (load(file), golden());
        for case in cases {
            let (send, receive) = mpsc::channel();
            rt.observer = Some(Box::new(move |name, values, _| send.send((name.to_owned(), values.to_vec())).unwrap()));
            let (tokens, noise) = saved(&golden, case);
            decoder.run(&mut rt, &voice, None, &tokens, Method::Original, &noise);
            rt.observer = None;
            let seen: Vec<_> = receive.iter().collect();
            for stage in stages {
                let (_, values) = seen.iter().find(|(name, _)| name == stage).unwrap();
                let closeness = closeness(&floats(&golden, &format!("{case}.{stage}")), values);
                println!("{case}, {stage}: {closeness:.1} dB");
                assert!(closeness > limit, "{case}, {stage}: {closeness:.1} dB");
            }
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn each_step_matches_pytorch() {
        check_stages(FP32, &["short", "medium"], &["speaker", "step.0", "step.1"], 90.0);
    }

    /// The lowest closeness of the cases, for every method.
    fn spectrograms(file: &str, cases: &[&str]) -> [f64; 3] {
        let ((mut rt, decoder, voice), golden) = (load(file), golden());
        let mut lowest = [f64::MAX; 3];
        for case in cases {
            let (tokens, noise) = saved(&golden, case);
            for (i, (method, name)) in METHODS.into_iter().enumerate() {
                let clip = method.prepares().then(|| decoder.clip_with(&mut rt, &voice, method, &noise));
                let mel = decoder.run(&mut rt, &voice, clip.as_ref(), &tokens, method, &noise);
                let closeness = closeness(&floats(&golden, &format!("{case}.{name}")), &flat(&mel));
                println!("{case}, {name}: {closeness:.1} dB");
                lowest[i] = lowest[i].min(closeness);
            }
        }
        lowest
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn all_methods_match_pytorch() {
        let lowest = spectrograms(FP32, &["short", "medium"]);
        assert!(lowest.iter().all(|closeness| *closeness > 90.0), "{lowest:?}");
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn spectrogram_matches_pytorch() {
        let lowest = spectrograms(MIXED, &CASES);
        assert!(lowest.iter().all(|closeness| *closeness > 55.0), "{lowest:?}");
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn one_token_works() {
        let (mut rt, decoder, voice) = load(MIXED);
        for (method, _) in METHODS {
            let clip = decoder.clip(&mut rt, &voice, method);
            let mel = decoder.spectrogram(&mut rt, &voice, Some(&clip), &[SILENCE], method, &mut Random::new(1, 0));
            assert_eq!((mel.channels(), mel.len()), (BANDS, 2));
            assert!(mel.rows().flatten().all(|x| x.is_finite()));
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_voice_starts_the_same_every_time() {
        let (mut rt, decoder, voice) = load(MIXED);
        let tokens = [SILENCE; 20];
        let clips = [0, 1].map(|_| decoder.clip(&mut rt, &voice, Method::Fast));
        let mut speak = |clip, seed| {
            let random = &mut Random::new(seed, 0);
            flat(&decoder.spectrogram(&mut rt, &voice, Some(clip), &tokens, Method::Fast, random))
        };
        let first = speak(&clips[0], 1);
        assert_eq!(first, speak(&clips[1], 1));
        assert_eq!(first, speak(&clips[0], 1));
        assert_ne!(first, speak(&clips[0], 2));
    }

    /// The longest piece needs positions that the first ones do not.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_long_piece_after_a_short_one_works() {
        let (mut rt, decoder, voice) = load(MIXED);
        let clip = decoder.clip(&mut rt, &voice, Method::Fast);
        let tokens: Vec<u32> = (0..1004).map(|i| i * 6).collect();
        let mut speak = |count: usize| {
            let random = &mut Random::new(1, 0);
            decoder.spectrogram(&mut rt, &voice, Some(&clip), &tokens[..count], Method::Fast, random)
        };
        let short = flat(&speak(10));
        assert_eq!(speak(1004).len(), 2008);
        assert_eq!(short, flat(&speak(10)));
    }

    #[test]
    #[ignore = "prints times"]
    fn speed_of_the_spectrogram() {
        let golden = golden();
        for file in [MIXED, FP32] {
            let (mut rt, decoder, voice) = load(file);
            rt.pool = crate::pool::ThreadPool::new(2).unwrap();
            let (tokens, noise) = saved(&golden, "medium");
            for (method, _) in METHODS {
                let clip = decoder.clip_with(&mut rt, &voice, method, &noise);
                rt.scratch.reset_peak();
                let time = |_| {
                    let start = std::time::Instant::now();
                    decoder.run(&mut rt, &voice, Some(&clip), &tokens, method, &noise);
                    start.elapsed().as_secs_f64() * 1e3
                };
                let best = (0..5).map(time).fold(f64::MAX, f64::min);
                println!("{file}, {method:?}: {best:.0} ms, {} MB", rt.scratch.peak_bytes() >> 20);
            }
        }
    }
}
