//! From the spectrogram to sound. A small network finds the pitch, from which the [`Excitation`] is made. Three stages
//! then raise the spectrogram's rate from 50 to 6000 frames a second, each with a look at the excitation's own
//! spectrum, and what comes out is again a spectrum, of a transform with 16 points.
use super::excitation::{Excitation, FRAME, VOICED};
use super::layers::Layer;
use super::sampling::Random;
use super::voice::BANDS;
use crate::error::Result;
use crate::kernels::{activate, activate_to_half, elu, half, leaky_relu, Activation, Affine, FourierConv, Residual};
use crate::math;
use crate::runtime::Runtime;
use crate::simd::{map, F32x4};
use crate::spectral::Fourier;
use crate::tensor::{Tensor, PAD};
use crate::weights::{View, Weights};
use std::f32::consts::{FRAC_PI_2, PI};
#[cfg(any(test, vulkan))]
use std::ops::Range;
use std::sync::OnceLock;

/// Channels before the first stage. Every stage halves them.
const CHANNELS: usize = 512;
const FFT: usize = 16;
const HOP: usize = 4;
pub(super) const BINS: usize = FFT / 2 + 1;
/// How much each stage raises the rate, and the taps of its transposed convolution.
const STAGES: [(usize, usize); 3] = [(8, 16), (5, 11), (3, 7)];
/// Steps and taps of the convolutions that lower the excitation's rate to that of each stage.
const LOWER: [(usize, usize); 3] = [(15, 30), (3, 6), (1, 1)];
/// Taps of the blocks for the excitation in each stage, and of those that follow in every stage.
const EXCITATION_TAPS: [usize; 3] = [7, 7, 11];
const TAPS: [usize; 3] = [3, 7, 11];
pub(super) const DILATIONS: [usize; 3] = [1, 3, 5];
/// From this many taps on, convolutions in half precision go through Fourier transforms.
const LONG: usize = 7;
const PITCH_LAYERS: usize = 5;
/// Frames after which stored noise repeats: 5 seconds.
pub(super) const LOOP: usize = 250;
const LIMIT: f32 = 0.99;

pub(super) struct Vocoder {
    pitch: Vec<Layer>,
    pitch_out: Layer,
    excitation: Excitation,
    fourier: Fourier<FFT, HOP, BINS>,
    pub(super) first: Layer,
    pub(super) stages: Vec<Stage>,
    pub(super) last: Layer,
}

pub(super) struct Stage {
    /// The transposed convolution as one ordinary convolution for each output between two inputs.
    pub(super) phases: Vec<Layer>,
    pub(super) bias: View<f32>,
    /// Outputs left out at the start.
    pub(super) cut: usize,
    /// The excitation's spectrum at the rate of this stage: a matrix with `[bin][tap]` as inputs.
    lower: Layer,
    lower_step: usize,
    lower_taps: usize,
    pub(super) excitation: Block,
    pub(super) blocks: Vec<Block>,
}

/// Three times two convolutions, each after a Snake function.
pub(super) struct Block(pub(super) Vec<[Active; 2]>);

pub(super) struct Active {
    pub(super) alpha: View<f32>,
    pub(super) conv: Layer,
    /// The same convolution through Fourier transforms, made at the first use. It is four times as large.
    fourier: OnceLock<FourierConv>,
}

impl Vocoder {
    pub fn new(weights: &Weights) -> Result<Self> {
        let pitch = |i: usize| {
            let inputs = if i == 0 { BANDS } else { CHANNELS };
            Layer::new(weights, &format!("voc.f0_predictor.condnet.{}", 2 * i), [CHANNELS, inputs, 3])
        };
        Ok(Self {
            pitch: (0..PITCH_LAYERS).map(pitch).collect::<Result<_>>()?,
            pitch_out: Layer::new(weights, "voc.f0_predictor.classifier", [1, CHANNELS, 1])?,
            excitation: Excitation::new(weights)?,
            fourier: Fourier::new(),
            first: Layer::new(weights, "voc.conv_pre", [CHANNELS, BANDS, 7])?,
            stages: (0..STAGES.len()).map(|i| Stage::new(weights, i)).collect::<Result<_>>()?,
            last: Layer::new(weights, "voc.conv_post", [2 * BINS, CHANNELS >> STAGES.len(), 7])?,
        })
    }

    /// [`FRAME`] samples for every frame of `mel`.
    pub fn run(&self, rt: &mut Runtime, mel: &Tensor, random: &mut Random) -> Vec<f32> {
        let pitch = self.pitch(rt, mel);
        rt.stage_done("pitch");
        let excitation = self.excitation(rt, &pitch, random);
        rt.stage_done("excitation");
        self.sound(rt, mel, &excitation)
    }

    /// [`FRAME`] samples for every frame of the pitch.
    pub fn excitation(&self, rt: &mut Runtime, pitch: &[f32], random: &mut Random) -> Vec<f32> {
        self.excitation.run(rt, pitch, random)
    }

    /// The excitation without a pitch, for `frames` frames from `first` on, of noise that repeats every [`LOOP`] frames and
    /// is always the same.
    #[cfg(any(test, vulkan))]
    pub fn looped(&self, rt: &mut Runtime, first: usize, frames: usize) -> Vec<f32> {
        let mut round = vec![0.0; LOOP * FRAME];
        Random::new(1, 0).normal(&mut round);
        let noise = (0..frames * FRAME).map(|i| round[(first * FRAME + i) % round.len()]).collect();
        self.excitation.of_noise(rt, noise)
    }

    /// Drops what makes convolutions fast, and is made again when needed: 145 MB, or nothing on Apple's path.
    pub fn trim(&mut self) {
        let blocks = self.stages.iter_mut().flat_map(|stage| stage.blocks.iter_mut().chain([&mut stage.excitation]));
        blocks.flat_map(|block| &mut block.0).flatten().for_each(|active| active.fourier = OnceLock::new());
    }

    #[cfg(test)]
    pub fn is_trimmed(&self) -> bool {
        let mut blocks = self.stages.iter().flat_map(|stage| stage.blocks.iter().chain([&stage.excitation]));
        blocks.all(|block| block.0.iter().flatten().all(|active| active.fourier.get().is_none()))
    }

    /// In Hz, for every frame.
    pub fn pitch(&self, rt: &mut Runtime, mel: &Tensor) -> Vec<f32> {
        let mut x: Option<Tensor> = None;
        for layer in &self.pitch {
            let mut y = Tensor::new(&rt.scratch, CHANNELS, mel.len());
            layer.run(rt, x.as_ref().unwrap_or(mel), &mut y, 1, 1, Residual::None);
            elu(&mut rt.pool, &mut y);
            x = Some(y);
        }
        let mut pitch = Tensor::new(&rt.scratch, 1, mel.len());
        self.pitch_out.run(rt, x.as_ref().unwrap_or(mel), &mut pitch, 1, 0, Residual::None);
        pitch.row(0).iter().map(|x| x.abs()).collect()
    }

    /// What the excitation blocks of each stage start from, for these frames only. The last stage has one step more.
    #[cfg(any(test, vulkan))]
    pub fn steering(&self, rt: &mut Runtime, excitation: &[f32], frames: Range<usize>) -> [Tensor; 3] {
        // The transform and the convolutions behind it look less than a frame away.
        let near = frames.start.saturating_sub(1)..(frames.end + 1).min(excitation.len() / FRAME);
        let shape = self.fourier.analyze(rt, &excitation[near.start * FRAME..near.end * FRAME], |re, im| (re, im));
        std::array::from_fn(|i| {
            let rate = STAGES[..=i].iter().map(|(rate, _)| rate).product::<usize>();
            let first = (frames.start - near.start) * rate;
            self.stages[i].steering(rt, &shape, first, frames.len() * rate + usize::from(i + 1 == STAGES.len()))
        })
    }

    fn sound(&self, rt: &mut Runtime, mel: &Tensor, excitation: &[f32]) -> Vec<f32> {
        let spectrum = self.spectrum(rt, mel, excitation);
        self.finish(rt, spectrum)
    }

    /// The last convolution's result, from which [`finish`](Self::finish) makes sound.
    pub fn spectrum(&self, rt: &mut Runtime, mel: &Tensor, excitation: &[f32]) -> Tensor {
        let shape = self.fourier.analyze(rt, excitation, |re, im| (re, im));
        let mut x = Tensor::new(&rt.scratch, CHANNELS, mel.len());
        self.first.run(rt, mel, &mut x, 1, 3, Residual::None);
        for (i, stage) in self.stages.iter().enumerate() {
            // The last one has one frame more, like the transform.
            x = stage.run(rt, x, &shape, i + 1 == self.stages.len());
        }
        drop(shape);
        leaky_relu(&mut rt.pool, &mut x, 0.01);
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, x.len());
        self.last.run(rt, &x, &mut spectrum, 1, 3, Residual::None);
        drop(x);
        rt.observe("spectrum", &spectrum);
        spectrum
    }

    pub fn finish(&self, rt: &mut Runtime, spectrum: Tensor) -> Vec<f32> {
        let parts = to_complex(rt, &spectrum);
        drop(spectrum);
        let mut sound = self.fourier.synthesize(rt, &parts, |re, im| (re, im));
        sound.iter_mut().for_each(|x| *x = x.clamp(-LIMIT, LIMIT));
        fade_in(&mut sound);
        rt.stage_done("vocoder");
        sound
    }
}

impl Stage {
    fn new(weights: &Weights, i: usize) -> Result<Self> {
        let ((rate, taps), (lower_step, lower_taps)) = (STAGES[i], LOWER[i]);
        let (inputs, channels) = (CHANNELS >> i, CHANNELS >> (i + 1));
        let phase = |r: usize| {
            let shape = [channels, inputs, (taps - r).div_ceil(rate)];
            Layer::new(weights, &format!("voc.ups.{i}.phase.{r}"), shape)
        };
        let block = |j: usize| Block::new(weights, &format!("voc.resblocks.{}", TAPS.len() * i + j), channels, TAPS[j]);
        Ok(Self {
            phases: (0..rate).map(phase).collect::<Result<_>>()?,
            bias: weights.f32(&format!("voc.ups.{i}.bias"), channels)?,
            cut: (taps - rate) / 2,
            lower: Layer::new(weights, &format!("voc.source_downs.{i}"), [channels, 2 * BINS * lower_taps, 1])?,
            lower_step,
            lower_taps,
            excitation: Block::new(weights, &format!("voc.source_resblocks.{i}"), channels, EXCITATION_TAPS[i])?,
            blocks: (0..TAPS.len()).map(block).collect::<Result<_>>()?,
        })
    }

    fn run(&self, rt: &mut Runtime, mut x: Tensor, shape: &Tensor, one_more: bool) -> Tensor {
        leaky_relu(&mut rt.pool, &mut x, 0.1);
        let y = self.raised(rt, &x, usize::from(one_more));
        drop(x);
        let mut y = self.with_excitation(rt, y, shape);
        let mut sum = Tensor::new(&rt.scratch, y.channels(), y.len());
        sum.rows_mut().for_each(|row| row.fill(0.0));
        let (last, others) = self.blocks.split_last().expect("three blocks");
        for block in others {
            let mut copy = Tensor::new(&rt.scratch, y.channels(), y.len());
            rt.pool.for_each_row(&mut copy, |c, row| row.copy_from_slice(y.row(c)));
            block.run(rt, &mut copy);
            rt.pool.for_each_row(&mut sum, |c, row| row.iter_mut().zip(copy.row(c)).for_each(|(sum, x)| *sum += x));
        }
        last.run(rt, &mut y);
        let count = self.blocks.len() as f32;
        rt.pool.for_each_row(&mut sum, |c, row| {
            row.iter_mut().zip(y.row(c)).for_each(|(sum, x)| *sum = (*sum + x) / count);
        });
        sum
    }

    /// `x` at a higher rate, with `more` steps in front, which mirror the start.
    fn raised(&self, rt: &mut Runtime, x: &Tensor, more: usize) -> Tensor {
        let rate = self.phases.len();
        let mut y = Tensor::new(&rt.scratch, self.bias.len(), x.len() * rate + more);
        let halves = self.phases[0].takes_halves().then(|| {
            let mut halves = Tensor::new(&rt.scratch, x.channels(), x.len());
            rt.pool.for_each_row(&mut halves, |c, row| half::from_singles(x.row(c), row));
            halves
        });
        for (r, phase) in self.phases.iter().enumerate() {
            let back = phase.taps() - 1;
            let mut part = Tensor::new(&rt.scratch, y.channels(), x.len() + back);
            match &halves {
                Some(halves) => phase.run_halves(rt, halves, &mut part, 1, back, Residual::None),
                None => phase.run(rt, x, &mut part, 1, back, Residual::None),
            }
            // Step `q` of this part is step `q * rate + r - cut` of the result.
            let skip = self.cut.saturating_sub(r).div_ceil(rate);
            let first = more + skip * rate + r - self.cut;
            rt.pool.for_each_row(&mut y, |c, y| {
                let steps = y.iter_mut().skip(first).step_by(rate);
                steps.zip(&part.row(c)[skip..]).for_each(|(y, x)| *y = x + self.bias[c]);
            });
        }
        if more > 0 {
            y.rows_mut().for_each(|row| row[0] = row[2]);
        }
        y
    }

    /// The excitation's spectrum at the rate of this stage, for `len` steps from `first` on.
    fn steering(&self, rt: &mut Runtime, shape: &Tensor, first: usize, len: usize) -> Tensor {
        let (step, taps) = (self.lower_step, self.lower_taps);
        let mut patches = Tensor::new(&rt.scratch, 2 * BINS * taps, len);
        rt.pool.for_each_row(&mut patches, |c, row| {
            let (values, tap) = (shape.padded_row(c / taps), c % taps);
            for (t, x) in row.iter_mut().enumerate() {
                *x = values.get(PAD + (first + t) * step + tap - step / 2).copied().unwrap_or(0.0);
            }
        });
        let mut lowered = Tensor::new(&rt.scratch, self.bias.len(), len);
        self.lower.run(rt, &patches, &mut lowered, 1, 0, Residual::None);
        lowered
    }

    fn with_excitation(&self, rt: &mut Runtime, mut y: Tensor, shape: &Tensor) -> Tensor {
        let mut added = self.steering(rt, shape, 0, y.len());
        self.excitation.run(rt, &mut added);
        rt.pool.for_each_row(&mut y, |c, row| row.iter_mut().zip(added.row(c)).for_each(|(y, x)| *y += x));
        y
    }
}

impl Block {
    fn new(weights: &Weights, name: &str, channels: usize, taps: usize) -> Result<Self> {
        let active = |half: usize, i: usize| -> Result<_> {
            Ok(Active {
                alpha: weights.f32(&format!("{name}.activations{half}.{i}.alpha"), channels)?,
                conv: Layer::new(weights, &format!("{name}.convs{half}.{i}"), [channels, channels, taps])?,
                fourier: OnceLock::new(),
            })
        };
        Ok(Self((0..DILATIONS.len()).map(|i| Ok([active(1, i)?, active(2, i)?])).collect::<Result<_>>()?))
    }

    fn run(&self, rt: &mut Runtime, x: &mut Tensor) {
        let affine = Affine::identity(x.channels());
        let mut middle = Tensor::new(&rt.scratch, x.channels(), x.len());
        for ([first, second], dilation) in self.0.iter().zip(DILATIONS) {
            first.run(rt, &affine, x, &mut middle, dilation, Residual::None);
            second.run(rt, &affine, &middle, x, 1, Residual::InPlace);
        }
    }
}

impl Active {
    /// `residual` is not a tensor.
    fn run(&self, rt: &mut Runtime, affine: &Affine, x: &Tensor, y: &mut Tensor, dilation: usize, residual: Residual) {
        let (conv, snake) = (&self.conv, Activation::Snake(&self.alpha));
        let pad = (conv.taps() - 1) / 2 * dilation;
        if conv.takes_halves() && conv.taps() < LONG {
            let mut active = Tensor::new(&rt.scratch, x.channels(), x.len());
            activate_to_half(&mut rt.pool, x, affine, snake, &mut active);
            return conv.run_halves(rt, &active, y, dilation, pad, residual);
        }
        let mut active = Tensor::new(&rt.scratch, x.channels(), x.len());
        activate(&mut rt.pool, x, affine, snake, &mut active);
        if conv.takes_halves() {
            let fourier = self.fourier.get_or_init(|| FourierConv::new(conv.halves()));
            fourier.run(&mut rt.pool, &active, y, dilation, matches!(residual, Residual::InPlace));
        } else {
            conv.run(rt, &active, y, dilation, pad, residual);
        }
    }
}

/// Whether any frame has a pitch that counts.
pub(super) fn is_voiced(pitch: &[f32]) -> bool {
    pitch.iter().any(|pitch| *pitch > VOICED)
}

/// The network gives the logarithm of every magnitude, and a number whose sine is the phase. Returns real parts, then
/// imaginary parts.
fn to_complex(rt: &mut Runtime, spectrum: &Tensor) -> Tensor {
    const LOUDEST: f32 = 100.0;
    let single = |f: &dyn Fn(F32x4) -> F32x4, x: f32| {
        let mut out = [0.0; 4];
        f(F32x4::splat(x)).store(&mut out);
        out[0]
    };
    let magnitude = |x: F32x4| math::exp(x).clamp(0.0, LOUDEST);
    let mut parts = Tensor::new(&rt.scratch, 2 * BINS, spectrum.len());
    rt.pool.for_each_row(&mut parts, |c, row| {
        let (bin, turn) = if c < BINS { (c, FRAC_PI_2) } else { (c - BINS, 0.0) };
        // The cosine is the sine a quarter turn on.
        let direction = |x: F32x4| math::sin_large(math::sin_large(x) + F32x4::splat(turn));
        map(spectrum.row(BINS + bin), row, direction, |x| single(&direction, x));
        for (x, log) in row.chunks_mut(4).zip(spectrum.row(bin).chunks(4)) {
            let (mut wide, mut values) = ([0.0; 4], [0.0; 4]);
            wide[..log.len()].copy_from_slice(log);
            magnitude(F32x4::load(&wide)).store(&mut values);
            x.iter_mut().zip(values).for_each(|(x, magnitude)| *x *= magnitude);
        }
    });
    parts
}

/// 20 ms of silence and 20 ms of fading in, as in the original: what comes first still sounds of the voice's clip.
fn fade_in(sound: &mut [f32]) {
    for (i, x) in sound.iter_mut().take(2 * FRAME).enumerate() {
        *x *= match i.checked_sub(FRAME) {
            None => 0.0,
            Some(i) => (1.0 - (PI * i as f32 / (FRAME - 1) as f32).cos()) / 2.0,
        };
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::decoder::{tests::saved, Decoder, Method};
    use super::super::language::tests::{closeness, floats, golden, CASES};
    use super::super::tests::model;
    use super::super::voice::Voices;
    use super::*;
    use crate::tensor::Scratch;
    use std::sync::mpsc;

    const FP32: &str = "chatterbox_nano_fp32.ktw";
    const MIXED: &str = "chatterbox_nano.ktw";

    fn load(file: &str) -> (Runtime, Vocoder) {
        (Runtime::new(4).unwrap(), Vocoder::new(&Weights::open(model(file)).unwrap()).unwrap())
    }

    fn tensor(values: &[f32], channels: usize) -> Tensor {
        let len = values.len() / channels;
        Tensor::from_rows(&Scratch::new(), channels, len, |c, row| row.copy_from_slice(&values[c * len..][..len]))
    }

    /// Closeness to PyTorch of the pitch, of what comes before the last transform, and of the sound, all from PyTorch's
    /// own spectrogram and excitation.
    fn compared(rt: &mut Runtime, vocoder: &Vocoder, golden: &Weights, case: &str) -> [f64; 3] {
        let saved = |name: &str| floats(golden, &format!("{case}.{name}"));
        let mel = tensor(&saved("mel.original"), BANDS);
        let (send, receive) = mpsc::channel();
        rt.observer = Some(Box::new(move |_, values, _| send.send(values.to_vec()).unwrap()));
        let pitch = vocoder.pitch(rt, &mel);
        let sound = vocoder.sound(rt, &mel, &saved("excitation"));
        rt.observer = None;
        let spectrum = receive.iter().next().unwrap();
        let closeness = [
            closeness(&saved("pitch"), &pitch),
            closeness(&saved("spectrum"), &spectrum),
            closeness(&saved("sound"), &sound),
        ];
        println!("{case}: pitch {:.1}, spectrum {:.1}, sound {:.1} dB", closeness[0], closeness[1], closeness[2]);
        closeness
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn pitch_spectrum_and_waveform_match_pytorch() {
        let ((mut rt, vocoder), golden) = (load(FP32), golden());
        for case in ["short", "medium"] {
            let closeness = compared(&mut rt, &vocoder, &golden, case);
            assert!(closeness.iter().all(|closeness| *closeness > 90.0), "{case}: {closeness:?}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn halves_stay_close() {
        let ((mut rt, vocoder), golden) = (load(MIXED), golden());
        for case in CASES {
            let [_, _, sound] = compared(&mut rt, &vocoder, &golden, case);
            // 1 dB below the worst of these texts when this was written.
            let limit = if crate::kernels::uses_accelerate() { 61.7 } else { 46.6 };
            assert!(sound > limit, "{case}: {sound:.1} dB");
        }
    }

    /// Up to rounding, which on NEON is another at the end of a tensor.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn steering_of_a_part_is_a_part_of_the_steering() {
        const FRAMES: usize = 893;
        let (mut rt, vocoder) = load(MIXED);
        let excitation = vocoder.excitation(&mut rt, &[0.0; FRAMES], &mut Random::new(5, 0));
        let whole = vocoder.steering(&mut rt, &excitation, 0..FRAMES);
        for frames in [0..40, 100..300, FRAMES - 7..FRAMES] {
            let parts = vocoder.steering(&mut rt, &excitation, frames.clone());
            for ((part, whole), rate) in parts.iter().zip(&whole).zip([8, 40, 120]) {
                assert_eq!(part.len(), frames.len() * rate + usize::from(rate == 120));
                let of_whole = whole.rows().flat_map(|row| &row[frames.start * rate..][..part.len()]);
                let of_whole: Vec<_> = of_whole.copied().collect();
                let closeness = closeness(&of_whole, &part.rows().flatten().copied().collect::<Vec<_>>());
                assert!(closeness > 100.0, "{frames:?}, rate {rate}: {closeness:.1} dB");
            }
        }
    }

    /// Energy in 40 bands every 20 ms, in dB.
    pub fn bands(sound: &[f32]) -> Vec<[f64; 40]> {
        const WINDOW: usize = 960;
        let turn = |i: usize| (i % WINDOW) as f64 * std::f64::consts::TAU / WINDOW as f64;
        let waves: Vec<_> = (0..WINDOW).map(|i| turn(i).sin_cos()).collect();
        let band =
            |bin: usize| ((1.0 + bin as f64 * 25.0 / 700.0).ln() / (1.0 + 12_000.0 / 700.0f64).ln() * 40.0) as usize;
        let frame = |at: usize| {
            let mut energy = [1e-9; 40];
            for bin in 1..WINDOW / 2 {
                let (mut re, mut im) = (0.0, 0.0);
                for (i, x) in sound[at..at + WINDOW].iter().enumerate() {
                    let (sin, cos) = waves[i * bin % WINDOW];
                    let x = f64::from(*x) * (0.5 - 0.5 * waves[i].1);
                    (re, im) = (re + x * cos, im + x * sin);
                }
                energy[band(bin)] += re * re + im * im;
            }
            energy.map(|energy| 10.0 * energy.log10())
        };
        (0..sound.len() - WINDOW).step_by(480).map(frame).collect()
    }

    /// From speech tokens to sound, where the vocoder makes small errors of the spectrogram larger. The waveforms are
    /// then only about 20 dB close on NEON, which says little about what is heard: the bands do.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn all_of_the_sound_part_sounds_like_pytorch() {
        let ((mut rt, vocoder), golden) = (load(MIXED), golden());
        let decoder = Decoder::new(&Weights::open(model(MIXED)).unwrap()).unwrap();
        let voice = Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("original").unwrap();
        for case in CASES {
            let (tokens, noise) = saved(&golden, case);
            let mel = decoder.run(&mut rt, &voice, None, &tokens, Method::Original, &noise);
            let sound = vocoder.sound(&mut rt, &mel, &floats(&golden, &format!("{case}.excitation")));
            let expected = floats(&golden, &format!("{case}.sound"));
            let (ours, theirs) = (bands(&sound), bands(&expected));
            let loudest = theirs.iter().flatten().copied().fold(f64::MIN, f64::max);
            let heard = ours.iter().flatten().zip(theirs.iter().flatten()).filter(|(_, x)| **x > loudest - 60.0);
            let mut apart: Vec<_> = heard.map(|(a, b)| (a - b).abs()).collect();
            apart.sort_by(f64::total_cmp);
            let (mean, most) = (apart.iter().sum::<f64>() / apart.len() as f64, apart[apart.len() * 99 / 100]);
            println!("{case}: {mean:.3} dB, 99% within {most:.2} dB; waveform {:.1} dB", closeness(&expected, &sound));
            assert!(mean < 0.1 && most < 1.0, "{case}: {mean:.3} dB, 99% within {most:.2} dB");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn one_frame_works() {
        let (mut rt, vocoder) = load(MIXED);
        for frames in [1, 2, 3] {
            let mel = Tensor::from_rows(&Scratch::new(), BANDS, frames, |_, row| row.fill(-5.0));
            let sound = vocoder.run(&mut rt, &mel, &mut Random::new(1, 0));
            assert_eq!(sound.len(), frames * FRAME);
            assert!(sound.iter().all(|x| x.is_finite() && x.abs() <= 0.99) && sound[..FRAME].iter().all(|x| *x == 0.0));
        }
    }

    #[test]
    #[ignore = "prints times"]
    fn speed_of_the_vocoder() {
        let golden = golden();
        let mel = tensor(&floats(&golden, "medium.mel.original"), BANDS);
        for file in [MIXED, FP32] {
            let (mut rt, vocoder) = load(file);
            rt.pool = crate::pool::ThreadPool::new(2).unwrap();
            let mut time = || {
                let start = std::time::Instant::now();
                vocoder.run(&mut rt, &mel, &mut Random::new(1, 0));
                start.elapsed().as_secs_f64() * 1e3
            };
            let first = time();
            let best = (0..5).map(|_| time()).fold(f64::MAX, f64::min);
            println!("{file}: first {first:.0} ms, then {best:.0} ms, {} MB", rt.scratch.peak_bytes() >> 20);
        }
    }
}
