//! `Generator`: an iSTFTNet vocoder. Two rounds of upsampling, each steered by the excitation signal's spectrum,
//! then an inverse Fourier transform for the last factor of five.
use super::decoder::{Decoder, DecoderInputs};
use super::layers::{AdaIn, ConvLayer, Loader};
use super::source::{Noise, Source};
use super::{Config, BINS, FFT, HOP};
use crate::accel::Offload;
use crate::error::Result;
use crate::kernels::{activate, activate_to_half, leaky_relu, Activation, Affine, Conv, Moments, Residual};
use crate::runtime::Runtime;
use crate::spectral::{polar, Fourier};
use crate::tensor::Tensor;
use crate::weights::View;

/// Upsampling factor and excitation block kernel of the two stages.
const STAGES: [(usize, usize); 2] = [(10, 7), (6, 11)];
/// Time steps of the last stage for every one of the decoder's input, which the decoder doubles first.
pub(crate) const STEPS_PER_FRAME: usize = 2 * STAGES[0].0 * STAGES[1].0;
const DILATIONS: [usize; 3] = [1, 3, 5];
/// Slopes of the leaky ReLUs before each upsampling and before the last convolution.
pub(crate) const UPSAMPLE_SLOPE: f32 = 0.1;
pub(crate) const OUTPUT_SLOPE: f32 = 0.01;

pub(super) struct Generator {
    source: Source,
    fourier: Fourier<FFT, HOP, BINS>,
    magnitude: Magnitude,
    pub core: VocoderCore,
}

/// How the network encodes magnitudes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Magnitude {
    /// `exp(x)`
    Exp,
    /// `ln(1 + exp(x))`, in mini.
    Softplus,
}

impl Magnitude {
    fn decode(self, x: f32) -> f32 {
        match self {
            Self::Exp => x.exp(),
            // Beyond this, PyTorch takes the function for the identity, before the exponential overflows.
            Self::Softplus if x > 20.0 => x,
            Self::Softplus => x.exp().ln_1p(),
        }
    }
}

/// The decoder, and the vocoder's convolutions between the two Fourier transforms: nearly all of the work, and the part
/// that an [accelerator](crate::accel) can take over.
pub(crate) struct VocoderCore {
    pub decoder: Decoder,
    pub stages: [Stage; 2],
    pub spectrum: ConvLayer,
}

/// What goes into a [`VocoderCore`] besides the style.
pub(crate) struct CoreInputs {
    pub decoder: DecoderInputs,
    /// The spectrum of the excitation signal.
    pub excitation: Tensor,
    /// The same as [`polyphase`] groups, at the rate of the first stage.
    pub coarse: Tensor,
}

/// An utterance on its way through the [`Generator`].
pub(crate) enum Rendering {
    /// An accelerator is at work on the core. The inputs are kept in case it fails.
    Started { inputs: CoreInputs, style: Vec<f32> },
    /// The core is done, and this is what it returned.
    Spectrum(Tensor),
}

pub(crate) struct Stage {
    /// Matches the excitation spectrum to this stage's width and, in the first stage, its lower rate.
    pub excitation: ConvLayer,
    pub excitation_block: SnakeBlock,
    pub upsample: Upsample,
    /// Work side by side on copies of the signal; the average goes on.
    pub blocks: Vec<SnakeBlock>,
    names: StageNames,
}

struct StageNames {
    excitation: &'static str,
    excitation_block: &'static str,
    upsample: &'static str,
    blocks: &'static str,
    output: &'static str,
}

const NAMES: [StageNames; 2] = [
    StageNames {
        excitation: "gen0_noise_conv",
        excitation_block: "gen0_noise_res",
        upsample: "gen0_ups",
        blocks: "gen0_resblocks",
        output: "gen_up0",
    },
    StageNames {
        excitation: "gen1_noise_conv",
        excitation_block: "gen1_noise_res",
        upsample: "gen1_ups",
        blocks: "gen1_resblocks",
        output: "gen_up1",
    },
];

impl Generator {
    /// `decoder` stands beside the generator in the file.
    pub fn load(loader: &Loader, decoder: Decoder, config: &Config) -> Result<Self> {
        let [first, second] = NAMES;
        Ok(Self {
            source: Source::load(&loader.scope("src"))?,
            fourier: Fourier::new(),
            magnitude: config.vocoder.magnitude,
            core: VocoderCore {
                decoder,
                stages: [Stage::load(loader, 0, first, config)?, Stage::load(loader, 1, second, config)?],
                spectrum: loader.conv("post", [2 * BINS, config.decoder_channels / 4, 7])?,
            },
        })
    }

    /// The part before the core, and the core itself unless an accelerator has taken it on.
    pub fn start(
        &self,
        rt: &mut Runtime,
        offload: &mut Offload,
        decoder: DecoderInputs,
        pitch: &[f32],
        style: &[f32],
        noise: Noise,
    ) -> Result<Rendering> {
        let signal = self.source.run(rt, pitch, noise)?;
        let excitation = self.fourier.analyze(rt, &signal, polar);
        let inputs = CoreInputs::new(rt, decoder, excitation);
        rt.stage_done("source_stft");
        rt.observe_slice("har_source", &signal, &[1, signal.len(), 1]);
        rt.observe("har", &inputs.excitation);

        if offload.start(rt, &self.core, &inputs, style)? {
            rt.stage_done("accelerator_start");
            return Ok(Rendering::Started { inputs, style: style.to_vec() });
        }
        Ok(Rendering::Spectrum(self.core.run(rt, inputs, style)))
    }

    /// The part after the core. `offload` is the one that [`Generator::start`] had.
    pub fn finish(&self, rt: &mut Runtime, offload: &mut Offload, rendering: Rendering) -> Result<Vec<f32>> {
        let spectrum = match rendering {
            Rendering::Spectrum(spectrum) => spectrum,
            Rendering::Started { inputs, style } => {
                let accelerated = offload.finish(rt)?;
                rt.stage_done("accelerator_wait");
                accelerated.unwrap_or_else(|| self.core.run(rt, inputs, &style))
            }
        };
        rt.observe("conv_post", &spectrum);
        let wav = self.fourier.synthesize(rt, &spectrum, |magnitude, phase| {
            // The network gives the phase as the argument of a further sine.
            let (magnitude, phase) = (self.magnitude.decode(magnitude), phase.sin());
            (magnitude * phase.cos(), magnitude * phase.sin())
        });
        rt.stage_done("istft");
        Ok(wav)
    }
}

impl CoreInputs {
    /// `excitation` has [`STEPS_PER_FRAME`] steps for every one of `decoder`, and one more.
    pub fn new(rt: &Runtime, decoder: DecoderInputs, excitation: Tensor) -> Self {
        // Half the time axis is all the first stage needs of it.
        let coarse = polyphase(rt, &excitation, STAGES[1].0);
        Self { decoder, excitation, coarse }
    }
}

impl VocoderCore {
    /// The encoded magnitudes and the phases of the waveform's spectrum.
    pub fn run(&self, rt: &mut Runtime, inputs: CoreInputs, style: &[f32]) -> Tensor {
        let CoreInputs { decoder, excitation, coarse } = inputs;
        let features = self.decoder.run(rt, decoder, style);
        rt.stage_done("decoder");
        rt.observe("dec_decode", &features);
        let x = self.stages[0].run(rt, features, coarse, style, false);
        let mut x = self.stages[1].run(rt, x, excitation, style, true);

        // Single precision in every mode: magnitudes can be logarithms, whose errors grow exponentially.
        leaky_relu(&mut rt.pool, &mut x, OUTPUT_SLOPE);
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, x.len());
        Conv::new(self.spectrum.singles()).pad(3).run(&mut rt.pool, &x, &mut spectrum);
        drop(x);
        rt.stage_done("conv_post");
        spectrum
    }
}

impl Stage {
    fn load(loader: &Loader, index: usize, names: StageNames, config: &Config) -> Result<Self> {
        let inputs = config.decoder_channels >> index;
        let outputs = inputs / 2;
        let (rate, kernel) = STAGES[index];
        let kernels = config.vocoder.residual_kernels;
        // The first stage's strided convolution became a plain one over all phases of the input.
        let excitation_shape = if index == 0 { [outputs, 2 * BINS * STAGES[1].0, 2] } else { [outputs, 2 * BINS, 1] };
        let block = |name: String, kernel| SnakeBlock::load(&loader.scope(&name), outputs, kernel, config.style);
        Ok(Self {
            excitation: loader.conv(&format!("nconv{index}"), excitation_shape)?,
            excitation_block: block(format!("nres{index}"), kernel)?,
            upsample: Upsample::load(&loader.scope(&format!("ups{index}")), [outputs, inputs], rate)?,
            blocks: kernels
                .iter()
                .enumerate()
                .map(|(i, &kernel)| block(format!("rb{}", kernels.len() * index + i), kernel))
                .collect::<Result<_>>()?,
            names,
        })
    }

    /// `mirror` repeats the second sample in front of the first, which gives the inverse transform its last frame.
    fn run(&self, rt: &mut Runtime, x: Tensor, excitation: Tensor, style: &[f32], mirror: bool) -> Tensor {
        let len = x.len() * self.upsample.phases.len() + usize::from(mirror);
        let weights = self.excitation.singles();
        let mut steering = Tensor::new(&rt.scratch, weights.out_channels, len);
        Conv::new(weights).run(&mut rt.pool, &excitation, &mut steering);
        drop(excitation);
        rt.stage_done(self.names.excitation);
        self.excitation_block.run(rt, &mut steering, style);
        rt.stage_done(self.names.excitation_block);

        let x = self.upsample.run(rt, x, &steering, mirror);
        drop(steering);
        // What was below in memory is free now, but may be just too small for the blocks' tensors to fill. They are the
        // largest of all, so make room by moving down.
        let mut x = x.moved_down();
        rt.stage_done(self.names.upsample);

        let mut sum: Option<Tensor> = None;
        // The last block can work on the signal itself.
        if let Some((last, others)) = self.blocks.split_last() {
            for block in others {
                let mut copy = Tensor::new(&rt.scratch, x.channels(), x.len());
                copy.copy_rows(0, &x);
                block.run(rt, &mut copy, style);
                match &mut sum {
                    None => sum = Some(copy),
                    Some(sum) => sum.rows_mut().zip(copy.rows()).for_each(|(sum, copy)| {
                        sum.iter_mut().zip(copy).for_each(|(sum, copy)| *sum += copy);
                    }),
                }
            }
            last.run(rt, &mut x, style);
        }
        if let Some(sum) = sum {
            let count = self.blocks.len() as f32;
            for (x, sum) in x.rows_mut().zip(sum.rows()) {
                x.iter_mut().zip(sum).for_each(|(x, sum)| *x = (sum + *x) / count);
            }
        }
        rt.stage_done(self.names.blocks);
        rt.observe(self.names.output, &x);
        x
    }
}

/// Cuts time into groups of `stride` steps and turns each channel into `stride` channels, so that a convolution
/// with that stride, twice as wide, becomes one with two taps and no stride.
fn polyphase(rt: &Runtime, x: &Tensor, stride: usize) -> Tensor {
    let pad = stride.div_ceil(2);
    // The convolution reads one group past its last output.
    let groups = x.len() / stride + 1;
    Tensor::from_rows(&rt.scratch, x.channels() * stride, groups, |c, out| {
        let (row, phase) = (x.row(c / stride), c % stride);
        for (group, out) in out.iter_mut().enumerate() {
            let position = (group * stride + phase).checked_sub(pad);
            *out = position.and_then(|t| row.get(t)).copied().unwrap_or(0.0);
        }
    })
}

/// A transposed convolution with stride `phases.len()` and twice that kernel, computed as one two-tap convolution
/// for every phase of the output.
pub(crate) struct Upsample {
    pub phases: Vec<ConvLayer>,
    pub bias: View<f32>,
}

impl Upsample {
    fn load(loader: &Loader, [outputs, inputs]: [usize; 2], rate: usize) -> Result<Self> {
        Ok(Self {
            phases: (0..rate)
                .map(|r| loader.conv_without_bias(&format!("ph{r}"), [outputs, inputs, 2]))
                .collect::<Result<_>>()?,
            bias: loader.values("b", outputs)?,
        })
    }

    /// `upsample(leaky_relu(x)) + steering`
    fn run(&self, rt: &mut Runtime, mut x: Tensor, steering: &Tensor, mirror: bool) -> Tensor {
        let (rate, len) = (self.phases.len(), x.len());
        let pad = rate / 2;
        let halves = rt.half_vocoder.then(|| {
            let mut halves = Tensor::new(&rt.scratch, x.channels(), len);
            let identity = Affine::identity(x.channels());
            activate_to_half(&mut rt.pool, &x, &identity, Activation::LeakyRelu(UPSAMPLE_SLOPE), &mut halves);
            halves
        });
        if halves.is_none() {
            leaky_relu(&mut rt.pool, &mut x, UPSAMPLE_SLOPE);
        }
        let shift = usize::from(mirror);
        let mut out = Tensor::new(&rt.scratch, steering.channels(), steering.len());
        let mut part = Tensor::new(&rt.scratch, steering.channels(), len + 1);
        for (r, phase) in self.phases.iter().enumerate() {
            match &halves {
                Some(halves) => Conv::new(phase.halves()).pad(1).run(&mut rt.pool, halves, &mut part),
                None => Conv::new(phase.singles()).pad(1).run(&mut rt.pool, &x, &mut part),
            }
            // Element q of this part is output q * rate + r - pad; the padding cuts off what falls outside.
            let skip = usize::from(r < pad);
            let first = skip * rate + r - pad;
            for (c, out) in out.rows_mut().enumerate() {
                let bias = self.bias[c];
                let targets = out[shift..].iter_mut().zip(&steering.row(c)[shift..]);
                for ((out, steering), x) in targets.skip(first).step_by(rate).zip(&part.row(c)[skip..]) {
                    *out = (x + bias) + steering;
                }
                if mirror && r == pad + 1 {
                    out[0] = (part.row(c)[0] + bias) + steering.row(c)[0];
                }
            }
        }
        out
    }
}

/// `AdaINResBlock1`: three rounds of two normalised, Snake-activated convolutions around a residual.
pub(crate) struct SnakeBlock {
    pub rounds: Vec<Round>,
    pub kernel: usize,
}

pub(crate) struct Round {
    pub dilated: SnakeConv,
    pub plain: SnakeConv,
    pub dilation: usize,
}

pub(crate) struct SnakeConv {
    pub norm: AdaIn,
    pub alpha: View<f32>,
    pub conv: ConvLayer,
}

impl SnakeBlock {
    fn load(loader: &Loader, channels: usize, kernel: usize, style: usize) -> Result<Self> {
        let conv = |half: usize, round: usize| -> Result<SnakeConv> {
            Ok(SnakeConv {
                norm: AdaIn::load(&loader.scope(&format!("adain{half}.{round}")), channels, style)?,
                alpha: loader.values(&format!("alpha{half}.{round}"), channels)?,
                conv: loader.conv(&format!("convs{half}.{round}"), [channels, channels, kernel])?,
            })
        };
        let round = |(i, dilation)| Ok(Round { dilated: conv(1, i)?, plain: conv(2, i)?, dilation });
        Ok(Self { rounds: DILATIONS.into_iter().enumerate().map(round).collect::<Result<_>>()?, kernel })
    }

    fn run(&self, rt: &mut Runtime, x: &mut Tensor, style: &[f32]) {
        let (channels, len) = (x.channels(), x.len());
        let mut activated = if rt.half_vocoder {
            Activated::Halves(Tensor::new(&rt.scratch, channels, len))
        } else {
            Activated::Singles(Tensor::new(&rt.scratch, channels, len))
        };
        let mut middle = Tensor::new(&rt.scratch, channels, len);
        let mut moments = Moments::of(&mut rt.pool, x);
        for round in &self.rounds {
            let pad = |dilation| (self.kernel - 1) * dilation / 2;
            activated.fill(rt, x, &round.dilated, &moments, style);
            let d = round.dilation;
            moments = activated.convolve(rt, &round.dilated.conv, d, pad(d), Residual::None, &mut middle);
            activated.fill(rt, &middle, &round.plain, &moments, style);
            moments = activated.convolve(rt, &round.plain.conv, 1, pad(1), Residual::InPlace, x);
        }
    }
}

/// The input of a block's convolutions, in the precision they run in. Everything between them, the residual
/// included, stays in single precision.
enum Activated {
    Singles(Tensor),
    Halves(Tensor<u16>),
}

impl Activated {
    /// Normalises and activates `x`, whose moments are known.
    fn fill(&mut self, rt: &mut Runtime, x: &Tensor, layer: &SnakeConv, moments: &Moments, style: &[f32]) {
        let affine = layer.norm.fold(moments, style);
        let snake = Activation::Snake(&layer.alpha);
        match self {
            Self::Singles(out) => activate(&mut rt.pool, x, &affine, snake, out),
            Self::Halves(out) => activate_to_half(&mut rt.pool, x, &affine, snake, out),
        }
    }

    fn convolve(
        &self,
        rt: &mut Runtime,
        layer: &ConvLayer,
        dilation: usize,
        pad: usize,
        residual: Residual,
        y: &mut Tensor,
    ) -> Moments {
        match self {
            Self::Singles(x) => Conv::new(layer.singles())
                .dilation(dilation)
                .pad(pad)
                .residual(residual)
                .run_with_moments(&mut rt.pool, x, y),
            Self::Halves(x) => Conv::new(layer.halves())
                .dilation(dilation)
                .pad(pad)
                .residual(residual)
                .run_with_moments(&mut rt.pool, x, y),
        }
    }
}

const _: () = assert!(STEPS_PER_FRAME * HOP == super::SAMPLES_PER_FRAME);
