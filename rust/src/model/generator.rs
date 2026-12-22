//! `Generator`: an iSTFTNet vocoder. Two rounds of upsampling, each steered by the excitation signal's spectrum,
//! then an inverse Fourier transform for the last factor of five.
use super::layers::{AdaIn, ConvLayer, Loader};
use super::source::{Noise, Source};
use super::spectral::{Fourier, BINS, HOP};
use super::{Config, Runtime};
use crate::error::Result;
use crate::kernels::{activate, activate_to_half, leaky_relu, Activation, Affine, Conv, Moments, Residual};
use crate::tensor::Tensor;
use crate::weights::View;

/// Upsampling factor and excitation block kernel of the two stages.
const STAGES: [(usize, usize); 2] = [(10, 7), (6, 11)];
const RESIDUAL_KERNEL: usize = 3;
const DILATIONS: [usize; 3] = [1, 3, 5];

pub(super) struct Generator {
    source: Source,
    fourier: Fourier,
    stages: [Stage; 2],
    spectrum: ConvLayer,
}

struct Stage {
    /// Matches the excitation spectrum to this stage's width and, in the first stage, its lower rate.
    excitation: ConvLayer,
    excitation_block: SnakeBlock,
    upsample: Upsample,
    blocks: [SnakeBlock; 2],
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
    pub fn load(loader: &Loader, config: &Config) -> Result<Self> {
        let [first, second] = NAMES;
        Ok(Self {
            source: Source::load(&loader.scope("src"))?,
            fourier: Fourier::new(),
            stages: [Stage::load(loader, 0, first, config)?, Stage::load(loader, 1, second, config)?],
            spectrum: loader.conv("post", [2 * BINS, config.decoder_channels / 4, 7])?,
        })
    }

    pub fn run(&self, rt: &mut Runtime, mut x: Tensor, pitch: &[f32], style: &[f32], noise: Noise) -> Result<Vec<f32>> {
        let signal = self.source.run(rt, pitch, noise)?;
        let excitation = self.fourier.analyze(rt, &signal);
        rt.stage_done("source_stft");
        rt.observe_slice("har_source", &signal, &[1, signal.len(), 1]);
        rt.observe("har", &excitation);
        // Half the time axis is all the first stage needs of it.
        let coarse = polyphase(rt, &excitation, STAGES[1].0);
        x = self.stages[0].run(rt, x, coarse, style, false);
        x = self.stages[1].run(rt, x, excitation, style, true);

        // Single precision in every mode: these are logarithms, and errors here grow exponentially.
        leaky_relu(&mut rt.pool, &mut x, 0.01);
        let mut spectrum = Tensor::new(&rt.scratch, 2 * BINS, x.len());
        Conv::new(self.spectrum.singles()).pad(3).run(&mut rt.pool, &x, &mut spectrum);
        drop(x);
        rt.stage_done("conv_post");
        rt.observe("conv_post", &spectrum);
        let wav = self.fourier.synthesize(rt, &spectrum);
        rt.stage_done("istft");
        Ok(wav)
    }
}

impl Stage {
    fn load(loader: &Loader, index: usize, names: StageNames, config: &Config) -> Result<Self> {
        let inputs = config.decoder_channels >> index;
        let outputs = inputs / 2;
        let (rate, kernel) = STAGES[index];
        // The first stage's strided convolution became a plain one over all phases of the input.
        let excitation_shape = if index == 0 { [outputs, 2 * BINS * STAGES[1].0, 2] } else { [outputs, 2 * BINS, 1] };
        let block = |name: String, kernel| SnakeBlock::load(&loader.scope(&name), outputs, kernel, config.style);
        Ok(Self {
            excitation: loader.conv(&format!("nconv{index}"), excitation_shape)?,
            excitation_block: block(format!("nres{index}"), kernel)?,
            upsample: Upsample::load(&loader.scope(&format!("ups{index}")), [outputs, inputs], rate)?,
            blocks: [
                block(format!("rb{}", 2 * index), RESIDUAL_KERNEL)?,
                block(format!("rb{}", 2 * index + 1), RESIDUAL_KERNEL)?,
            ],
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

        let mut x = self.upsample.run(rt, x, &steering, mirror);
        drop(steering);
        rt.stage_done(self.names.upsample);

        let mut other = Tensor::new(&rt.scratch, x.channels(), x.len());
        other.copy_rows(0, &x);
        self.blocks[0].run(rt, &mut other, style);
        self.blocks[1].run(rt, &mut x, style);
        for (x, other) in x.rows_mut().zip(other.rows()) {
            x.iter_mut().zip(other).for_each(|(x, other)| *x = (other + *x) / 2.0);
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
struct Upsample {
    phases: Vec<ConvLayer>,
    bias: View<f32>,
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
        const SLOPE: f32 = 0.1;
        let (rate, len) = (self.phases.len(), x.len());
        let pad = rate / 2;
        let halves = rt.half_vocoder.then(|| {
            let mut halves = Tensor::new(&rt.scratch, x.channels(), len);
            let identity = Affine::identity(x.channels());
            activate_to_half(&mut rt.pool, &x, &identity, Activation::LeakyRelu(SLOPE), &mut halves);
            halves
        });
        if halves.is_none() {
            leaky_relu(&mut rt.pool, &mut x, SLOPE);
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
struct SnakeBlock {
    rounds: Vec<Round>,
    kernel: usize,
}

struct Round {
    dilated: SnakeConv,
    plain: SnakeConv,
    dilation: usize,
}

struct SnakeConv {
    norm: AdaIn,
    alpha: View<f32>,
    conv: ConvLayer,
}

impl SnakeBlock {
    fn load(loader: &Loader, channels: usize, kernel: usize, style: usize) -> Result<Self> {
        let conv = |half: usize, round: usize| {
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

const _: () = assert!(STAGES[0].0 * STAGES[1].0 * HOP * 2 == super::SAMPLES_PER_FRAME);
