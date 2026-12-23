//! Layers that several modules share, and how they load.
use super::Runtime;
use crate::check;
use crate::error::Result;
use crate::kernels::{
    self, half, Activation, Affine, BiLstm, Conv, ConvWeights, HalfWeights, Int8Linear, Int8Weights, Moments, Residual,
    Scale,
};
use crate::tensor::Tensor;
use crate::weights::{View, Weights};
use std::sync::OnceLock;

/// The epsilon of PyTorch's instance norm, which rounds it to single precision before use.
const NORM_EPS: f32 = 1e-5;

/// Finds weights by dotted name below a prefix.
pub(super) struct Loader<'a> {
    weights: &'a Weights,
    prefix: String,
}

impl<'a> Loader<'a> {
    pub fn new(weights: &'a Weights) -> Self {
        Self { weights, prefix: String::new() }
    }

    /// A loader for the names below `name`.
    pub fn scope(&self, name: &str) -> Self {
        Self { weights: self.weights, prefix: self.path(name) + "." }
    }

    fn path(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    pub fn has(&self, name: &str) -> bool {
        self.weights.has(&self.path(name))
    }

    pub fn values(&self, name: &str, count: usize) -> Result<View<f32>> {
        self.weights.f32(&self.path(name), count)
    }

    /// The learned `(gain, bias)` of a normalisation, stored under two names.
    pub fn pair(&self, gain: &str, bias: &str, channels: usize) -> Result<(View<f32>, View<f32>)> {
        Ok((self.values(gain, channels)?, self.values(bias, channels)?))
    }

    /// A convolution of shape `[out, in, taps]` with a bias.
    pub fn conv(&self, name: &str, shape: [usize; 3]) -> Result<ConvLayer> {
        let bias = self.values(&format!("{name}.b"), shape[0])?;
        Ok(ConvLayer { bias: Some(bias), ..self.conv_without_bias(name, shape)? })
    }

    /// A convolution of shape `[out, in, taps]`.
    pub fn conv_without_bias(&self, name: &str, shape: [usize; 3]) -> Result<ConvLayer> {
        let path = self.path(name);
        let (packed, stored) = self.weights.packed(&format!("{path}.w"))?;
        check!(stored == shape, "{path} has shape {stored:?}, not {shape:?}");
        Ok(ConvLayer {
            packed,
            bias: None,
            shape,
            row_major: OnceLock::new(),
            halves: OnceLock::new(),
            int8: OnceLock::new(),
        })
    }

    pub fn lstm(&self, name: &str, inputs: usize, outputs: usize) -> Result<LstmLayer> {
        let scope = self.scope(name);
        Ok(LstmLayer {
            input: scope.conv("ih", [4 * outputs, inputs, 1])?,
            recurrent: scope.values("hhT", 2 * outputs * outputs)?,
            hidden: outputs / 2,
        })
    }
}

/// A convolution's weights, with copies in other formats made when first needed.
pub(crate) struct ConvLayer {
    packed: View<f32>,
    bias: Option<View<f32>>,
    /// `[out, in, taps]`
    shape: [usize; 3],
    row_major: OnceLock<Vec<f32>>,
    halves: OnceLock<Vec<u16>>,
    int8: OnceLock<Int8Weights>,
}

impl ConvLayer {
    pub fn singles(&self) -> ConvWeights<'_> {
        let [out_channels, in_channels, taps] = self.shape;
        let weights = ConvWeights {
            packed: &self.packed,
            bias: self.bias.as_deref(),
            out_channels,
            in_channels,
            taps,
            row_major: None,
        };
        let row_major = kernels::uses_accelerate().then(|| &**self.row_major.get_or_init(|| weights.to_row_major()));
        ConvWeights { row_major, ..weights }
    }

    pub fn halves(&self) -> HalfWeights<'_> {
        let [out_channels, in_channels, taps] = self.shape;
        let packed = self.halves.get_or_init(|| self.packed.iter().map(|&w| half::from_f32(w)).collect());
        HalfWeights { packed, bias: self.bias.as_deref(), out_channels, in_channels, taps }
    }

    pub fn int8(&self) -> Int8Linear<'_> {
        let weights = self.int8.get_or_init(|| Int8Weights::new(&self.singles()));
        Int8Linear { weights, bias: self.bias.as_deref() }
    }
}

/// A bidirectional LSTM.
pub(super) struct LstmLayer {
    input: ConvLayer,
    recurrent: View<f32>,
    /// Units per direction.
    hidden: usize,
}

impl LstmLayer {
    pub fn run(&self, rt: &mut Runtime, x: &Tensor) -> Tensor {
        let lstm = BiLstm { input: self.input.singles(), recurrent: &self.recurrent, hidden: self.hidden };
        lstm.run(&mut rt.pool, &rt.scratch, x)
    }
}

/// Two values per channel computed from the style vector: how a voice steers a normalisation.
pub(super) struct StyleProjection {
    matrix: View<f32>,
    bias: View<f32>,
}

impl StyleProjection {
    pub fn load(loader: &Loader, channels: usize, style: usize) -> Result<Self> {
        Ok(Self { matrix: loader.values("fc.w", 2 * channels * style)?, bias: loader.values("fc.b", 2 * channels)? })
    }

    /// `(1 + gamma, beta)` for every channel.
    pub fn gain_and_offset(&self, style: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut gain = kernels::matvec(&self.matrix, &self.bias, style);
        let offset = gain.split_off(gain.len() / 2);
        gain.iter_mut().for_each(|gamma| *gamma += 1.0);
        (gain, offset)
    }
}

/// Adaptive instance normalisation: `(1 + gamma) * normalize(x) + beta`, with gamma and beta from the style.
///
/// It is never run as such. [`AdaIn::fold`] turns it into one gain and offset per channel, which the following
/// activation applies.
pub(crate) struct AdaIn {
    style: StyleProjection,
    /// Gain and bias that the normalisation itself has learned, in some modules.
    learned: Option<(View<f32>, View<f32>)>,
}

impl AdaIn {
    pub(super) fn load(loader: &Loader, channels: usize, style: usize) -> Result<Self> {
        let learned = if loader.has("nw") { Some(loader.pair("nw", "nb", channels)?) } else { None };
        Ok(Self { style: StyleProjection::load(loader, channels, style)?, learned })
    }

    pub fn fold(&self, moments: &Moments, style: &[f32]) -> Affine {
        let (style_gain, style_offset) = self.style.gain_and_offset(style);
        let mut affine = Affine::default();
        for (c, (mean, inverse_std)) in moments.normalizers(NORM_EPS).enumerate() {
            // Grouped like PyTorch's batch norm, which first folds its own affine part.
            let (gain, bias) = match &self.learned {
                Some((gain, bias)) => (inverse_std * gain[c], bias[c]),
                None => (inverse_std, 0.0),
            };
            let offset = bias - mean * gain;
            affine.gain.push(style_gain[c] * gain);
            affine.offset.push(style_gain[c] * offset + style_offset[c]);
        }
        affine
    }

    /// The gain and offset to apply to an input that is normalised already.
    #[cfg_attr(
        not(any(feature = "vulkan", all(feature = "metal", target_os = "macos"))),
        expect(dead_code, reason = "only accelerators normalise separately")
    )]
    pub fn after_normalizing(&self, style: &[f32]) -> Affine {
        let (mut gain, mut offset) = self.style.gain_and_offset(style);
        if let Some((learned_gain, learned_bias)) = &self.learned {
            for (c, (gain, offset)) in gain.iter_mut().zip(&mut offset).enumerate() {
                *offset += *gain * learned_bias[c];
                *gain *= learned_gain[c];
            }
        }
        Affine { gain, offset }
    }
}

/// Which of the original's two spellings of "divide by the square root of two" a block uses.
#[derive(Debug, Clone, Copy)]
pub(crate) enum HalfPower {
    /// `x / math.sqrt(2)`, in the prosody predictor and the decoder of mini.
    Divide,
    /// `x * torch.rsqrt(torch.tensor(2))`, in the other decoders.
    Multiply,
}

/// `AdainResBlk1d`: two normalised, activated convolutions plus a shortcut, optionally doubling the time axis.
pub(crate) struct ResidualBlock {
    pub norm1: AdaIn,
    /// A depthwise transposed convolution with stride 2, as `[channel][3]` weights and biases.
    pub upsample: Option<(View<f32>, View<f32>)>,
    pub conv1: ConvLayer,
    pub norm2: AdaIn,
    pub conv2: ConvLayer,
    pub shortcut: Option<ConvLayer>,
    half_power: HalfPower,
}

impl ResidualBlock {
    pub const SLOPE: f32 = 0.2;

    pub(super) fn load(
        loader: &Loader,
        [inputs, outputs]: [usize; 2],
        upsample: bool,
        style: usize,
        half_power: HalfPower,
    ) -> Result<Self> {
        let shortcut = loader.has("sc.w").then(|| loader.conv_without_bias("sc", [outputs, inputs, 1])).transpose()?;
        check!(shortcut.is_some() || inputs == outputs, "residual block without a shortcut must keep its width");
        let upsample = if upsample {
            Some((loader.values("pool.w", 3 * inputs)?, loader.values("pool.b", inputs)?))
        } else {
            None
        };
        Ok(Self {
            norm1: AdaIn::load(&loader.scope("norm1"), inputs, style)?,
            upsample,
            conv1: loader.conv("conv1", [outputs, inputs, 3])?,
            norm2: AdaIn::load(&loader.scope("norm2"), outputs, style)?,
            conv2: loader.conv("conv2", [outputs, outputs, 3])?,
            shortcut,
            half_power,
        })
    }

    pub fn run(&self, rt: &mut Runtime, x: Tensor, style: &[f32]) -> Tensor {
        let activation = Activation::LeakyRelu(Self::SLOPE);
        let outputs = self.conv2.shape[0];
        let affine = self.norm1.fold(&Moments::of(&mut rt.pool, &x), style);
        let mut activated = Tensor::new(&rt.scratch, x.channels(), x.len());
        kernels::activate(&mut rt.pool, &x, &affine, activation, &mut activated);

        let mut shortcut = x;
        if let Some((weights, bias)) = &self.upsample {
            activated = upsample_smooth(rt, &activated, weights, bias);
            shortcut = upsample_nearest(rt, &shortcut);
        }
        let len = activated.len();

        let mut middle = Tensor::new(&rt.scratch, outputs, len);
        let moments = Conv::new(self.conv1.singles()).pad(1).run_with_moments(&mut rt.pool, &activated, &mut middle);
        drop(activated);
        let affine = self.norm2.fold(&moments, style);
        let mut activated = Tensor::new(&rt.scratch, outputs, len);
        kernels::activate(&mut rt.pool, &middle, &affine, activation, &mut activated);
        drop(middle);

        if let Some(projection) = &self.shortcut {
            let mut projected = Tensor::new(&rt.scratch, outputs, len);
            Conv::new(projection.singles()).run(&mut rt.pool, &shortcut, &mut projected);
            shortcut = projected;
        }
        let scale = match self.half_power {
            HalfPower::Divide => Scale::Over(std::f32::consts::SQRT_2),
            HalfPower::Multiply => Scale::Times(std::f32::consts::FRAC_1_SQRT_2),
        };
        let mut out = Tensor::new(&rt.scratch, outputs, len);
        Conv::new(self.conv2.singles()).pad(1).residual(Residual::Add(&shortcut)).scale(scale).run(
            &mut rt.pool,
            &activated,
            &mut out,
        );
        out
    }
}

/// `ConvTranspose1d(kernel 3, stride 2, padding 1, output_padding 1)` on every channel by itself.
fn upsample_smooth(rt: &Runtime, x: &Tensor, weights: &[f32], bias: &[f32]) -> Tensor {
    Tensor::from_rows(&rt.scratch, x.channels(), 2 * x.len(), |c, out| {
        let [w0, w1, w2] = [0, 1, 2].map(|k| weights[3 * c + k]);
        // One step longer than the row: the last output looks at the zero after it.
        let input = &x.padded_row(c)[crate::tensor::PAD..][..x.len() + 1];
        for (out, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(input.windows(2)) {
            *out = [w1 * x[0] + bias[c], (w0 * x[1] + w2 * x[0]) + bias[c]];
        }
    })
}

/// Repeats every time step.
fn upsample_nearest(rt: &Runtime, x: &Tensor) -> Tensor {
    Tensor::from_rows(&rt.scratch, x.channels(), 2 * x.len(), |c, out| {
        out.as_chunks_mut::<2>().0.iter_mut().zip(x.row(c)).for_each(|(out, &x)| *out = [x; 2]);
    })
}
