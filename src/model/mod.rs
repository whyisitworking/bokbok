//! The KittenTTS 2 network, as used by nano, pico and mini: phoneme tokens in, waveform out.
//!
//! ```text
//! tokens ─┬─ TextEncoder ────────────────────────────┐
//!         └─ Bert ── ProsodyPredictor ─ durations ───┤ (repeat each token's features for its duration)
//!                          └─ pitch, energy ─────────┴─ Decoder ── Generator ── waveform
//! ```
//!
//! Each module is a type that loads its weights, checking their shapes, and runs on a [`Runtime`]. Comments on
//! rounding refer to the PyTorch original (`kittentts2_tiny` in the KittenTTS repository): the order of
//! operations follows it wherever that decides the result.
mod bert;
mod decoder;
mod generator;
mod layers;
mod prosody;
mod runtime;
mod source;
mod spectral;
mod text_encoder;

pub(crate) use bert::Bert;
#[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos"), test))]
pub(crate) use decoder::DecoderInputs;
pub(crate) use generator::{CoreInputs, Rendering, VocoderCore};
#[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos")))]
pub(crate) use generator::{SnakeBlock, SnakeConv, Stage, OUTPUT_SLOPE, UPSAMPLE_SLOPE};
#[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos")))]
pub(crate) use layers::{AdaIn, ConvLayer, ResidualBlock};
pub(crate) use runtime::{Observer, Runtime};
pub(crate) use source::Noise;
#[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos"), test))]
pub(crate) use spectral::BINS;

use crate::accel::Backend;
use crate::check;
use crate::error::{Error, Result};
use crate::kernels::Conv;
use crate::tensor::Tensor;
use crate::weights::Weights;
use decoder::Decoder;
use generator::Generator;
#[cfg(not(any(feature = "vulkan", all(feature = "metal", target_os = "macos"))))]
use layers::ConvLayer;
use layers::{HalfPower, Loader};
use prosody::ProsodyPredictor;
use spectral::Magnitude;
use std::path::Path;
use text_encoder::TextEncoder;

/// Length of a voice's style vector for one text length.
pub const STYLE_LEN: usize = 256;

/// Waveform samples per duration frame.
pub const SAMPLES_PER_FRAME: usize = 600;

/// Longest utterance in duration frames, 40 to the second: 75 s. The generator keeps whole-utterance tensors
/// (about 100 KB per frame for nano, 300 KB for mini and Kokoro), so this bounds one call to roughly 300 or 900 MB.
pub const MAX_FRAMES: usize = 3000;

/// Layer sizes, from the weight file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Config {
    pub hidden: usize,
    pub style: usize,
    pub vocabulary: usize,
    pub duration_bins: usize,
    pub layers: usize,
    pub text_kernel: usize,
    pub decoder_channels: usize,
    pub bert_embedding: usize,
    pub bert_hidden: usize,
    pub bert_layers: usize,
    pub bert_heads: usize,
    pub bert_ffn: usize,
    pub max_tokens: usize,
    pub vocoder: VocoderConfig,
}

/// What tells the decoder and generator of the big models from those of the small ones.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VocoderConfig {
    /// Channels within the decoder. What it hands to the generator has [`Config::decoder_channels`].
    pub front_channels: usize,
    pub magnitude: Magnitude,
    pub half_power: HalfPower,
    /// Kernels of the residual blocks that work side by side in each stage of the generator.
    pub residual_kernels: &'static [usize],
}

/// Whose Python code decides how English is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reading {
    KittenTts,
    Kokoro,
}

/// What goes around the phonemes of a chunk, and what to make of the sound of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Framing {
    pub reading: Reading,
    /// Tokens after the last phoneme.
    pub end_tokens: &'static [i32],
    /// Whether the silence that the start and end tokens make is cut off and replaced by a fixed pause. Kokoro begins
    /// to speak up to 0.15 s before its durations say, so its own package leaves the silence in.
    pub is_trimmed: bool,
}

impl Framing {
    pub const KITTEN: Self = Self { reading: Reading::KittenTts, end_tokens: &[10, 0], is_trimmed: true };
    pub const KOKORO: Self = Self { reading: Reading::Kokoro, end_tokens: &[0], is_trimmed: false };

    /// Files without a record are KittenTTS'.
    fn load(weights: &Weights) -> Result<Self> {
        if !weights.has("end_tokens") {
            return Ok(Self::KITTEN);
        }
        let end_tokens = weights.i32("end_tokens")?;
        let known = [Self::KITTEN, Self::KOKORO].into_iter().find(|known| *known.end_tokens == end_tokens[..]);
        known.ok_or_else(|| Error::new("unsupported end tokens"))
    }
}

impl VocoderConfig {
    /// Files without a record are from when nano and pico were the only models.
    fn load(weights: &Weights, decoder_channels: usize) -> Result<Self> {
        if !weights.has("vocoder") {
            return Ok(Self {
                front_channels: decoder_channels,
                magnitude: Magnitude::Exp,
                half_power: HalfPower::Multiply,
                residual_kernels: &[3, 3],
            });
        }
        let record = weights.i32("vocoder")?;
        let &[front, magnitude, division, 3, 7, 11] = &record[..] else {
            return Err(Error::new("unsupported vocoder"));
        };
        let front_channels = usize::try_from(front).ok().filter(|&channels| channels > 0 && channels % 4 == 0);
        Ok(Self {
            front_channels: front_channels.ok_or_else(|| Error::new("unsupported vocoder"))?,
            magnitude: match magnitude {
                0 => Magnitude::Exp,
                1 => Magnitude::Softplus,
                _ => return Err(Error::new("unsupported vocoder")),
            },
            half_power: match division {
                0 => HalfPower::Multiply,
                1 => HalfPower::Divide,
                _ => return Err(Error::new("unsupported vocoder")),
            },
            residual_kernels: &[3, 7, 11],
        })
    }
}

impl Config {
    fn load(weights: &Weights) -> Result<Self> {
        let record = weights.i32("config")?;
        let sizes: Vec<usize> = record.iter().filter_map(|&n| usize::try_from(n).ok()).collect();
        let &[hidden, style, vocabulary, duration_bins, layers, text_kernel, decoder_channels, bert_embedding, bert_hidden, bert_layers, bert_heads, bert_ffn, max_tokens, fft, hop] =
            sizes.as_slice()
        else {
            return Err(Error::new("bad config record"));
        };
        check!(style == STYLE_LEN / 2 && fft == spectral::FFT && hop == spectral::HOP, "unsupported model geometry");
        check!(
            sizes.iter().all(|&size| size > 0)
                && bert_hidden % bert_heads == 0
                && bert_hidden % 64 == 0
                && bert_ffn % 64 == 0
                && bert_embedding % 64 == 0
                && hidden % 2 == 0
                && decoder_channels % 4 == 0
                && layers <= 8
                && bert_layers <= 48
                && text_kernel % 2 == 1
                && text_kernel < 32,
            "unsupported model geometry"
        );
        Ok(Self {
            hidden,
            style,
            vocabulary,
            duration_bins,
            layers,
            text_kernel,
            decoder_channels,
            bert_embedding,
            bert_hidden,
            bert_layers,
            bert_heads,
            bert_ffn,
            max_tokens,
            vocoder: VocoderConfig::load(weights, decoder_channels)?,
        })
    }
}

/// A loaded voice model. Cheap to share between threads behind an `Arc`; the weights stay on disk until used.
pub struct Model {
    config: Config,
    framing: Framing,
    text_encoder: TextEncoder,
    bert: Bert,
    bert_projection: ConvLayer,
    prosody: ProsodyPredictor,
    generator: Generator,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model").field("config", &self.config).finish_non_exhaustive()
    }
}

/// What the first half of the network hands to the second. Owned, so that the halves can run on different
/// threads.
pub(crate) struct Prosody {
    /// Frames per token.
    pub durations: Vec<i32>,
    pub frames: usize,
    /// Text features repeated to frames, one row after another.
    pub text: Vec<f32>,
    /// Two values per frame.
    pub pitch: Vec<f32>,
    /// Two values per frame.
    pub energy: Vec<f32>,
}

impl Model {
    /// Opens a `.ktw` file written by `engine/tools/convert_weights.py`.
    ///
    /// The file is mapped, not read, so it must not change while the model exists; see [`crate::weights`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::from_weights(&Weights::open(path)?).map_err(|e| e.in_file(path))
    }

    fn from_weights(weights: &Weights) -> Result<Self> {
        let config = Config::load(weights)?;
        let loader = Loader::new(weights);
        Ok(Self {
            config,
            framing: Framing::load(weights)?,
            text_encoder: TextEncoder::load(&loader.scope("te"), &config)?,
            bert: Bert::load(&loader.scope("bert"), &config)?,
            bert_projection: loader.conv("bert_enc", [config.hidden, config.bert_hidden, 1])?,
            prosody: ProsodyPredictor::load(&loader, &config)?,
            generator: Generator::load(&loader.scope("gen"), Decoder::load(&loader.scope("dec"), &config)?, &config)?,
        })
    }

    /// Has the `backend` begin with the text model, if it is to run there for these tokens, and returns whether it
    /// did. The result is for the next [`Model::predict`]. Bad tokens are left for that to complain about.
    pub(crate) fn start_text(&self, rt: &mut Runtime, backend: &mut Option<Box<dyn Backend>>, tokens: &[i32]) -> bool {
        let Some(accelerator) = backend.as_mut().filter(|backend| backend.takes_text(tokens.len())) else {
            return false;
        };
        let Ok(tokens) = self.checked_tokens(tokens) else { return false };
        rt.continue_profile();
        let x = self.bert.embed(rt, &tokens);
        let started = accelerator.start_text(rt, &self.bert, &x).is_ok();
        rt.stage_done("albert_start");
        if !started {
            *backend = None;
        }
        started
    }

    fn checked_tokens(&self, tokens: &[i32]) -> Result<Vec<usize>> {
        let config = &self.config;
        check!((2..=config.max_tokens).contains(&tokens.len()), "token count out of range");
        let known = |&token: &i32| usize::try_from(token).ok().filter(|&token| token < config.vocabulary);
        tokens.iter().map(known).collect::<Option<_>>().ok_or_else(|| Error::new("token id out of range"))
    }

    /// The first half: how long to hold each token, and at what pitch and energy. `started` is what
    /// [`Model::start_text`] returned for the same tokens, if it has been called. A `backend` that fails is dropped,
    /// and the CPU takes over.
    pub(crate) fn predict(
        &self,
        rt: &mut Runtime,
        backend: &mut Option<Box<dyn Backend>>,
        ids: &[i32],
        started: bool,
        style: &[f32; STYLE_LEN],
        speed: f32,
    ) -> Result<Prosody> {
        let tokens = self.checked_tokens(ids)?;
        if !(0.1..=10.0).contains(&speed) {
            return Err(Error::InvalidSpeed(speed));
        }
        // The voice vector is two: timbre for the decoder, speaking style for the predictor.
        let speaking_style = &style[self.config.style..];

        rt.start_profile();
        // First, so that an accelerator is busy while the CPU does the rest.
        let started = started || self.start_text(rt, backend, ids);
        let text = self.text_encoder.run(rt, &tokens);
        rt.stage_done("text_encoder");
        rt.observe("t_en", &text);
        let accelerated = started.then(|| backend.as_mut()?.finish_text(rt).ok()).flatten();
        let bert = accelerated.unwrap_or_else(|| {
            if started {
                *backend = None;
            }
            self.bert.run(rt, &tokens)
        });
        rt.stage_done("albert");
        rt.observe_transposed("bert", &bert);
        let mut features = Tensor::new(&rt.scratch, self.config.hidden, tokens.len());
        Conv::new(self.bert_projection.singles()).run(&mut rt.pool, &bert, &mut features);
        drop(bert);
        rt.observe("d_en", &features);
        self.prosody.run(rt, features, &text, speaking_style, speed)
    }

    /// The text model, whose layers an accelerator can run.
    pub(crate) fn text_model(&self) -> &Bert {
        &self.bert
    }

    /// What the front end and the player need to know of the model.
    pub(crate) fn framing(&self) -> Framing {
        self.framing
    }

    /// The part of the network that an accelerator always runs.
    pub(crate) fn vocoder_core(&self) -> &VocoderCore {
        &self.generator.core
    }

    /// Starts the second half, prosody to waveform, and with a `backend` returns before that is done. One that fails
    /// is dropped, and the CPU takes over.
    pub(crate) fn start_render(
        &self,
        rt: &mut Runtime,
        backend: &mut Option<Box<dyn Backend>>,
        prosody: &Prosody,
        style: &[f32; STYLE_LEN],
        noise: Noise,
    ) -> Result<Rendering> {
        let timbre = &style[..self.config.style];
        rt.continue_profile();
        let frames = prosody.frames;
        let text = Tensor::from_rows(&rt.scratch, self.config.hidden, frames, |c, row| {
            row.copy_from_slice(&prosody.text[c * frames..][..frames]);
        });
        let decoder = self.generator.core.decoder.prepare(rt, &text, &prosody.pitch, &prosody.energy);
        drop(text);
        rt.stage_done("decoder_inputs");
        self.generator.start(rt, backend, decoder, &prosody.pitch, timbre, noise)
    }

    /// Finishes what [`Model::start_render`] started with the same `backend`.
    pub(crate) fn finish_render(
        &self,
        rt: &mut Runtime,
        backend: &mut Option<Box<dyn Backend>>,
        rendering: Rendering,
    ) -> Vec<f32> {
        rt.continue_profile();
        let wav = self.generator.finish(rt, backend, rendering);
        rt.observe_slice("wav", &wav, &[wav.len()]);
        wav
    }
}
