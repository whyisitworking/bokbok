//! The simple way in: [`BokbokTts`] turns text into speech, whole or piece by piece.
mod reading;
mod timing;

pub(crate) use reading::Reading;
pub use reading::Stream;

use crate::accel::Accelerator;
use crate::error::{Error, Result};
use crate::fe::Frontend;
use crate::model::Model;
use crate::speech::Speech;
use crate::synthesizer::{Precision, Synthesizer};
use crate::voices::Voices;
use crate::weights::Weights;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The longest piece, in frames: 30 s. Memory grows with a piece, and slow speech or many pauses make long ones out of
/// little text. At normal speed, the front end's chunks stay below this, but for some of Kokoro's slowest voice, the whispering
/// af_nicole. An accelerator keeps its memory up to here.
const PIECE_FRAMES: usize = 1_200;

/// Threads of an engine for which nobody has chosen.
pub(crate) const DEFAULT_THREADS: usize = 2;

/// The speeds an [`Utterance`] may have. Below this, the voices no longer pronounce clearly.
pub const SPEEDS: RangeInclusive<f32> = 0.7..=4.0;

/// A text-to-speech engine: a model, its voices and the English front end.
///
/// Speaking takes `&mut self`, because it reuses the engine's threads and memory. To speak from several threads at
/// once, give each its own engine with [`try_clone`](Self::try_clone).
///
/// ```no_run
/// use bokbok::{BokbokTts, Utterance};
///
/// let mut tts = BokbokTts::open("models/nano")?;
/// tts.synthesize("Hello from Rust.")?.write_wav("hello.wav")?;
///
/// let story = Utterance::new("Once upon a time...").voice("otis").speed(1.2);
/// for speech in tts.stream(story)? {
///     let samples = speech?.into_samples(); // 24 kHz mono, ready to play
/// }
/// # Ok::<(), bokbok::Error>(())
/// ```
pub struct BokbokTts {
    synthesizer: Synthesizer,
    voices: Voices,
    frontend: Frontend,
    /// What `frontend` was made from, to make another.
    language: Arc<Weights>,
    model: Arc<Model>,
    /// The file of `model`, to blame it.
    weights: PathBuf,
    options: Builder,
}

impl std::fmt::Debug for BokbokTts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BokbokTts")
            .field("synthesizer", &self.synthesizer)
            .field("voices", &self.voices)
            .finish_non_exhaustive()
    }
}

impl BokbokTts {
    /// Opens a model with the default options, see [`Builder::open`]. Its files must not change while the engine
    /// exists.
    pub fn open(model: impl AsRef<Path>) -> Result<Self> {
        Self::builder().open(model)
    }

    /// Options to open a model with.
    pub fn builder() -> Builder {
        Builder::default()
    }

    /// The voices to choose from. The first is the default.
    pub fn voices(&self) -> &Voices {
        &self.voices
    }

    /// The precision in effect, which depends on what the hardware supports.
    pub fn precision(&self) -> Precision {
        self.synthesizer.precision()
    }

    /// The accelerator in use. Not the one asked for if that failed on the way, or if the CPU
    /// [took over](Builder::cpu_fallback).
    pub fn accelerator(&self) -> Accelerator {
        self.synthesizer.accelerator()
    }

    /// Speaks a text, and returns once all of it is ready. For long text, [`stream`](Self::stream) has the first
    /// sound sooner.
    pub fn synthesize(&mut self, utterance: impl Into<Utterance>) -> Result<Speech> {
        let mut whole = Speech::default();
        for speech in self.stream(utterance)? {
            let speech = speech?;
            whole.samples.extend(speech.samples);
            whole.words.extend(speech.words);
        }
        Ok(whole)
    }

    /// Speaks a text piece by piece. A piece usually lasts up to 20 seconds, and never more than 31.
    ///
    /// Every step of the iterator computes, so run it on a thread of its own and queue what it returns: played one
    /// after another, the pieces sound exactly like the whole. To stop early, drop it.
    ///
    /// Fails if the voice does not exist or the speed is not in [`SPEEDS`].
    pub fn stream(&mut self, utterance: impl Into<Utterance>) -> Result<Stream<'_>> {
        let reading = Reading::new(utterance.into(), &self.voices)?;
        Ok(Stream { tts: self, reading })
    }

    /// Another engine with the same model and options, for another thread. They share the model's weights; threads
    /// and working memory are its own.
    pub fn try_clone(&self) -> Result<Self> {
        let frontend = Frontend::from_weights(&self.language)?;
        let (model, language) = (Arc::clone(&self.model), Arc::clone(&self.language));
        self.options.assemble(model, self.weights.clone(), self.voices.clone(), language, frontend)
    }

    /// The C API's way to change the accelerator after opening.
    pub(crate) fn set_accelerator(&mut self, accelerator: Accelerator) -> Result<()> {
        self.options.accelerator = accelerator;
        self.synthesizer.set_accelerator(accelerator)
    }

    pub(crate) fn cpu_fallback(&self) -> bool {
        self.options.cpu_fallback
    }

    /// The C API's way to change this after opening.
    pub(crate) fn set_cpu_fallback(&mut self, allowed: bool) {
        self.options.cpu_fallback = allowed;
        self.synthesizer.set_cpu_fallback(allowed);
    }

    /// The C API's way to change the precision after opening.
    pub(crate) fn set_precision(&mut self, precision: Precision) {
        self.options.precision = precision;
        self.synthesizer.set_precision(precision);
    }
}

/// Options for opening a [`BokbokTts`].
///
/// ```no_run
/// use bokbok::{BokbokTts, Precision};
///
/// let tts = BokbokTts::builder().threads(4).precision(Precision::Fastest).open("models/nano")?;
/// # Ok::<(), bokbok::Error>(())
/// ```
#[derive(Debug, Clone)]
#[must_use = "options do nothing until a model is opened"]
pub struct Builder {
    threads: usize,
    precision: Precision,
    accelerator: Accelerator,
    cpu_fallback: bool,
    seed: u64,
}

impl Default for Builder {
    fn default() -> Self {
        Self {
            threads: DEFAULT_THREADS,
            precision: Precision::Exact,
            accelerator: Accelerator::Cpu,
            cpu_fallback: false,
            seed: 0,
        }
    }
}

impl Builder {
    /// How many threads to compute with, counting the caller's. The default is 2; on phones, as many as there are
    /// fast cores is best.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// The trade between speed and fidelity. The default is [`Precision::Exact`].
    pub fn precision(mut self, precision: Precision) -> Self {
        self.precision = precision;
        self
    }

    /// The hardware for the heaviest part of the work. The default is [`Accelerator::Cpu`]. Where another cannot be
    /// used, opening fails with [`Error::Accelerator`], and so does speaking if it fails later. An app can then open the
    /// model again with the CPU, or have [`cpu_fallback`](Self::cpu_fallback) do that by itself.
    ///
    /// A GPU takes a few tenths of a second to prepare when the model is opened. Its speech differs from the CPU's
    /// inaudibly.
    pub fn accelerator(mut self, accelerator: Accelerator) -> Self {
        self.accelerator = accelerator;
        self
    }

    /// Whether the CPU takes over, also in the middle of a text, if the [accelerator](Self::accelerator) cannot do the
    /// work: [`BokbokTts::accelerator`] then tells. Off by default, since the CPU can be several times slower.
    pub fn cpu_fallback(mut self, allowed: bool) -> Self {
        self.cpu_fallback = allowed;
        self
    }

    /// Seeds the faint noise in the voice. An engine that speaks the same texts from the same seed makes the same
    /// audio.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Opens the model of this name: for `models/nano`, the files `nano.ktw`, `nano_en.ktv` and `en_frontend.ktf` in
    /// `models`. Models in one folder share the last.
    ///
    /// The files must not change while the engine exists, see [`crate::weights`].
    pub fn open(&self, model: impl AsRef<Path>) -> Result<BokbokTts> {
        let model = model.as_ref();
        let named = |suffix| {
            let mut name = model.file_name().unwrap_or_default().to_owned();
            name.push(suffix);
            model.with_file_name(name)
        };
        self.open_files(named(".ktw"), named("_en.ktv"), model.with_file_name("en_frontend.ktf"))
    }

    /// Opens a model from files anywhere: weights (`.ktw`), voices (`.ktv`) and language data (`.ktf`).
    ///
    /// The files must not change while the engine exists, see [`crate::weights`].
    pub fn open_files(
        &self,
        model: impl AsRef<Path>,
        voices: impl AsRef<Path>,
        language: impl AsRef<Path>,
    ) -> Result<BokbokTts> {
        let path = language.as_ref();
        let language = Arc::new(Weights::open(path)?);
        let frontend = Frontend::from_weights(&language).map_err(|e| e.in_file(path))?;
        let path = voices.as_ref();
        let voices = Voices::load(path)?;
        if voices.names().len() == 0 {
            return Err(Error::new("the file has no voices").in_file(path));
        }
        let weights = model.as_ref().to_owned();
        self.assemble(Arc::new(Model::load(&weights)?), weights, voices, language, frontend)
    }

    fn assemble(
        &self,
        model: Arc<Model>,
        weights: PathBuf,
        voices: Voices,
        language: Arc<Weights>,
        mut frontend: Frontend,
    ) -> Result<BokbokTts> {
        frontend.set_model(&model);
        let mut synthesizer = Synthesizer::new(Arc::clone(&model), self.threads)?;
        synthesizer.set_precision(self.precision);
        synthesizer.set_seed(self.seed);
        synthesizer.set_max_frames(PIECE_FRAMES);
        synthesizer.set_cpu_fallback(self.cpu_fallback);
        let opened = synthesizer.set_accelerator(self.accelerator);
        if !self.cpu_fallback {
            opened?;
        }
        Ok(BokbokTts { synthesizer, voices, frontend, language, model, weights, options: self.clone() })
    }
}

/// Something to say, and how. Plain data: build it anywhere, and send it to the thread that speaks.
///
/// A `&str` or `String` becomes one with the default voice at normal speed.
#[derive(Debug, Clone, PartialEq)]
#[must_use = "an utterance is not spoken until it is passed to a `BokbokTts`"]
pub struct Utterance {
    text: String,
    voice: Option<String>,
    speed: f32,
}

impl Utterance {
    /// English text of any length.
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into(), voice: None, speed: 1.0 }
    }

    /// Selects a voice by name, in upper or lower case, or a mix like `"otis:70+eleanor:30"`, see [`Voices::voice`].
    /// The default is the first of [`BokbokTts::voices`].
    pub fn voice(mut self, name: impl Into<String>) -> Self {
        self.voice = Some(name.into());
        self
    }

    /// Sets the speed, relative to the voice's own and in [`SPEEDS`]: above 1 is faster.
    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }
}

impl From<&str> for Utterance {
    fn from(text: &str) -> Self {
        Self::new(text)
    }
}

impl From<String> for Utterance {
    fn from(text: String) -> Self {
        Self::new(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_and_utterances_can_move_between_threads() {
        fn is_send<T: Send + 'static>() {}
        is_send::<BokbokTts>();
        is_send::<Utterance>();
        is_send::<Speech>();
        is_send::<Error>();
    }
}
