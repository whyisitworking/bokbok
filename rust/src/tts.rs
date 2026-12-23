//! The simple way in: [`KittenTts`] turns text into speech, whole or piece by piece.
use crate::accel::Accelerator;
use crate::audio::{self, SAMPLE_RATE};
use crate::error::{Error, Result};
use crate::fe::{Frontend, MAX_CHARS};
use crate::model::{Model, Prosody};
use crate::synthesizer::{Audio, Chunk, Precision, Synthesizer};
use crate::voices::Voices;
use crate::weights::Weights;
use std::collections::VecDeque;
use std::iter::FusedIterator;
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// Silence between pieces, as in the KittenTTS Python package: 0.15 s.
const PAUSE: usize = SAMPLE_RATE * 15 / 100;

/// The speeds an [`Utterance`] may have.
pub const SPEEDS: RangeInclusive<f32> = 0.5..=4.0;

/// A text-to-speech engine: a model, its voices and the English front end.
///
/// Speaking takes `&mut self`, because it reuses the engine's threads and memory. To speak from several threads at
/// once, give each its own engine with [`try_clone`](Self::try_clone).
///
/// ```no_run
/// use kitten_oxide::{KittenTts, Utterance};
///
/// let mut tts = KittenTts::open("models/nano")?;
/// tts.synthesize("Hello from Rust.")?.write_wav("hello.wav")?;
///
/// let story = Utterance::new("Once upon a time...").voice("otis").speed(1.2);
/// for speech in tts.stream(story)? {
///     let samples = speech?.into_samples(); // 24 kHz mono, ready to play
/// }
/// # Ok::<(), kitten_oxide::Error>(())
/// ```
pub struct KittenTts {
    synthesizer: Synthesizer,
    voices: Voices,
    frontend: Frontend,
    /// What `frontend` was made from, to make another.
    language: Arc<Weights>,
    model: Arc<Model>,
    options: Builder,
}

impl std::fmt::Debug for KittenTts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KittenTts")
            .field("synthesizer", &self.synthesizer)
            .field("voices", &self.voices)
            .finish_non_exhaustive()
    }
}

impl KittenTts {
    /// Opens a model with the default options, see [`Builder::open`].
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

    /// The accelerator in use. Not the one asked for if this device or build cannot use that, or if it failed on the
    /// way.
    pub fn accelerator(&self) -> Accelerator {
        self.synthesizer.accelerator()
    }

    /// Speaks a text, and returns once all of it is ready. For long text, [`stream`](Self::stream) has the first
    /// sound sooner.
    pub fn synthesize(&mut self, utterance: impl Into<Utterance>) -> Result<Speech> {
        let mut samples = Vec::new();
        for speech in self.stream(utterance)? {
            samples.extend(speech?.samples);
        }
        Ok(Speech { samples, start: 0 })
    }

    /// Speaks a text piece by piece. A piece usually lasts up to 20 seconds, longer at low speed or with many
    /// pauses, but never more than 76.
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
        self.options.assemble(Arc::clone(&self.model), self.voices.clone(), Arc::clone(&self.language), frontend)
    }

    /// The C API's way to change the accelerator after opening.
    pub(crate) fn set_accelerator(&mut self, accelerator: Accelerator) -> Result<()> {
        self.options.accelerator = accelerator;
        self.synthesizer.set_accelerator(accelerator)
    }

    /// The C API's way to change the precision after opening.
    pub(crate) fn set_precision(&mut self, precision: Precision) {
        self.options.precision = precision;
        self.synthesizer.set_precision(precision);
    }
}

/// Options for opening a [`KittenTts`].
///
/// ```no_run
/// use kitten_oxide::{KittenTts, Precision};
///
/// let tts = KittenTts::builder().threads(4).precision(Precision::Fastest).open("models/nano")?;
/// # Ok::<(), kitten_oxide::Error>(())
/// ```
#[derive(Debug, Clone)]
#[must_use = "options do nothing until a model is opened"]
pub struct Builder {
    threads: usize,
    precision: Precision,
    accelerator: Accelerator,
    seed: u64,
}

impl Default for Builder {
    fn default() -> Self {
        Self { threads: 2, precision: Precision::Exact, accelerator: Accelerator::Cpu, seed: 0 }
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
    /// used, the CPU does the work instead: [`KittenTts::accelerator`] tells.
    ///
    /// A GPU takes a few tenths of a second to prepare when the model is opened. Its speech differs from the CPU's
    /// inaudibly.
    pub fn accelerator(mut self, accelerator: Accelerator) -> Self {
        self.accelerator = accelerator;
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
    pub fn open(&self, model: impl AsRef<Path>) -> Result<KittenTts> {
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
    ) -> Result<KittenTts> {
        let path = language.as_ref();
        let language = Arc::new(Weights::open(path)?);
        let frontend = Frontend::from_weights(&language).map_err(|e| e.in_file(path))?;
        let path = voices.as_ref();
        let voices = Voices::load(path)?;
        if voices.names().len() == 0 {
            return Err(Error::new("the file has no voices").in_file(path));
        }
        self.assemble(Arc::new(Model::load(model)?), voices, language, frontend)
    }

    fn assemble(
        &self,
        model: Arc<Model>,
        voices: Voices,
        language: Arc<Weights>,
        frontend: Frontend,
    ) -> Result<KittenTts> {
        let mut synthesizer = Synthesizer::new(Arc::clone(&model), self.threads)?;
        synthesizer.set_precision(self.precision);
        synthesizer.set_seed(self.seed);
        // Slower speech beats none.
        let _ = synthesizer.set_accelerator(self.accelerator);
        Ok(KittenTts { synthesizer, voices, frontend, language, model, options: self.clone() })
    }
}

/// Something to say, and how. Plain data: build it anywhere, and send it to the thread that speaks.
///
/// A `&str` or `String` becomes one with the default voice at normal speed.
#[derive(Debug, Clone, PartialEq)]
#[must_use = "an utterance is not spoken until it is passed to a `KittenTts`"]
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

    /// Selects a voice by name, in upper or lower case. The default is the first of [`KittenTts::voices`].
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

/// Speech, ready to play: 24 kHz ([`SAMPLE_RATE`]), mono, in [-1, 1].
#[derive(Clone, Default, PartialEq)]
pub struct Speech {
    samples: Vec<f32>,
    /// Samples of the utterance before this.
    start: usize,
}

impl std::fmt::Debug for Speech {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Speech").field("start", &self.start()).field("duration", &self.duration()).finish()
    }
}

impl Speech {
    /// The samples.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The samples, without copying them.
    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    /// When this begins, counted from the start of the utterance.
    pub fn start(&self) -> Duration {
        time(self.start)
    }

    /// How long this takes to play.
    pub fn duration(&self) -> Duration {
        time(self.samples.len())
    }

    /// Writes a 16-bit WAV file.
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, audio::wav(&self.samples)).map_err(|source| Error::File { path: path.to_owned(), source })
    }
}

fn time(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / SAMPLE_RATE as f64)
}

/// The pieces of an utterance, each spoken when asked for. Made by [`KittenTts::stream`].
///
/// Ends after the last piece or the first error.
#[derive(Debug)]
#[must_use = "a stream speaks only as it is iterated over"]
pub struct Stream<'a> {
    tts: &'a mut KittenTts,
    reading: Reading,
}

impl Iterator for Stream<'_> {
    type Item = Result<Speech>;

    fn next(&mut self) -> Option<Self::Item> {
        self.reading.next(self.tts)
    }
}

impl FusedIterator for Stream<'_> {}

/// How far an utterance has been read. Apart from the engine, so that the C API can keep the two side by side.
pub(crate) struct Reading {
    utterance: Utterance,
    voice: String,
    /// Bytes of the text that the front end has read.
    read: usize,
    /// Tokens of the pieces still to speak.
    pieces: VecDeque<Vec<i32>>,
    /// The first piece's prosody, if worked out already.
    ready: Option<Result<Prosody>>,
    /// Samples returned so far.
    spoken: usize,
}

impl std::fmt::Debug for Reading {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reading").field("utterance", &self.utterance).field("read", &self.read).finish_non_exhaustive()
    }
}

impl Reading {
    pub fn new(utterance: Utterance, voices: &Voices) -> Result<Self> {
        if !SPEEDS.contains(&utterance.speed) {
            return Err(Error::InvalidSpeed(utterance.speed));
        }
        let voice = utterance.voice.as_deref().or_else(|| voices.names().next()).unwrap_or_default().to_owned();
        voices.style(&voice, 0)?;
        Ok(Self { utterance, voice, read: 0, pieces: VecDeque::new(), ready: None, spoken: 0 })
    }

    /// Speaks the next piece.
    pub fn next(&mut self, tts: &mut KittenTts) -> Option<Result<Speech>> {
        let speech = self.speak(tts).transpose();
        if matches!(speech, None | Some(Err(_))) {
            self.read = self.utterance.text.len();
            self.pieces.clear();
        }
        speech
    }

    fn speak(&mut self, tts: &mut KittenTts) -> Result<Option<Speech>> {
        // An overlapped synthesis also wants to know what comes next.
        let wanted = 1 + usize::from(tts.synthesizer.overlaps());
        while self.pieces.len() < wanted && self.read < self.utterance.text.len() {
            let section = first_section(&self.utterance.text[self.read..]);
            self.read += section.len();
            self.pieces.extend(tts.frontend.run(section.as_bytes())?.tokens);
        }
        let Some(mut audio) = self.synthesize(tts)? else { return Ok(None) };

        let first = self.spoken == 0;
        let playable = audio::postprocess(&mut audio.samples, &audio.durations, first);
        let mut samples = Vec::with_capacity(PAUSE + playable.len());
        if !first {
            samples.resize(PAUSE, 0.0);
        }
        samples.extend_from_slice(&audio.samples[playable]);
        let start = self.spoken;
        self.spoken += samples.len();
        Ok(Some(Speech { samples, start }))
    }

    /// The network's audio for the next piece, which is split if it turns out too long to speak at once. That takes
    /// a slow voice and many pauses.
    fn synthesize(&mut self, tts: &mut KittenTts) -> Result<Option<Audio>> {
        while let Some(tokens) = self.pieces.pop_front() {
            let voices = &tts.voices;
            let chunk = |tokens| -> Result<_> { Ok(Chunk { tokens, style: voices.style(&self.voice, tokens.len())? }) };
            // An accelerated synthesis would let the first sound wait for the second piece's prosody.
            let waiting = self.spoken == 0 && tts.synthesizer.accelerator() != Accelerator::Cpu;
            let next = self.pieces.front().filter(|_| !waiting).map(|tokens| chunk(tokens)).transpose()?;
            let speed = self.utterance.speed;
            let ready = self.ready.take().transpose();
            let result = ready.and_then(|ready| tts.synthesizer.synthesize_ahead(chunk(&tokens)?, ready, next, speed));
            match result {
                Ok((audio, ready)) => {
                    self.ready = ready;
                    return Ok(Some(audio));
                }
                Err(Error::TooLong) => {
                    let halves = tts.frontend.split_tokens(&tokens).ok_or(Error::TooLong)?;
                    halves.into_iter().rev().for_each(|half| self.pieces.push_front(half));
                }
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }
}

/// As much of a text as the front end takes at once, cut where a reader would pause: preferably after a paragraph,
/// else after a sentence, a line or a word.
fn first_section(text: &str) -> &str {
    let Some((limit, _)) = text.char_indices().nth(MAX_CHARS) else { return text };
    let section = &text[..limit];
    let after = |line_break: &str| section.rfind(line_break).map(|at| at + line_break.len());
    let after_word = |is_end: fn(&str) -> bool| {
        section.rmatch_indices(char::is_whitespace).find(|&(at, _)| is_end(&section[..at])).map(|(at, s)| at + s.len())
    };
    let end = after("\n\n")
        .max(after("\r\n\r\n"))
        .or_else(|| after_word(ends_sentence))
        .or_else(|| after("\n"))
        .or_else(|| after_word(|_| true));
    &section[..end.unwrap_or(limit)]
}

/// Whether a text surely ends with a sentence. After a short word, a full stop may belong to an abbreviation.
fn ends_sentence(text: &str) -> bool {
    match text.strip_suffix('.') {
        Some(before) => before.chars().rev().take(5).filter(|c| c.is_alphabetic()).count() == 5,
        None => text.ends_with(['!', '?', '…']),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_and_utterances_can_move_between_threads() {
        fn is_send<T: Send + 'static>() {}
        is_send::<KittenTts>();
        is_send::<Utterance>();
        is_send::<Speech>();
        is_send::<Error>();
    }

    #[test]
    fn long_text_is_cut_at_the_best_break_and_nothing_is_lost() {
        let words = "word ".repeat(1_500); // 7,500 characters
        for (text, first) in [
            (format!("{words}\n\n{words}\n{words}"), words.len() + 2),
            (format!("{words}\n{words}"), words.len() + 1),
            (format!("{words}\r\n\r\n{words}\r\n{words}"), words.len() + 4),
            (format!("{words}ended. Dr. X\n{words}"), words.len() + 7),
            (words.repeat(2), 10_000),
            ("x".repeat(10_001), 10_000),
            ("é".repeat(10_001), 20_000),
        ] {
            assert_eq!(first_section(&text).len(), first);
            let (mut rest, mut sections) = (&text[..], 0);
            while !rest.is_empty() {
                let section = first_section(rest);
                assert!(!section.is_empty() && section.chars().count() <= MAX_CHARS);
                rest = &rest[section.len()..];
                sections += 1;
            }
            assert!(sections >= 2);
        }
        assert_eq!(first_section("short.\n\ntext"), "short.\n\ntext");
    }
}
