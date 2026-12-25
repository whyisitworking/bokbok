//! The simple way in: [`BokbokTts`] turns text into speech, whole or piece by piece.
use crate::accel::Accelerator;
use crate::audio::{self, SAMPLE_RATE};
use crate::error::{Error, Result};
use crate::fe::{ChunkWord, Frontend, Piece, MAX_CHARS};
use crate::model::{Family, Model, Prosody, SAMPLES_PER_FRAME};
use crate::synthesizer::{Audio, Chunk, Precision, Synthesizer};
use crate::voices::{Voice, Voices};
use crate::weights::Weights;
use std::collections::VecDeque;
use std::iter::FusedIterator;
use std::ops::{Range, RangeInclusive};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// The most characters that are prepared at once, but for a longer word. Few enough that a long text begins almost as
/// soon as a short one, and that whoever stops it is not kept waiting; enough that nearly every section can end with a
/// sentence.
const SECTION: usize = 3_000;

/// The longest piece, in frames: 30 s. Memory grows with a piece, and slow speech or many pauses make long ones out of
/// little text. At normal speed, the front end's chunks stay below this, but for some of Kokoro's slowest voice, the whispering
/// af_nicole. An accelerator keeps its memory up to here.
const PIECE_FRAMES: usize = 1_200;

/// Silence between trimmed pieces, as in the KittenTTS Python package: 0.15 s.
const PAUSE: usize = SAMPLE_RATE * 15 / 100;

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

    /// The accelerator in use. Not the one asked for if this device or build cannot use that, or if it failed on the
    /// way.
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
    seed: u64,
}

impl Default for Builder {
    fn default() -> Self {
        Self { threads: DEFAULT_THREADS, precision: Precision::Exact, accelerator: Accelerator::Cpu, seed: 0 }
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
    /// used, the CPU does the work instead: [`BokbokTts::accelerator`] tells.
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
        // Slower speech beats none.
        let _ = synthesizer.set_accelerator(self.accelerator);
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

/// Speech, ready to play: 24 kHz ([`SAMPLE_RATE`]), mono, in [-1, 1].
#[derive(Clone, Default, PartialEq)]
pub struct Speech {
    samples: Vec<f32>,
    /// Samples of the utterance before this.
    start: usize,
    words: Vec<Word>,
}

/// A spoken word and when it is heard, for captions and highlighting.
///
/// The times come from the lengths that the network gave the sounds, so they cost nothing extra. Expect them to be
/// right to within a few hundredths of a second.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    text: String,
    source: Range<usize>,
    /// Samples since the start of the utterance.
    start: usize,
    end: usize,
}

impl Word {
    /// The word as it is spoken, with its punctuation: "$5" makes the words "five" and "dollars".
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The bytes of the [`Utterance`]'s text that the word stands for. Words that were written as one, like those of
    /// "$5", all have the same, and so do all words of a longer stretch that is spelled out, like "3 + 4 = 7".
    pub fn source(&self) -> Range<usize> {
        self.source.clone()
    }

    /// The samples of the utterance in which the word is heard.
    pub(crate) fn samples(&self) -> Range<usize> {
        self.start..self.end
    }

    /// When the word begins, counted from the start of the utterance.
    pub fn start(&self) -> Duration {
        time(self.start)
    }

    /// When the word ends, counted from the start of the utterance.
    pub fn end(&self) -> Duration {
        time(self.end)
    }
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

    /// The words in it, in order. What makes no sound, like a dash, is not among them. A word too long for one piece
    /// is in each that has a part of it.
    pub fn words(&self) -> &[Word] {
        &self.words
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

/// When words are heard, by the frames of the tokens: Kokoro's rule (`KPipeline.join_timestamps`), which fits
/// KittenTTS too. The sound runs three frames ahead of the durations, and the space between two words is shared.
/// Unlike there, a word after punctuation begins with its first sound, not in the space before. `offset` is the time
/// of the first frame and `limits` are those of what is played, all in samples since the start of the utterance.
fn timed(words: Vec<ChunkWord>, durations: &[i32], base: usize, offset: i64, limits: Range<usize>) -> Vec<Word> {
    const LEAD: i64 = 3;
    let half_frame = SAMPLES_PER_FRAME as i64 / 2;
    // In half frames, the time at which every token begins, and the last one ends.
    let mut starts = vec![0];
    for &frames in durations {
        starts.push(starts[starts.len() - 1] + 2 * i64::from(frames));
    }
    let lead = 2 * LEAD.min(durations.first().map_or(0, |&frames| i64::from(frames)));
    let time = |half_frames: i64| {
        let sample = offset + (half_frames - lead) * half_frame;
        usize::try_from(sample).unwrap_or(0).clamp(limits.start, limits.end)
    };
    let half = |token: usize| (starts[token + 1] - starts[token]) / 2;
    let mut timed: Vec<Word> = Vec::with_capacity(words.len());
    for (i, word) in words.iter().enumerate() {
        let Range { start, end } = word.tokens;
        // One token between two words is the space.
        let is_near = |a: usize, b: usize| a + 1 == b;
        let before = if i > 0 && is_near(words[i - 1].tokens.end, start) { half(start - 1) } else { 0 };
        let after = if words.get(i + 1).is_some_and(|next| is_near(end, next.tokens.start)) { half(end) } else { 0 };
        timed.push(Word {
            text: word.text.clone(),
            source: base + word.source.start..base + word.source.end,
            start: time(starts[start] - before),
            end: time(starts[end] + after),
        });
    }
    timed
}

/// The pieces of an utterance, each spoken when asked for. Made by [`BokbokTts::stream`].
///
/// Ends after the last piece or the first error.
#[derive(Debug)]
#[must_use = "a stream speaks only as it is iterated over"]
pub struct Stream<'a> {
    tts: &'a mut BokbokTts,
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
    voice: Voice,
    /// Bytes of the text that the front end has read.
    read: usize,
    /// The pieces still to speak, each with the byte of the text that its words count from.
    pieces: VecDeque<(Piece, usize)>,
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
        let voice = voices.voice(utterance.voice.as_deref().or_else(|| voices.names().next()).unwrap_or_default())?;
        Ok(Self { utterance, voice, read: 0, pieces: VecDeque::new(), ready: None, spoken: 0 })
    }

    /// Speaks the next piece.
    pub fn next(&mut self, tts: &mut BokbokTts) -> Option<Result<Speech>> {
        let speech = self.speak(tts).transpose();
        if matches!(speech, None | Some(Err(_))) {
            self.read = self.utterance.text.len();
            self.pieces.clear();
        }
        speech
    }

    fn speak(&mut self, tts: &mut BokbokTts) -> Result<Option<Speech>> {
        // An overlapped synthesis also wants to know what comes next.
        let wanted = 1 + usize::from(tts.synthesizer.overlaps());
        while self.pieces.len() < wanted && self.read < self.utterance.text.len() {
            let section = first_section(&self.utterance.text[self.read..]);
            let base = self.read;
            self.read += section.len();
            let result = tts.frontend.run(section.as_bytes())?;
            let pieces = result.tokens.into_iter().zip(result.words);
            self.pieces.extend(pieces.map(|(tokens, words)| (Piece { tokens, words, is_cut: [false; 2] }, base)));
        }
        let Some((mut audio, Piece { words, is_cut, .. }, base)) = self.synthesize(tts)? else { return Ok(None) };
        // In nano's longest pauses, a few are not finite. They become silence.
        if !audio.samples.iter().any(|x| x.is_finite()) {
            return Err(Error::new("the model made no valid sound").in_file(&tts.weights));
        }

        let start = self.spoken;
        // For KittenTTS, a fixed pause replaces the silence that the start and end tokens make. Kokoro begins to speak up
        // to 0.15 s before its durations say, so its own package leaves the silence in.
        let (samples, offset) = if tts.model.family() == Family::KittenTts {
            let playable = audio::postprocess(&mut audio.samples, &audio.durations, start == 0);
            let pause = if start == 0 { 0 } else { PAUSE };
            let mut samples = Vec::with_capacity(pause + playable.len());
            samples.resize(pause, 0.0);
            samples.extend_from_slice(&audio.samples[playable.clone()]);
            (samples, (start + pause) as i64 - playable.start as i64)
        } else {
            let playable = audio::shorten_silence(&audio.samples, is_cut);
            audio.samples.truncate(playable.end);
            audio.samples.drain(..playable.start);
            audio::make_playable(&mut audio.samples);
            (audio.samples, start as i64 - playable.start as i64)
        };
        self.spoken += samples.len();
        let words = timed(words, &audio.durations, base, offset, start..self.spoken);
        Ok(Some(Speech { samples, start, words }))
    }

    /// The network's audio for the next piece, which is split if it turns out too long to speak at once: at low
    /// speed, or with many pauses.
    fn synthesize(&mut self, tts: &mut BokbokTts) -> Result<Option<(Audio, Piece, usize)>> {
        while let Some((piece, base)) = self.pieces.pop_front() {
            let chunk = |tokens| Chunk { tokens, style: self.voice.style(<[i32]>::len(tokens)) };
            // An accelerated synthesis would let the first sound wait for the second piece's prosody.
            let waiting = self.spoken == 0 && tts.synthesizer.accelerator() != Accelerator::Cpu;
            let next = self.pieces.front().filter(|_| !waiting).map(|(piece, _)| chunk(&piece.tokens));
            let speed = self.utterance.speed;
            let ready = self.ready.take().transpose();
            let result =
                ready.and_then(|ready| tts.synthesizer.synthesize_ahead(chunk(&piece.tokens), ready, next, speed));
            match result {
                Ok((audio, ready)) => {
                    self.ready = ready;
                    return Ok(Some((audio, piece, base)));
                }
                Err(Error::TooLong) => {
                    let halves = tts.frontend.split(&piece).ok_or(Error::TooLong)?;
                    halves.into_iter().rev().for_each(|half| self.pieces.push_front((half, base)));
                }
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }
}

/// As much of a text as to prepare at once, cut where a reader would pause: preferably after a paragraph, else after a
/// sentence, a line, a clause or a word. Numbers and abbreviations stay with their neighbours as long as there is
/// another place, since "5 km" is read differently in two parts. A word, such as a long link, stays whole if the front
/// end takes it at all: half a link is spelled out.
fn first_section(text: &str) -> &str {
    let Some((limit, _)) = text.char_indices().nth(SECTION) else { return text };
    let section = &text[..limit];
    let after = |line_break: &str| section.rfind(line_break).map(|at| at + line_break.len());
    let spaces = || section.rmatch_indices(char::is_whitespace).map(|(at, space)| at + space.len());
    // Judges a place by the text before and after the space, or all of the spaces.
    let after_word = |is_end: fn(&str, &str) -> bool| {
        let mut words = spaces().filter(|&at| !text[at..].starts_with(char::is_whitespace));
        words.find(|&at| is_end(section[..at].trim_end(), &text[at..]))
    };
    let end = after("\n\n")
        .max(after("\r\n\r\n"))
        .or_else(|| after_word(ends_sentence))
        .or_else(|| after("\n"))
        .or_else(|| {
            after_word(|before, after| before.ends_with([',', ';', ':']) && after.starts_with(char::is_alphabetic))
        })
        .or_else(|| after_word(|before, after| ends_plainly(before) && after.starts_with(char::is_lowercase)))
        .or_else(|| spaces().next());
    let after_long_word = || {
        let limit = text.char_indices().nth(MAX_CHARS).map_or(text.len(), |(limit, _)| limit);
        text[..limit].find(char::is_whitespace).unwrap_or(limit)
    };
    let end = end.unwrap_or_else(after_long_word);
    &text[..start_of_link(text, end).unwrap_or(end)]
}

/// Where the link begins that `end` is inside of, if any: `[text](target)`, which Kokoro takes for a hint.
fn start_of_link(text: &str, end: usize) -> Option<usize> {
    let link_end = |start: usize| {
        let rest = &text[start..];
        let rest = &rest[..rest.char_indices().nth(MAX_CHARS).map_or(rest.len(), |(limit, _)| limit)];
        let target = rest.find(']')? + 1;
        Some(start + target + rest[target..].strip_prefix('(')?.find(')')? + 2)
    };
    let starts = text[..end].match_indices('[').map(|(start, _)| start);
    starts.filter(|&start| start > 0).find(|&start| link_end(start).is_some_and(|link_end| link_end > end))
}

/// Whether a text surely ends with a sentence, given what follows. After a short word, a full stop may belong to an
/// abbreviation. After a closing quote, the sentence may go on: “Why?” Mary asked.
fn ends_sentence(text: &str, next: &str) -> bool {
    let inner = text.trim_end_matches(['"', '”', '\'', '’', ')', ']']);
    let is_quoted = inner.len() < text.len();
    if is_quoted && (next.starts_with(char::is_lowercase) || !inner.ends_with('.')) {
        return false;
    }
    match inner.strip_suffix('.') {
        Some(before) => before.chars().rev().take(5).filter(|c| c.is_alphabetic()).count() == 5,
        None => inner.ends_with(['!', '?', '…']),
    }
}

/// Whether the last word of a text has nothing but lower-case letters.
fn ends_plainly(text: &str) -> bool {
    text.rsplit(char::is_whitespace).next().is_some_and(|word| !word.is_empty() && word.chars().all(char::is_lowercase))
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

    /// "hI ju, bI." with the times that Kokoro's `KPipeline.join_timestamps` gives, but for the last word: there it
    /// begins at 20,400, halfway through the space.
    #[test]
    fn words_are_timed_like_kokoros() {
        let word = |tokens| ChunkWord { text: String::new(), source: 0..1, tokens };
        let words = vec![word(1..3), word(4..6), word(8..10)];
        let durations = [13, 2, 3, 1, 4, 5, 8, 2, 3, 6, 18, 1];
        let samples = |offset, limits| -> Vec<_> {
            timed(words.clone(), &durations, 0, offset, limits).iter().map(Word::samples).collect()
        };
        assert_eq!(samples(0, 0..40_000), [6_000..9_300, 9_300..15_000, 21_000..26_400]);
        // later in the text, with some of the silence before it cut off, and never outside of what is played
        assert_eq!(samples(94_000, 101_000..120_000), [101_000..103_300, 103_300..109_000, 115_000..120_000]);
    }

    #[test]
    fn long_text_is_cut_at_the_best_break_and_nothing_is_lost() {
        let words = "word ".repeat(400); // 2,000 characters
        for (text, first) in [
            (format!("{words}\n\n{words}\n{words}"), words.len() + 2),
            (format!("{words}\n{words}"), words.len() + 1),
            (format!("{words}\r\n\r\n{words}\r\n{words}"), words.len() + 4),
            (format!("{words}ended. Dr. X\n{words}"), words.len() + 7),
            (words.repeat(2), 3_000),
            (format!("{}“It ended.” Then {words}", "word ".repeat(300)), 1_516),
            (format!("{}“Ended?” he asked, {words}", "word ".repeat(300)), 1_523),
            (format!("{}It ended. “Stop!” Mary said, {words}", "word ".repeat(300)), 1_510),
            (format!("{words}one, two {}", "555 123 ".repeat(400)), words.len() + 5),
            (format!("{words}one,  two {}", "555  123 ".repeat(400)), words.len() + 6),
            (format!("{words}one  two {}", "555  123 ".repeat(400)), words.len() + 5),
            (format!("{words}one, 2 {}", "555 123 ".repeat(400)), words.len()),
            (format!("{words}and St. Louis {}", "5 km ".repeat(400)), words.len()),
            ("555 ".repeat(1_000), 3_000),
            ("x".repeat(3_001) + " and more", 3_001),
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
        let before = "word ".repeat(598); // 2,990 characters
        assert_eq!(first_section(&format!("{before}[the new york](/nˌu jˈɔɹk/) {words}")), before);
        assert_eq!(first_section(&format!("{before}[the new york] (/nˌu jˈɔɹk/) {words}")).len(), before.len() + 9);
    }
}
