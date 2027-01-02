//! The way in: text, a voice and a seed become speech, piece by piece.
use super::decoder::{Decoder, Method};
use super::language::{Language, Prefix};
use super::prefix_file::{self, Key, IDENTITY};
use super::sampling::{ChatterboxSampling, Random};
use super::sound::{Networks, Sound};
use super::speaking::{Speaking, Spoken};
use super::text::{pieces, Piece};
use super::timing::times;
use super::tokenizer::Tokenizer;
use super::vocoder::Vocoder;
use super::voice::{Voice, Voices};
use super::watermark::Watermark;
use crate::accel::Accelerator;
use crate::audio::SAMPLE_RATE;
use crate::cpu;
#[cfg(feature = "probes")]
use crate::cpu::pin_current_thread;
use crate::error::{Error, Result};
use crate::pool::ThreadPool;
use crate::runtime::Runtime;
use crate::speech::{Speech, Word};
use crate::weights::Weights;
use std::panic::resume_unwind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

/// Pieces that the language model speaks side by side, after the first.
const WIDTH: usize = 4;
pub(super) const THREADS: usize = 2;
/// The speech token for silence. The original adds three to every piece, which the sound part looks ahead to.
const SILENCE: [u32; 3] = [4299; 3];

/// How [`ChatterboxTts`] makes sound from what the language model says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatterboxMethod {
    /// One step from noise to the spectrogram, with the voice's clip computed beforehand. The quickest, but now and then a
    /// sound comes out rough.
    Fast,
    /// Two steps as the original, but with the voice's clip computed beforehand: between the other two in speed. It keeps about
    /// 120 MB for that, and the fast one 60 MB.
    #[default]
    Balanced,
    /// Two steps, as the original.
    Original,
}

/// Chatterbox Nano or Turbo, with voices made from recordings.
///
/// The same text, voice and seed give the same speech every time, as long as the same hardware computes it.
pub struct ChatterboxTts {
    rt: Runtime,
    /// For the sound part while an accelerator is in use, as the language model then goes on at the same time.
    sound_rt: Option<Runtime>,
    tokenizer: Tokenizer,
    language: Language,
    sound: Sound,
    voices: Voices,
    /// Voices from other files, whole, so that those may change or go.
    added: Vec<Voice>,
    /// Of all voices, the model's own first.
    names: Vec<String>,
    /// The file of the weights, to blame it.
    weights: PathBuf,
    /// If none was named, the voice decides.
    method: Option<Method>,
    sampling: ChatterboxSampling,
    seed: u64,
    watermark: Watermark,
    marks: bool,
    /// Counts what would make the rest of a text sound different from its beginning.
    changes: u64,
    ready: Option<Ready>,
    /// Which weights these are. Files from before there was such a record have none.
    identity: Option<[u8; IDENTITY]>,
    cache_folder: Option<PathBuf>,
    /// Pieces that the language model speaks side by side, after the first.
    width: usize,
    /// CPUs for the language model and for the sound part, if they are fixed.
    #[cfg(feature = "probes")]
    cpus: Option<[Vec<usize>; 2]>,
    /// Lets the language model wait while there is sound to make.
    #[cfg(test)]
    one_after_the_other: bool,
}

/// A voice with what is computed from it once.
struct Ready {
    voice: Voice,
    /// How it speaks if the app named no method.
    usual: Method,
    prefix: Prefix,
}

impl std::fmt::Debug for ChatterboxTts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatterboxTts").field("weights", &self.weights).finish_non_exhaustive()
    }
}

/// Upper and lower case are the same.
fn is_among(names: &[String], name: &str) -> bool {
    names.iter().any(|known| known.eq_ignore_ascii_case(name))
}

/// What such a CPU lacks to compute the model.
fn lacking(fp16: bool, dotprod: bool) -> Option<&'static str> {
    match (fp16, dotprod) {
        (false, _) => Some("half-precision arithmetic (ARMv8.2)"),
        (_, false) => Some("int8 dot products (ARMv8.2)"),
        _ => None,
    }
}

impl ChatterboxTts {
    /// Whether this CPU can compute the model: some phones from before 2018 cannot. [`open`](Self::open) then returns
    /// [`Error::UnsupportedCpu`].
    pub fn is_supported() -> bool {
        lacking(cpu::has_fp16(), cpu::has_dotprod()).is_none()
    }

    /// Opens the model of this name: for `models/chatterbox_nano`, the files `chatterbox_nano.ktw` and
    /// `chatterbox_nano.cbv` in `models`, and `models/chatterbox_turbo` likewise. They must not change while the engine
    /// exists.
    pub fn open(model: impl AsRef<Path>) -> Result<Self> {
        let model = model.as_ref();
        let named = |suffix| {
            let mut name = model.file_name().unwrap_or_default().to_owned();
            name.push(suffix);
            model.with_file_name(name)
        };
        Self::open_files(named(".ktw"), named(".cbv"))
    }

    /// Opens a model from files anywhere: weights (`.ktw`) and voices (`.cbv`).
    pub fn open_files(weights: impl AsRef<Path>, voices: impl AsRef<Path>) -> Result<Self> {
        Self::open_on(weights.as_ref(), voices.as_ref(), lacking(cpu::has_fp16(), cpu::has_dotprod()))
    }

    fn open_on(weights: &Path, voices_path: &Path, lacking: Option<&'static str>) -> Result<Self> {
        if let Some(what) = lacking {
            return Err(Error::UnsupportedCpu(what));
        }
        let path = weights.to_owned();
        let weights = Weights::open(&path)?;
        let voices = Voices::load(voices_path)?;
        if voices.names().is_empty() {
            return Err(Error::new("the file has no voices").in_file(voices_path));
        }
        let parts = || {
            let (tokenizer, language) = (Tokenizer::new(&weights)?, Language::new(&weights)?);
            let networks = Networks { decoder: Decoder::new(&weights)?, vocoder: Vocoder::new(&weights)? };
            Ok::<_, Error>((tokenizer, language, networks, Watermark::new(&weights)?))
        };
        let (tokenizer, language, networks, watermark) = parts().map_err(|e| e.in_file(&path))?;
        let identity = weights.raw("identity").ok().and_then(|bytes| (*bytes).try_into().ok());
        let sound = Sound::new(networks);
        let rt = Runtime::new(THREADS)?;
        let names = voices.names().to_vec();
        Ok(Self {
            rt,
            sound_rt: None,
            tokenizer,
            language,
            sound,
            voices,
            added: Vec::new(),
            names,
            weights: path,
            method: None,
            sampling: ChatterboxSampling::default(),
            seed: 0,
            watermark,
            marks: true,
            changes: 0,
            ready: None,
            identity,
            cache_folder: None,
            width: WIDTH,
            #[cfg(feature = "probes")]
            cpus: None,
            #[cfg(test)]
            one_after_the_other: false,
        })
    }

    /// How many threads to compute with, counting the caller's. The default is 2.
    pub fn threads(mut self, threads: usize) -> Result<Self> {
        self.set_threads(threads)?;
        Ok(self)
    }

    pub(crate) fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.rt.pool = ThreadPool::new(threads)?;
        if let Some(rt) = &mut self.sound_rt {
            rt.pool = ThreadPool::new(threads)?;
        }
        Ok(())
    }

    /// Where to keep what is computed from each voice, 7.5 MB for Chatterbox Nano and about 20 MB for Turbo, so that it
    /// is there at once the next time. The folder is made if need be, and may be emptied at any time. By default nothing
    /// is kept.
    ///
    /// **These files are as private as the voices:** whoever has one can speak with that voice. Name a folder that only
    /// the app can read, and empty it when a voice is deleted.
    pub fn cache_folder(mut self, folder: impl AsRef<Path>) -> Self {
        self.set_cache_folder(folder.as_ref());
        self
    }

    pub(crate) fn set_cache_folder(&mut self, folder: &Path) {
        self.cache_folder = Some(folder.to_owned()).filter(|folder| !folder.as_os_str().is_empty());
        self.changes += 1;
    }

    /// Whether the speech has Perth, a mark by Resemble AI that is hard to hear, and by which software can tell that no
    /// person spoke. It does by default.
    pub fn watermark(mut self, on: bool) -> Self {
        self.set_watermark(on);
        self
    }

    pub(crate) fn set_watermark(&mut self, on: bool) {
        self.marks = on;
        self.changes += 1;
    }

    /// Without this, the model's own voices speak with [`ChatterboxMethod::Balanced`], and
    /// [added ones](Self::add_voice) with [`ChatterboxMethod::Original`], which is truer to the person.
    pub fn method(mut self, method: ChatterboxMethod) -> Self {
        self.set_method(Some(method));
        self
    }

    pub(crate) fn set_method(&mut self, method: Option<ChatterboxMethod>) {
        self.method = method.map(|method| match method {
            ChatterboxMethod::Fast => Method::Fast,
            ChatterboxMethod::Balanced => Method::Balanced,
            ChatterboxMethod::Original => Method::Original,
        });
        self.changes += 1;
    }

    /// Computes the sound part on `accelerator`. The default is [`Accelerator::Cpu`]. Fails with
    /// [`Error::Accelerator`] if this device or build cannot do it, and so does speaking if it fails later. An app can
    /// then open the model again with the CPU, or have [`cpu_fallback`](Self::cpu_fallback) do that by itself.
    pub fn accelerator(mut self, accelerator: Accelerator) -> Result<Self> {
        self.set_accelerator(accelerator)?;
        Ok(self)
    }

    pub(crate) fn set_accelerator(&mut self, accelerator: Accelerator) -> Result<()> {
        let opened = self.sound.open(&mut self.rt, accelerator);
        self.share_out();
        opened
    }

    /// Whether the CPU takes over, also in the middle of a text, if the [accelerator](Self::accelerator) cannot do the
    /// work: [`accelerator_failure`](Self::accelerator_failure) then says why. Off by default, since the CPU can be
    /// several times slower. To be called before [`accelerator`](Self::accelerator).
    pub fn cpu_fallback(mut self, allowed: bool) -> Self {
        self.set_cpu_fallback(allowed);
        self
    }

    pub(crate) fn set_cpu_fallback(&mut self, allowed: bool) {
        self.sound.cpu_fallback = allowed;
    }

    /// Gives the sound part threads and memory of its own if an accelerator is in use, and takes them back otherwise.
    fn share_out(&mut self) {
        if self.sound.accelerator() == Accelerator::Cpu {
            self.sound_rt = None;
        } else if self.sound_rt.is_none() {
            // Without them, the two parts take turns.
            self.sound_rt = Runtime::new(self.rt.pool.threads()).ok();
        }
    }

    /// What computes the sound part now.
    pub fn accelerator_in_use(&self) -> Accelerator {
        self.sound.accelerator()
    }

    /// Why the accelerator that was asked for is not in use, if it is not.
    pub fn accelerator_failure(&self) -> Option<&str> {
        self.sound.failure()
    }

    /// Seeds the choices of the model. Another seed is another way to say the same. The default is 0.
    pub fn seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// How freely the model chooses, from the next text on.
    ///
    /// ```no_run
    /// # fn main() -> bokbok::Result<()> {
    /// # let mut tts = bokbok::ChatterboxTts::open("models/chatterbox_nano")?;
    /// let mut sampling = bokbok::ChatterboxSampling::default();
    /// sampling.temperature = 0.6;
    /// tts.set_sampling(sampling)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_sampling(&mut self, sampling: ChatterboxSampling) -> Result<()> {
        self.sampling = sampling.checked()?;
        Ok(())
    }

    /// The names of the voices: the model's own in alphabetical order, then the added ones. The first is the default.
    pub fn voices(&self) -> &[String] {
        &self.names
    }

    /// Adds the voice of a file with only one, such as those of a [`ChatterboxCloner`](crate::ChatterboxCloner). The file
    /// is read at once and not needed any more.
    ///
    /// One that was added before under the same name is replaced, which ends the text that it speaks. The names of the
    /// model's own voices are taken. After an error, all is as before.
    pub fn add_voice(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let file = Voices::load(path)?;
        let [name] = file.names() else {
            return Err(Error::new(format!("the file has {} voices, not one", file.names().len())).in_file(path));
        };
        if is_among(self.voices.names(), name) {
            return Err(Error::new(format!("the model has a voice of its own with the name {name:?}")));
        }
        let voice = file.voice(name)?;
        if is_among(&self.names, &voice.name) {
            self.remove_voice(&voice.name)?;
        }
        self.names.push(voice.name.clone());
        self.added.push(voice);
        Ok(())
    }

    /// Forgets an added voice, after it has deleted what the [cache folder](Self::cache_folder) has of it, whichever
    /// model computed that. Ends the text that it speaks. The model's own voices stay.
    pub fn remove_voice(&mut self, name: &str) -> Result<()> {
        if is_among(self.voices.names(), name) {
            return Err(Error::new(format!("the voice {name:?} is the model's own")));
        }
        let Some(at) = self.added.iter().position(|voice| voice.name.eq_ignore_ascii_case(name)) else {
            return Err(Error::UnknownVoice(name.to_owned()));
        };
        if let Some(folder) = &self.cache_folder {
            prefix_file::remove(folder, &self.added[at])?;
        }
        self.added.remove(at);
        self.names.remove(self.voices.names().len() + at);
        if self.ready.as_ref().is_some_and(|ready| ready.voice.name.eq_ignore_ascii_case(name)) {
            self.ready = None;
            self.sound.forget();
            self.changes += 1;
        }
        Ok(())
    }

    /// Computes what all speech of a voice has in common, which [`stream`](Self::stream) otherwise does first. One
    /// voice is kept ready.
    pub fn prepare(&mut self, voice: &str) -> Result<()> {
        if self.ready.as_ref().is_none_or(|ready| !ready.voice.name.eq_ignore_ascii_case(voice)) {
            let added = self.added.iter().find(|added| added.name.eq_ignore_ascii_case(voice)).cloned();
            let usual = if added.is_some() { Method::Original } else { Method::Balanced };
            let voice = added.map_or_else(|| self.voices.voice(voice), Ok)?;
            // The memory of the old one first.
            self.ready = None;
            self.sound.forget();
            self.changes += 1;
            let prefix = self.prefix(&voice);
            self.ready = Some(Ready { voice, usual, prefix });
        }
        let prepared = self.ready.as_ref().map_or(Ok(()), |ready| {
            let rt = self.sound_rt.as_mut().unwrap_or(&mut self.rt);
            self.sound.prepare(rt, &ready.voice, self.method.unwrap_or(ready.usual))
        });
        self.share_out();
        prepared
    }

    /// The folder and the key for what is computed from this voice, if it is to be kept.
    fn cache_of(&self, voice: &Voice) -> Option<(&Path, Key)> {
        let folder = self.cache_folder.as_deref().filter(|_| self.language.is_int8());
        folder.zip(self.identity.as_ref()).map(|(folder, id)| (folder, prefix_file::key(id, voice)))
    }

    /// From the cache folder if it is there.
    fn prefix(&mut self, voice: &Voice) -> Prefix {
        let cache = self.cache_of(voice).map(|(folder, key)| (folder.to_owned(), key));
        let (size, positions) = (self.language.size(), Language::positions(voice));
        if let Some(prefix) = cache.as_ref().and_then(|(folder, key)| prefix_file::read(folder, *key, size, positions))
        {
            self.rt.stage_done("voice from the cache");
            return prefix;
        }
        let prefix = self.language.prefix(&mut self.rt, voice);
        if let Some((folder, key)) = cache {
            prefix_file::write(&folder, key, &prefix);
        }
        self.rt.stage_done("voice read by the model");
        prefix
    }

    /// Speaks a text piece by piece, with the first voice if none is named. Every step of the iterator computes. Played
    /// one after another, the pieces are the whole.
    pub fn stream<'a>(&'a mut self, text: &str, voice: Option<&str>) -> Result<ChatterboxStream<'a>> {
        self.stream_side_by_side(text, voice, self.width)
    }

    fn stream_side_by_side(&mut self, text: &str, voice: Option<&str>, width: usize) -> Result<ChatterboxStream<'_>> {
        let reading = self.begin_side_by_side(text, voice, width)?;
        Ok(ChatterboxStream { tts: self, reading })
    }

    /// As [`stream`](Self::stream), for those who cannot borrow the engine for so long.
    pub(crate) fn begin(&mut self, text: &str, voice: Option<&str>) -> Result<ChatterboxReading> {
        self.begin_side_by_side(text, voice, self.width)
    }

    fn begin_side_by_side(&mut self, text: &str, voice: Option<&str>, width: usize) -> Result<ChatterboxReading> {
        self.rt.start_profile();
        self.sound_rt.iter_mut().for_each(Runtime::start_profile);
        let voice = voice.unwrap_or(&self.names[0]).to_owned();
        self.prepare(&voice)?;
        self.rt.stage_done("voice");
        let mut speaking = Speaking::new(pieces(&self.tokenizer, text), self.seed, width);
        speaking.sampling = self.sampling;
        Ok(ChatterboxReading { speaking, text: text.to_owned(), start: 0, changes: self.changes, is_over: false })
    }

    /// Says given speech tokens, for a text in tokens, piece by piece. The model computes as always, so that this is as
    /// fast as speech.
    #[cfg(any(test, feature = "probes"))]
    #[doc(hidden)]
    pub fn stream_tokens(&mut self, script: Vec<(Vec<u32>, Vec<u32>)>) -> Result<ChatterboxStream<'_>> {
        let (texts, said): (Vec<_>, Vec<_>) = script.into_iter().unzip();
        let mut stream = self.stream("", None)?;
        let pieces = texts.into_iter().map(|tokens| Piece { tokens, words: Vec::new() }).collect();
        stream.reading.speaking = Speaking::new(pieces, stream.tts.seed, stream.tts.width);
        stream.reading.speaking.script = Some(said);
        Ok(stream)
    }

    /// Fixes the threads of the language model and of the sound part to these CPUs, for as many threads as there are.
    /// Returns false if the system refuses. After [`accelerator`](Self::accelerator).
    #[cfg(feature = "probes")]
    #[doc(hidden)]
    pub fn pin(&mut self, language: Vec<usize>, sound: Vec<usize>) -> bool {
        let done = self.rt.pool.pin(&language[1..])
            && self.sound_rt.as_mut().is_none_or(|rt| rt.pool.pin(&sound[1..]))
            && pin_current_thread(sound[0]);
        self.cpus = Some([language, sound]);
        done
    }

    /// Has the language model speak so many pieces side by side, 1 to 8, to measure what that gains.
    #[cfg(feature = "probes")]
    #[doc(hidden)]
    pub fn set_side_by_side(&mut self, pieces: usize) {
        self.width = pieces;
    }

    /// Measures the stages from the next text on.
    #[cfg(any(test, feature = "probes"))]
    #[doc(hidden)]
    pub fn set_profiling(&mut self, profiling: bool) {
        self.rt.set_profiling(profiling);
        self.sound_rt.iter_mut().for_each(|rt| rt.set_profiling(profiling));
    }

    /// Has the CPU's vocoder use other noise, to judge what chance does.
    #[cfg(any(test, feature = "probes"))]
    #[doc(hidden)]
    pub fn set_noise(&mut self, seed: u64) {
        self.sound.noise = Some(seed);
    }

    /// Has every piece that an accelerator speaks sound as if it had this pitch in Hz, to measure what that takes.
    #[cfg(feature = "probes")]
    #[doc(hidden)]
    pub fn set_pitch(&mut self, hz: f32) {
        self.sound.steady_pitch = Some(hz);
    }

    /// Milliseconds of every stage since the text began. With an accelerator, the language model works at the same time
    /// as the others.
    #[cfg(any(test, feature = "probes"))]
    #[doc(hidden)]
    pub fn stage_times(&self) -> Vec<(&'static str, f64)> {
        [Some(&self.rt), self.sound_rt.as_ref()].into_iter().flatten().flat_map(Runtime::stage_times).copied().collect()
    }

    /// The most working memory that was in use at once, in bytes.
    #[cfg(any(test, feature = "probes"))]
    #[doc(hidden)]
    pub fn peak_bytes(&self) -> usize {
        self.rt.scratch.peak_bytes() + self.sound_rt.as_ref().map_or(0, |rt| rt.scratch.peak_bytes())
    }

    /// Bytes that the accelerator holds.
    #[cfg(any(test, feature = "probes"))]
    #[doc(hidden)]
    pub fn accelerator_bytes(&self) -> usize {
        self.sound.accelerator_bytes()
    }

    /// The sound of a piece, and what computed it. With an accelerator in use, the language model goes on with the
    /// pieces of `ahead` in the meantime.
    fn sound(&mut self, spoken: &Spoken, ahead: &mut Speaking) -> Result<(Vec<f32>, Accelerator)> {
        #[cfg(feature = "probes")]
        let cpus = self.cpus.clone();
        let Self { rt, sound_rt, language, sound, method, ready, .. } = self;
        let Ready { voice, usual, prefix } = ready.as_ref().expect("a stream begins with a voice");
        let tokens = [&spoken.tokens[..], &SILENCE].concat();
        // Apart from the numbers that chose the tokens.
        let random = Random::new(!ahead.seed, spoken.piece as u64);
        let run = |rt: &mut Runtime| {
            let result = sound.run(rt, voice, &tokens, method.unwrap_or(*usual), random);
            rt.scratch.end_round();
            result
        };
        let Some(sound_rt) = sound_rt else { return run(rt) };
        sound_rt.continue_profile();
        #[cfg(test)]
        if self.one_after_the_other {
            let result = run(sound_rt);
            rt.continue_profile();
            return result;
        }
        let enough = AtomicBool::new(false);
        let result = thread::scope(|scope| {
            /// Also if there is a panic.
            struct AtTheEnd<'a>(&'a AtomicBool);
            impl Drop for AtTheEnd<'_> {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Relaxed);
                }
            }
            let at_the_end = AtTheEnd(&enough);
            // If there is no thread to be had, the model goes on later.
            let other = thread::Builder::new().name("bokbok-language".to_owned()).spawn_scoped(scope, || {
                #[cfg(feature = "probes")]
                cpus.iter().for_each(|[language, _]| _ = pin_current_thread(language[0]));
                rt.continue_profile();
                ahead.work_ahead(rt, language, prefix, || enough.load(Ordering::Relaxed));
                rt.stage_done("language");
            });
            let result = run(sound_rt);
            drop(at_the_end);
            if let Ok(other) = other {
                other.join().unwrap_or_else(|panic| resume_unwind(panic));
            }
            result
        });
        self.rt.continue_profile();
        self.share_out();
        result
    }

    /// Finds the words of a piece in its sound. `start` is in samples of the utterance.
    fn speech(
        &mut self,
        text: &str,
        piece: &Piece,
        spoken: &Spoken,
        mut samples: Vec<f32>,
        start: usize,
    ) -> Result<Speech> {
        if !samples.iter().all(|x| x.is_finite()) {
            return Err(Error::new("the model made a sound that is not finite").in_file(&self.weights));
        }
        let times = times(&spoken.shares, piece.tokens.len(), &piece.words, &samples);
        let place = |seconds: f64| start + ((seconds * SAMPLE_RATE as f64).round() as usize).min(samples.len());
        let words = piece.words.iter().zip(times).map(|(word, (from, to))| {
            Word::new(text[word.source.clone()].to_owned(), word.source.clone(), place(from), place(to))
        });
        let words = words.collect();
        self.rt.stage_done("words");
        // Only now, as the words are found by how quiet the sound is between them.
        if self.marks {
            self.watermark.mark(&mut self.rt, &mut samples);
        }
        Ok(Speech { samples, start, words })
    }
}

/// The pieces of a text, from [`ChatterboxTts::stream`].
pub struct ChatterboxStream<'a> {
    tts: &'a mut ChatterboxTts,
    reading: ChatterboxReading,
}

/// A text that is being spoken, without the engine. It ends when the engine is told to speak in another way.
pub(crate) struct ChatterboxReading {
    speaking: Speaking,
    text: String,
    /// Samples before the next piece.
    start: usize,
    changes: u64,
    /// After an error.
    is_over: bool,
}

impl std::fmt::Debug for ChatterboxStream<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatterboxStream").field("text", &self.reading.text).finish_non_exhaustive()
    }
}

/// A piece of speech and what the model said for it, to judge both.
#[doc(hidden)]
#[derive(Debug)]
pub struct ChatterboxPiece {
    pub speech: Speech,
    pub tokens: Vec<u32>,
    pub text_tokens: Vec<u32>,
    /// `[speech token][text token]`
    pub shares: Vec<f32>,
    /// The model did not find an end.
    pub endless: bool,
    /// What computed the sound.
    pub accelerator: Accelerator,
}

impl ChatterboxStream<'_> {
    /// As [`Iterator::next`], with all details.
    #[doc(hidden)]
    pub fn next_piece(&mut self) -> Option<Result<ChatterboxPiece>> {
        self.reading.next(self.tts)
    }
}

impl ChatterboxReading {
    /// Speaks the next piece. An error is the last thing that comes.
    pub fn next(&mut self, tts: &mut ChatterboxTts) -> Option<Result<ChatterboxPiece>> {
        if self.is_over || self.changes != tts.changes {
            return None;
        }
        let piece = self.speak(tts);
        self.is_over = matches!(piece, Some(Err(_)));
        piece
    }

    fn speak(&mut self, tts: &mut ChatterboxTts) -> Option<Result<ChatterboxPiece>> {
        let Self { speaking, text, start, .. } = self;
        let prefix = &tts.ready.as_ref()?.prefix;
        tts.rt.continue_profile();
        #[cfg(feature = "probes")]
        tts.cpus.iter().for_each(|[language, _]| _ = pin_current_thread(language[0]));
        let spoken = speaking.next(&mut tts.rt, &tts.language, prefix)?;
        #[cfg(feature = "probes")]
        tts.cpus.iter().for_each(|[_, sound]| _ = pin_current_thread(sound[0]));
        tts.rt.stage_done("language");
        let (samples, accelerator) = match tts.sound(&spoken, speaking) {
            Ok(sound) => sound,
            Err(error) => return Some(Err(error)),
        };
        let speech = tts.speech(text, &speaking.pieces()[spoken.piece], &spoken, samples, *start);
        let piece = speech.map(|speech| {
            *start += speech.samples.len();
            let Spoken { piece: spoken_piece, tokens, shares, endless } = spoken;
            let text_tokens = speaking.pieces()[spoken_piece].tokens.clone();
            ChatterboxPiece { speech, tokens, text_tokens, shares, endless, accelerator }
        });
        Some(piece)
    }
}

impl Iterator for ChatterboxStream<'_> {
    type Item = Result<Speech>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_piece().map(|piece| piece.map(|piece| piece.speech))
    }
}

#[cfg(test)]
mod tests {
    use super::super::sound::tests::Pretender;
    use super::super::tests::{model, temporary};
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::time::Instant;

    const TEXT: &str = "The rain had stopped by noon. Nobody in the village had expected that, least of all the old \
        fisherman. He put down his cup, looked at the sky for a long time, and smiled. Then he went to get his boat. It \
        took him an hour to reach the harbour, and by then half of the village was already there, waiting for him. What \
        would he say to them? He did not know. He had never been good with words, and today was no different. So he \
        said nothing at all, and they understood him perfectly well.";

    fn open() -> ChatterboxTts {
        ChatterboxTts::open(model("chatterbox_nano")).unwrap()
    }

    /// With a backend that computes on the CPU, so that nothing here needs a GPU.
    fn with(backend: Box<Pretender>) -> ChatterboxTts {
        let mut tts = open();
        tts.sound.set_backend(backend);
        tts.share_out();
        tts
    }

    /// The sound with its words, the tokens and shares of all pieces, and what made the sound.
    type Whole = (Speech, Vec<u32>, Vec<f32>, Accelerator);

    fn all(tts: &mut ChatterboxTts, text: &str) -> Vec<Whole> {
        let mut stream = tts.stream(text, None).unwrap();
        let pieces = std::iter::from_fn(|| stream.next_piece());
        pieces.map(|piece| piece.unwrap()).map(|p| (p.speech, p.tokens, p.shares, p.accelerator)).collect()
    }

    fn overlapping_changes_nothing_in(mut tts: ChatterboxTts) {
        let text = [TEXT; 3].join(" ");
        assert!(tts.sound_rt.is_some());
        let overlapping = all(&mut tts, &text);
        tts.one_after_the_other = true;
        assert!(overlapping.len() >= 8, "{} pieces", overlapping.len());
        assert!(overlapping == all(&mut tts, &text));
        assert!(overlapping.iter().all(|piece| piece.3 == Accelerator::Gpu));
        assert_eq!(tts.accelerator_failure(), None);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn overlapping_changes_nothing() {
        overlapping_changes_nothing_in(with(Pretender::new(("", 0, false)).0));
    }

    #[cfg(gpu)]
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn overlapping_changes_nothing_with_a_gpu() {
        let _gpu = crate::accel::tests::share_gpu();
        overlapping_changes_nothing_in(open().accelerator(Accelerator::Gpu).unwrap());
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_first_piece_is_not_held_up() {
        let (backend, calls) = Pretender::new(("", 0, false));
        let mut tts = with(backend);
        tts.prepare("original").unwrap();
        calls.lock().unwrap().clear();
        let mut stream = tts.stream(TEXT, None).unwrap();
        stream.reading.speaking.hooks.log = Some(calls.clone());
        let piece = stream.next_piece().unwrap().unwrap();
        let calls = calls.lock().unwrap();
        let passes = calls.iter().position(|call| *call != "pass").unwrap();
        // The model reads up to eight tokens of the text at once, and then says one with each pass.
        assert!((1..30).contains(&(passes - piece.tokens.len())), "{passes} for {} tokens", piece.tokens.len());
        assert!(calls.iter().filter(|call| **call == "pass").count() > passes, "it went on during the sound");
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_panic_ends_both() {
        let mut backend = Pretender::new(("make_room", 1, false)).0;
        backend.panics = true;
        let mut tts = with(backend);
        let mut stream = tts.stream(TEXT, None).unwrap();
        let spoken = stream.reading.speaking.next(
            &mut stream.tts.rt,
            &stream.tts.language,
            &stream.tts.ready.as_ref().unwrap().prefix,
        );
        let start = Instant::now();
        let result =
            catch_unwind(AssertUnwindSafe(|| stream.tts.sound(&spoken.unwrap(), &mut stream.reading.speaking)));
        assert_eq!(result.unwrap_err().downcast_ref::<String>().unwrap(), "make_room panics");
        assert!(start.elapsed().as_secs_f32() < 1.0, "{:?}", start.elapsed());
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_text_can_be_dropped_at_any_piece() {
        let mut tts = with(Pretender::new(("", 0, false)).0);
        let expected = all(&mut tts, "Something else.");
        for count in [0, 1, 3] {
            let mut tts = with(Pretender::new(("", 0, false)).0);
            let mut stream = tts.stream(TEXT, None).unwrap();
            for _ in 0..count {
                stream.next().unwrap().unwrap();
            }
            drop(stream);
            assert!(all(&mut tts, "Something else.") == expected, "after {count} pieces");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_cpu_goes_on_in_the_middle_of_a_text() {
        let by_cpu = all(&mut open(), TEXT);
        let by_gpu = all(&mut with(Pretender::new(("", 0, false)).0), TEXT);
        assert!(by_cpu.len() > 2);
        for call in ["spectrogram", "finish_spectrum"] {
            let mut backend = Pretender::new((call, 1, false)).0;
            backend.after = 1;
            let mut tts = with(backend);
            let found = all(&mut tts, TEXT);
            assert_eq!(found.len(), by_cpu.len());
            assert!(found[0] == by_gpu[0] && found[1..] == by_cpu[1..], "{call}");
            assert!(tts.accelerator_failure().unwrap().contains(call) && tts.sound_rt.is_none());
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn without_a_fallback_the_text_ends_with_the_reason() {
        for (call, count) in [("spectrogram", 1), ("finish_spectrum", 1), ("make_room", 2)] {
            let mut backend = Pretender::new((call, count, false)).0;
            backend.after = if call == "make_room" { 0 } else { 1 };
            let after = backend.after;
            let mut tts = with(backend);
            tts.set_cpu_fallback(false);
            let mut stream = tts.stream(TEXT, None).unwrap();
            for _ in 0..after {
                assert_eq!(stream.next_piece().unwrap().unwrap().accelerator, Accelerator::Gpu);
            }
            let error = stream.next_piece().unwrap().err().unwrap();
            assert!(matches!(&error, Error::Accelerator(reason) if reason.contains(call)), "{call}: {error}");
            assert!(stream.next_piece().is_none(), "{call}");
            drop(stream);
            // Broken for good, unless it only lacked memory.
            let next = tts.stream("Hi.", None).map(|mut stream| stream.next_piece().unwrap().is_ok());
            assert_eq!(next.unwrap_or(false), call == "make_room", "{call}");
            // The app decides what comes next.
            tts.set_accelerator(Accelerator::Cpu).unwrap();
            assert!(all(&mut tts, "Hi.").iter().all(|piece| piece.3 == Accelerator::Cpu), "{call}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn given_tokens_sound_like_chosen_ones() {
        let mut tts = open();
        let collect = |mut stream: ChatterboxStream| -> Vec<_> {
            std::iter::from_fn(|| stream.next_piece()).map(|piece| piece.unwrap()).collect()
        };
        let texts: Vec<_> = pieces(&tts.tokenizer, TEXT).into_iter().map(|piece| piece.tokens).collect();
        let chosen = collect(tts.stream(TEXT, None).unwrap());
        // Another seed would choose others.
        tts.seed(1);
        let script = texts.into_iter().zip(chosen.iter().map(|piece| piece.tokens.clone())).collect();
        let given = collect(tts.stream_tokens(script).unwrap());
        assert!(chosen.len() > 1 && chosen.len() == given.len());
        for (chosen, given) in chosen.iter().zip(&given) {
            assert_eq!(chosen.tokens, given.tokens);
            assert_eq!(chosen.speech.samples.len(), given.speech.samples.len());
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn two_steps_are_the_default() {
        assert_eq!(ChatterboxMethod::default(), ChatterboxMethod::Balanced);
        let speak = |mut tts: ChatterboxTts| all(&mut tts, "Hi.");
        assert!(speak(open()) == speak(open().method(ChatterboxMethod::default())));
    }

    /// The model's voice under another name and with half of the prompt.
    fn another(name: &str, file: &str) -> PathBuf {
        let mut voice = Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("original").unwrap();
        voice.name = name.to_owned();
        voice.prompt.truncate(voice.prompt.len() / 2);
        let path = temporary(file);
        voice.write(&path).unwrap();
        path
    }

    fn said(tts: &mut ChatterboxTts, text: &str, voice: &str) -> Vec<Speech> {
        tts.stream(text, Some(voice)).unwrap().collect::<Result<_>>().unwrap()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn an_added_voice_speaks_and_a_new_one_replaces_it() {
        let (mut tts, first) = (open(), another("Me", "added.cbv"));
        tts.add_voice(&first).unwrap();
        std::fs::remove_file(&first).unwrap();
        assert_eq!(tts.voices(), ["original", "Me"]);
        let before = said(&mut tts, "Hi there.", "me");
        // The other way round: a text of the replaced voice ends, one of another voice does not.
        let second = temporary("replaced.cbv");
        let original = tts.voices.voice("original").unwrap();
        Voice { name: "ME".to_owned(), ..original.clone() }.write(&second).unwrap();
        let mut reading = tts.begin(TEXT, Some("Original")).unwrap();
        assert!(reading.next(&mut tts).unwrap().is_ok());
        tts.add_voice(&second).unwrap();
        assert!(reading.next(&mut tts).unwrap().is_ok());
        assert_eq!(tts.voices(), ["original", "ME"]);
        assert!(said(&mut tts, "Hi there.", "me") != before);
        let mut reading = tts.begin(TEXT, Some("me")).unwrap();
        assert!(reading.next(&mut tts).unwrap().is_ok());
        tts.add_voice(&second).unwrap();
        assert!(reading.next(&mut tts).is_none());
        // Refused, and nothing has changed.
        original.write(&second).unwrap();
        assert!(tts.add_voice(&second).unwrap_err().to_string().contains("of its own"));
        std::fs::write(&second, b"KTW1").unwrap();
        assert_eq!(tts.add_voice(&second).unwrap_err().kind(), 3);
        std::fs::remove_file(&second).unwrap();
        assert_eq!(tts.add_voice(&second).unwrap_err().kind(), 2);
        assert_eq!(tts.voices(), ["original", "ME"]);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_file_of_several_voices_is_refused() {
        let (mut tts, path) = (open(), temporary("several.cbv"));
        let voices = ["a", "b"].map(|name| Voice { name: name.to_owned(), ..tts.voices.voice("original").unwrap() });
        Voice::write_all(&voices, &path).unwrap();
        assert!(tts.add_voice(&path).unwrap_err().to_string().contains("2 voices"));
        assert_eq!(tts.voices(), ["original"]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_new_seed_waits_for_the_next_text() {
        let mut tts = open();
        let expected = all(&mut tts, TEXT);
        let mut reading = tts.begin(TEXT, None).unwrap();
        let mut found = Vec::new();
        while let Some(piece) = reading.next(&mut tts) {
            let piece = piece.unwrap();
            found.push((piece.speech, piece.tokens, piece.shares, piece.accelerator));
            tts.seed(7);
        }
        assert!(found == expected);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn added_voices_use_the_original_method() {
        let path = another("Me", "method.cbv");
        let speak = |method: Option<ChatterboxMethod>, voice: &str| {
            let mut tts = open();
            tts.add_voice(&path).unwrap();
            tts.set_method(method);
            said(&mut tts, "Hi there.", voice)
        };
        let (original, balanced) = (Some(ChatterboxMethod::Original), Some(ChatterboxMethod::Balanced));
        assert!(speak(None, "Me") == speak(original, "Me") && speak(None, "Me") != speak(balanced, "Me"));
        assert!(speak(None, "original") == speak(balanced, "original"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_removed_voice_leaves_nothing_in_the_cache() {
        let (folder, path) = (temporary("removed"), another("Me", "removed.cbv"));
        let mut tts = open().cache_folder(&folder);
        let files = || std::fs::read_dir(&folder).unwrap().count();
        tts.add_voice(&path).unwrap();
        tts.prepare("original").unwrap();
        tts.prepare("Me").unwrap();
        assert_eq!(files(), 2);
        let mut reading = tts.begin(TEXT, Some("Me")).unwrap();
        tts.remove_voice("me").unwrap();
        assert!(files() == 1 && reading.next(&mut tts).is_none());
        assert_eq!(tts.voices(), ["original"]);
        assert!(tts.stream("Hi.", Some("Me")).is_err());
        assert!(matches!(tts.remove_voice("me").unwrap_err(), Error::UnknownVoice(_)));
        assert!(tts.remove_voice("Original").is_err());
        tts.stream("Hi.", None).unwrap().next().unwrap().unwrap();
        std::fs::remove_dir_all(folder).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn settings_change_the_next_text() {
        let (mut tts, text) = (open(), "Are you sure you want to delete this file?");
        let usual = said(&mut tts, text, "original");
        let mut calm = ChatterboxSampling::default();
        (calm.temperature, calm.top_k) = (0.5, 1);
        tts.set_sampling(calm).unwrap();
        let first = said(&mut tts, text, "original");
        tts.seed(7);
        assert!(first != usual && said(&mut tts, text, "original")[0].samples.len() == first[0].samples.len());
        calm.temperature = 0.0;
        assert!(tts.set_sampling(calm).is_err());
        (_, tts.seed) = (tts.set_sampling(ChatterboxSampling::default()).unwrap(), 0);
        assert!(said(&mut tts, text, "original") == usual);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_cached_voice_speaks_the_same() {
        let folder = temporary("cache").join("inner");
        let speak = |folder: Option<&Path>| {
            let mut tts = open();
            if let Some(folder) = folder {
                tts = tts.cache_folder(folder);
            }
            tts.set_profiling(true);
            let speech = all(&mut tts, "It is the same voice.");
            let read = tts.stage_times().iter().any(|(stage, _)| *stage == "voice read by the model");
            (speech, read)
        };
        let (expected, read) = speak(None);
        assert!(read && !folder.exists());
        for reads in [true, false, false] {
            let (speech, read) = speak(Some(&folder));
            assert!(speech == expected && read == reads);
        }
        let files: Vec<_> = std::fs::read_dir(&folder).unwrap().map(|file| file.unwrap()).collect();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].metadata().unwrap().len() / 100_000, 74, "the size in the documentation");
        std::fs::remove_dir_all(folder.parent().unwrap()).unwrap();
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_folder_that_cannot_be_written_is_no_error() {
        let file = temporary("not-a-folder");
        std::fs::write(&file, "").unwrap();
        for folder in [file.clone(), file.join("inner"), PathBuf::from("/proc/none")] {
            let mut tts = open().cache_folder(&folder);
            tts.prepare("original").unwrap();
        }
        // Else the voice would lie in whatever folder the app runs in.
        assert_eq!(open().cache_folder("").cache_folder, None);
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_reading_gives_the_same_samples_as_a_stream() {
        let mut tts = open();
        let expected: Vec<_> = tts.stream(TEXT, None).unwrap().map(|speech| speech.unwrap()).collect();
        let mut reading = tts.begin(TEXT, None).unwrap();
        let found: Vec<_> = std::iter::from_fn(|| reading.next(&mut tts)).map(|piece| piece.unwrap().speech).collect();
        assert!(expected.len() > 2 && found == expected);
        assert!(reading.next(&mut tts).is_none());
    }

    #[test]
    fn an_unsupported_cpu_is_an_error() {
        for (fp16, dotprod, named) in [(false, true, "half-precision"), (true, false, "dot product")] {
            // Before it looks for the files, which are not there.
            let error = ChatterboxTts::open_on("none.ktw".as_ref(), "none.cbv".as_ref(), lacking(fp16, dotprod));
            let error = error.unwrap_err();
            assert!(matches!(error, Error::UnsupportedCpu(_)) && error.kind() == 1, "{error}");
            assert!(error.to_string().contains(named), "{error}");
        }
        assert_eq!(lacking(true, true), None);
    }

    /// An engine with the voices `original` and `second`, which are the same but for the prompt.
    fn with_two_voices(name: &str) -> (ChatterboxTts, PathBuf) {
        let mut tts = open();
        let original = tts.voices.voice("original").unwrap();
        let mut second = tts.voices.voice("original").unwrap();
        second.name = "second".to_owned();
        second.prompt.truncate(second.prompt.len() / 2);
        let path = temporary(name);
        Voice::write_all(&[original, second], &path).unwrap();
        tts.voices = Voices::load(&path).unwrap();
        tts.names = tts.voices.names().to_vec();
        (tts, path)
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn what_changes_the_voice_ends_a_reading() {
        let (mut tts, path) = with_two_voices("two-voices.cbv");
        assert_eq!(tts.voices(), ["original", "second"]);
        let short = "Something else.";
        let expected = [Some("original"), Some("second")]
            .map(|voice| tts.stream(short, voice).unwrap().collect::<Result<Vec<_>>>().unwrap());
        assert!(expected[0] != expected[1]);
        type Change = fn(&mut ChatterboxTts);
        let changes: [(&str, Change); 5] = [
            ("voice", |tts| tts.prepare("second").unwrap()),
            ("watermark", |tts| tts.set_watermark(true)),
            ("folder", |tts| tts.set_cache_folder(Path::new(""))),
            ("method", |tts| tts.set_method(Some(ChatterboxMethod::Fast))),
            ("text", |tts| drop(tts.begin("Hi.", Some("second")).unwrap())),
        ];
        for (name, change) in changes {
            let mut reading = tts.begin(TEXT, Some("original")).unwrap();
            assert!(reading.next(&mut tts).unwrap().is_ok());
            change(&mut tts);
            assert!(reading.next(&mut tts).is_none(), "{name}");
            tts.set_method(None);
            for (voice, expected) in ["original", "second"].into_iter().zip(&expected) {
                let found = tts.stream(short, Some(voice)).unwrap().collect::<Result<Vec<_>>>().unwrap();
                assert!(found == *expected, "{name}, then {voice}");
            }
        }
        // What changes nothing lets it go on, and so does another accelerator, with the same voice.
        let mut reading = tts.begin(TEXT, Some("second")).unwrap();
        assert!(reading.next(&mut tts).unwrap().is_ok());
        tts.prepare("Second").unwrap();
        assert!(tts.prepare("nobody").is_err());
        tts.set_accelerator(Accelerator::Cpu).unwrap();
        let second = reading.next(&mut tts).unwrap().unwrap().speech;
        assert!(second == tts.stream(TEXT, Some("second")).unwrap().nth(1).unwrap().unwrap());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn white_space_is_not_spoken() {
        let mut tts = open();
        for text in ["", " ", "\n\t", "\u{a0}"] {
            assert!(tts.stream(text, None).unwrap().next().is_none(), "{text:?}");
        }
        assert!(tts.stream("", Some("nobody")).is_err());
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_watermark_changes_the_sound_only() {
        let speak = |tts: &mut ChatterboxTts| tts.stream(TEXT, None).unwrap().collect::<Result<Vec<_>>>().unwrap();
        let mut tts = open();
        let marked = speak(&mut tts);
        tts.set_watermark(false);
        let plain = speak(&mut tts);
        assert_eq!(marked.len(), plain.len());
        for (marked, plain) in marked.iter().zip(&plain) {
            assert_eq!((marked.words(), marked.samples().len()), (plain.words(), plain.samples().len()));
            let mut expected = plain.samples().to_vec();
            assert!(marked.samples() != expected);
            tts.watermark.mark(&mut tts.rt, &mut expected);
            assert!(marked.samples() == expected);
        }
    }

    /// Nobody may believe that speech is marked when it is not.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_file_without_the_watermark_does_not_open() {
        let mut file = std::fs::read(model("chatterbox_nano.ktw")).unwrap();
        let name = b"perth.0.weight\0";
        let at = file.windows(name.len()).position(|bytes| bytes == name).unwrap();
        file[at] = b'x';
        let path = temporary("unmarked.ktw");
        std::fs::write(&path, file).unwrap();
        let error = ChatterboxTts::open_files(&path, model("chatterbox_nano.cbv")).unwrap_err().to_string();
        std::fs::remove_file(path).unwrap();
        assert!(error.contains("perth.0.weight"), "{error}");
    }

    #[cfg(gpu)]
    #[test]
    #[ignore = "prints times"]
    fn speed_of_a_long_text() {
        let _gpu = crate::accel::tests::alone_on_gpu();
        let text = [TEXT; 5].join(" ");
        let mut tts = open().threads(4).unwrap().accelerator(Accelerator::Gpu).unwrap();
        tts.set_profiling(true);
        for round in 0..4 {
            for one_after_the_other in [true, false] {
                tts.one_after_the_other = one_after_the_other;
                let start = Instant::now();
                let speech = all(&mut tts, &text);
                let time = start.elapsed().as_secs_f64();
                let length: f64 = speech.iter().map(|piece| piece.0.duration().as_secs_f64()).sum();
                let mut stages = std::collections::BTreeMap::new();
                tts.stage_times().iter().for_each(|(stage, ms)| *stages.entry(*stage).or_insert(0.0) += ms / 1000.0);
                let kind = if one_after_the_other { "in turn" } else { "overlapping" };
                println!("round {round}, {kind}: {length:.1} s in {time:.2} s, {:.1} x; {stages:.2?}", length / time);
            }
        }
        assert_eq!(tts.accelerator_failure(), None);
    }

    /// What is heard does not depend on how many pieces are spoken at once, and the pieces follow each other.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_long_text_equals_its_pieces() {
        let mut tts = ChatterboxTts::open(model("chatterbox_nano")).unwrap().threads(4).unwrap();
        let [alone, together] = [1, WIDTH].map(|width| {
            let stream = tts.stream_side_by_side(TEXT, None, width).unwrap();
            stream.collect::<Result<Vec<_>>>().unwrap()
        });
        assert!(alone.len() > 2, "{} pieces", alone.len());
        assert!(alone == together);
        let mut start = 0;
        for speech in &alone {
            assert_eq!(speech.start, start);
            start += speech.samples.len();
            assert!(speech.words.iter().all(|word| word.samples().end <= start));
        }
        let words: Vec<_> = alone.iter().flat_map(|speech| speech.words().iter().map(Word::text)).collect();
        assert_eq!(words, TEXT.split_whitespace().collect::<Vec<_>>());
    }

    /// A piece without an end lasts 40 seconds and needs much memory, which the next pieces do not keep.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_memory_of_a_long_piece_is_given_back() {
        let mut tts = ChatterboxTts::open(model("chatterbox_nano")).unwrap();
        let short = |tts: &mut ChatterboxTts| tts.stream("Hello there.", None).unwrap().next().unwrap().unwrap();
        let first = short(&mut tts);
        let (before, reach) = (tts.rt.scratch.touched_bytes(), tts.sound.networks().decoder.reach());
        let tokens: Vec<_> = (0..1000).map(|i| i * 37 % 6000).collect();
        let piece = &pieces(&tts.tokenizer, "Hi")[0];
        let shares = vec![0.0; tokens.len() * piece.tokens.len()];
        let spoken = Spoken { piece: 0, tokens, shares, endless: true };
        let samples = tts.sound(&spoken, &mut Speaking::new(Vec::new(), 0, 1)).unwrap().0;
        tts.speech("Hi", piece, &spoken, samples, 0).unwrap();
        assert!(tts.rt.scratch.touched_bytes() > 2 * before);
        for _ in 0..2 {
            assert!(short(&mut tts) == first);
        }
        let after = tts.rt.scratch.touched_bytes();
        assert!(after <= before + before / 4, "{} MB before, {} MB after", before >> 20, after >> 20);
        assert!(tts.sound.networks().decoder.reach() == reach, "the tables of the distances are still long");
    }
}
