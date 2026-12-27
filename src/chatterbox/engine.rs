//! The way in: text, a voice and a seed become speech, piece by piece.
use super::decoder::{Decoder, Method};
use super::language::{Language, Prefix};
use super::sampling::Random;
use super::sound::{Networks, Sound};
use super::speaking::{Speaking, Spoken};
use super::text::{pieces, Piece};
use super::timing::times;
use super::tokenizer::Tokenizer;
use super::vocoder::Vocoder;
use super::voice::{Voice, Voices};
use crate::accel::Accelerator;
use crate::audio::SAMPLE_RATE;
use crate::error::{Error, Result};
use crate::pool::ThreadPool;
use crate::runtime::Runtime;
use crate::speech::{Speech, Word};
use crate::weights::Weights;
use std::path::{Path, PathBuf};

/// Pieces that the language model speaks side by side, after the first.
const WIDTH: usize = 4;
const THREADS: usize = 2;
/// The speech token for silence. The original adds three to every piece, which the sound part looks ahead to.
const SILENCE: [u32; 3] = [4299; 3];

/// How [`ChatterboxTts`] makes sound from what the language model says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatterboxMethod {
    /// One step from noise to the spectrogram, with the voice's clip computed beforehand.
    #[default]
    Fast,
    /// Two steps, as the original.
    Original,
}

/// Chatterbox Nano, with voices made from recordings.
///
/// The same text, voice and seed give the same speech every time.
pub struct ChatterboxTts {
    rt: Runtime,
    tokenizer: Tokenizer,
    language: Language,
    sound: Sound,
    voices: Voices,
    /// The file of the weights, to blame it.
    weights: PathBuf,
    method: Method,
    seed: u64,
    ready: Option<Ready>,
}

/// A voice with what is computed from it once.
struct Ready {
    voice: Voice,
    prefix: Prefix,
}

impl std::fmt::Debug for ChatterboxTts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatterboxTts").field("weights", &self.weights).finish_non_exhaustive()
    }
}

impl ChatterboxTts {
    /// Opens the model of this name: for `models/chatterbox_nano`, the files `chatterbox_nano.ktw` and
    /// `chatterbox_nano.cbv` in `models`. They must not change while the engine exists.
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
        let (path, voices_path) = (weights.as_ref().to_owned(), voices.as_ref());
        let weights = Weights::open(&path)?;
        let voices = Voices::load(voices_path)?;
        if voices.names().is_empty() {
            return Err(Error::new("the file has no voices").in_file(voices_path));
        }
        let parts = || {
            let (tokenizer, language) = (Tokenizer::new(&weights)?, Language::new(&weights)?);
            Ok::<_, Error>((tokenizer, language, Decoder::new(&weights)?, Vocoder::new(&weights)?))
        };
        let (tokenizer, language, decoder, vocoder) = parts().map_err(|e| e.in_file(&path))?;
        let sound = Sound::new(Networks { decoder, vocoder });
        let rt = Runtime::new(THREADS)?;
        let (method, seed) = (Method::Fast, 0);
        Ok(Self { rt, tokenizer, language, sound, voices, weights: path, method, seed, ready: None })
    }

    /// How many threads to compute with, counting the caller's. The default is 2.
    pub fn threads(mut self, threads: usize) -> Result<Self> {
        self.rt.pool = ThreadPool::new(threads)?;
        Ok(self)
    }

    /// The default is [`ChatterboxMethod::Fast`].
    pub fn method(mut self, method: ChatterboxMethod) -> Self {
        self.method = match method {
            ChatterboxMethod::Fast => Method::Fast,
            ChatterboxMethod::Original => Method::Original,
        };
        self
    }

    /// Computes the sound part on `accelerator`. What it cannot do, the CPU does:
    /// [`accelerator_failure`](Self::accelerator_failure) then says why. The default is [`Accelerator::Cpu`].
    pub fn accelerator(mut self, accelerator: Accelerator) -> Self {
        self.sound.open(&mut self.rt, accelerator);
        self
    }

    /// What computes the sound part now.
    pub fn accelerator_in_use(&self) -> Accelerator {
        self.sound.accelerator()
    }

    /// Why the CPU has to do what an accelerator was asked to do, if it has to.
    pub fn accelerator_failure(&self) -> Option<&str> {
        self.sound.failure()
    }

    /// Seeds the choices of the model. Another seed is another way to say the same. The default is 0.
    pub fn seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// The names of the voices, in alphabetical order. The first is the default.
    pub fn voices(&self) -> &[String] {
        self.voices.names()
    }

    /// Computes what all speech of a voice has in common, which [`stream`](Self::stream) otherwise does first. One
    /// voice is kept ready.
    pub fn prepare(&mut self, voice: &str) -> Result<()> {
        if self.ready.as_ref().is_none_or(|ready| !ready.voice.name.eq_ignore_ascii_case(voice)) {
            let voice = self.voices.voice(voice)?;
            // The memory of the old one first.
            self.ready = None;
            self.sound.forget();
            let prefix = self.language.prefix(&mut self.rt, &voice);
            self.ready = Some(Ready { voice, prefix });
        }
        if let Some(ready) = &self.ready {
            self.sound.prepare(&mut self.rt, &ready.voice, self.method);
        }
        Ok(())
    }

    /// Speaks a text piece by piece, with the first voice if none is named. Every step of the iterator computes. Played
    /// one after another, the pieces are the whole.
    pub fn stream<'a>(&'a mut self, text: &str, voice: Option<&str>) -> Result<ChatterboxStream<'a>> {
        self.stream_side_by_side(text, voice, WIDTH)
    }

    fn stream_side_by_side(&mut self, text: &str, voice: Option<&str>, width: usize) -> Result<ChatterboxStream<'_>> {
        self.rt.start_profile();
        let voice = voice.unwrap_or(&self.voices.names()[0]).to_owned();
        self.prepare(&voice)?;
        self.rt.stage_done("voice");
        let speaking = Speaking::new(pieces(&self.tokenizer, text), self.seed, width);
        Ok(ChatterboxStream { tts: self, speaking, text: text.to_owned(), start: 0 })
    }

    /// Measures the stages from the next text on.
    #[doc(hidden)]
    pub fn set_profiling(&mut self, profiling: bool) {
        self.rt.set_profiling(profiling);
    }

    /// Milliseconds of every stage since the text began.
    #[doc(hidden)]
    pub fn stage_times(&self) -> &[(&'static str, f64)] {
        self.rt.stage_times()
    }

    /// The most working memory that was in use at once, in bytes.
    #[doc(hidden)]
    pub fn peak_bytes(&self) -> usize {
        self.rt.scratch.peak_bytes()
    }

    /// Bytes that the accelerator holds.
    #[doc(hidden)]
    pub fn accelerator_bytes(&self) -> usize {
        self.sound.accelerator_bytes()
    }

    /// The sound of a piece with its words, and what computed it. `start` is in samples of the utterance.
    fn speech(&mut self, text: &str, piece: &Piece, spoken: &Spoken, start: usize) -> Result<(Speech, Accelerator)> {
        let ready = self.ready.as_ref().expect("a stream begins with a voice");
        let tokens = [&spoken.tokens[..], &SILENCE].concat();
        // Apart from the numbers that chose the tokens.
        let random = Random::new(!self.seed, spoken.piece as u64);
        let rt = &mut self.rt;
        let (samples, accelerator) = self.sound.run(rt, &ready.voice, &tokens, self.method, random);
        rt.scratch.end_round();
        if !samples.iter().all(|x| x.is_finite()) {
            return Err(Error::new("the model made a sound that is not finite").in_file(&self.weights));
        }
        let times = times(&spoken.shares, piece.tokens.len(), &piece.words, &samples);
        let place = |seconds: f64| start + ((seconds * SAMPLE_RATE as f64).round() as usize).min(samples.len());
        let words = piece.words.iter().zip(times).map(|(word, (from, to))| {
            Word::new(text[word.source.clone()].to_owned(), word.source.clone(), place(from), place(to))
        });
        let words = words.collect();
        rt.stage_done("words");
        Ok((Speech { samples, start, words }, accelerator))
    }
}

/// The pieces of a text, from [`ChatterboxTts::stream`].
pub struct ChatterboxStream<'a> {
    tts: &'a mut ChatterboxTts,
    speaking: Speaking,
    text: String,
    /// Samples before the next piece.
    start: usize,
}

impl std::fmt::Debug for ChatterboxStream<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatterboxStream").field("text", &self.text).finish_non_exhaustive()
    }
}

/// A piece of speech and what the model said for it, to judge both.
#[doc(hidden)]
#[derive(Debug)]
pub struct ChatterboxPiece {
    pub speech: Speech,
    pub tokens: Vec<u32>,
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
        let Self { tts, speaking, text, start } = self;
        let prefix = &tts.ready.as_ref()?.prefix;
        let spoken = speaking.next(&mut tts.rt, &tts.language, prefix)?;
        tts.rt.stage_done("language");
        let speech = tts.speech(text, &speaking.pieces()[spoken.piece], &spoken, *start);
        let piece = speech.map(|(speech, accelerator)| {
            *start += speech.samples.len();
            let Spoken { tokens, shares, endless, .. } = spoken;
            ChatterboxPiece { speech, tokens, shares, endless, accelerator }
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
    use super::super::tests::model;
    use super::*;

    /// What is heard does not depend on how many pieces are spoken at once, and the pieces follow each other.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_long_text_equals_its_pieces() {
        let text = "The rain had stopped by noon. Nobody in the village had expected that, least of all the old \
            fisherman. He put down his cup, looked at the sky for a long time, and smiled. Then he went to get his boat. \
            It took him an hour to reach the harbour, and by then half of the village was already there, waiting for \
            him. What would he say to them? He did not know. He had never been good with words, and today was no \
            different. So he said nothing at all, and they understood him perfectly well.";
        let mut tts = ChatterboxTts::open(model("chatterbox_nano")).unwrap().threads(4).unwrap();
        let [alone, together] = [1, WIDTH].map(|width| {
            let stream = tts.stream_side_by_side(text, None, width).unwrap();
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
        assert_eq!(words, text.split_whitespace().collect::<Vec<_>>());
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
        tts.speech("Hi", piece, &Spoken { piece: 0, tokens, shares, endless: true }, 0).unwrap();
        assert!(tts.rt.scratch.touched_bytes() > 2 * before);
        for _ in 0..2 {
            assert!(short(&mut tts) == first);
        }
        let after = tts.rt.scratch.touched_bytes();
        assert!(after <= before + before / 4, "{} MB before, {} MB after", before >> 20, after >> 20);
        assert!(tts.sound.networks().decoder.reach() == reach, "the tables of the distances are still long");
    }
}
