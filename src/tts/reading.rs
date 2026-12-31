//! Works through an utterance, one piece at a time.
use super::timing::timed;
use super::{BokbokTts, Utterance, SPEEDS};
use crate::accel::Accelerator;
use crate::audio::{self, SAMPLE_RATE};
use crate::error::{Error, Result};
use crate::fe::{first_section, Piece};
use crate::model::{Family, Prosody};
use crate::speech::Speech;
use crate::synthesizer::{Audio, Chunk};
use crate::voices::{Voice, Voices};
use std::collections::VecDeque;
use std::iter::FusedIterator;

/// Silence between trimmed pieces, as in the KittenTTS Python package: 0.15 s.
const PAUSE: usize = SAMPLE_RATE * 15 / 100;

/// The pieces of an utterance, each spoken when asked for. Made by [`BokbokTts::stream`].
///
/// Ends after the last piece or the first error.
#[derive(Debug)]
#[must_use = "a stream speaks only as it is iterated over"]
pub struct Stream<'a> {
    pub(super) tts: &'a mut BokbokTts,
    pub(super) reading: Reading,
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
            let result = ready.and_then(|ready| {
                tts.synthesizer.synthesize_ahead(chunk(&piece.tokens), ready, next, speed, |audio| audio)
            });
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
