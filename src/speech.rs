//! What an engine returns: sound, and when its words are heard.
use crate::audio::{self, SAMPLE_RATE};
use crate::error::{Error, Result};
use std::ops::Range;
use std::path::Path;
use std::time::Duration;

/// Speech, ready to play: 24 kHz ([`SAMPLE_RATE`]), mono, in [-1, 1].
#[derive(Clone, Default, PartialEq)]
pub struct Speech {
    pub(crate) samples: Vec<f32>,
    /// Samples of the utterance before this.
    pub(crate) start: usize,
    pub(crate) words: Vec<Word>,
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
    /// `start` and `end` in samples of the utterance.
    pub(crate) fn new(text: String, source: Range<usize>, start: usize, end: usize) -> Self {
        Self { text, source, start, end }
    }

    /// The word as it is spoken, with its punctuation: "$5" makes the words "five" and "dollars".
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The bytes of the [`Utterance`](crate::Utterance)'s text that the word stands for. Words that were written
    /// as one, like those of "$5", all have the same, and so do all words of a longer stretch that is spelled out, like "3 + 4 = 7".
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
