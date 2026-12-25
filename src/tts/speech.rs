//! What an engine returns: sound, and when its words are heard.
use crate::audio::{self, SAMPLE_RATE};
use crate::error::{Error, Result};
use crate::fe::ChunkWord;
use crate::model::SAMPLES_PER_FRAME;
use std::ops::Range;
use std::path::Path;
use std::time::Duration;

/// Speech, ready to play: 24 kHz ([`SAMPLE_RATE`]), mono, in [-1, 1].
#[derive(Clone, Default, PartialEq)]
pub struct Speech {
    pub(super) samples: Vec<f32>,
    /// Samples of the utterance before this.
    pub(super) start: usize,
    pub(super) words: Vec<Word>,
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

    /// The bytes of the [`Utterance`](super::Utterance)'s text that the word stands for. Words that were written as one, like those of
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
pub(super) fn timed(
    words: Vec<ChunkWord>,
    durations: &[i32],
    base: usize,
    offset: i64,
    limits: Range<usize>,
) -> Vec<Word> {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
