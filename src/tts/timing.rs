//! When words are heard, from the lengths that the network gave the sounds.
use crate::fe::ChunkWord;
use crate::model::SAMPLES_PER_FRAME;
use crate::speech::Word;
use std::ops::Range;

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
        let source = base + word.source.start..base + word.source.end;
        timed.push(Word::new(word.text.clone(), source, time(starts[start] - before), time(starts[end] + after)));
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
