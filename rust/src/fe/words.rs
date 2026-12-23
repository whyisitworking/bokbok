//! Which phonemes belong to which word, and which part of the caller's text a spoken word comes from. This is what
//! captions are made of; the Python front end has nothing like it.
use crate::fe::unicode;
use std::collections::HashMap;
use std::ops::Range;

/// A word as the G2P saw it, up to the next space, and how many of its phonemes the model reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SpokenWord {
    pub text: String,
    /// Phonemes without spaces.
    pub phonemes: usize,
}

/// A word within a chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkWord {
    /// The word as it is spoken, with its punctuation: the "five" and "dollars" of "$5".
    pub text: String,
    /// The bytes of the original text that it stands for. Several words can share them, as those of "$5" do. In text
    /// that was not UTF-8, invalid bytes count as the U+FFFD that replaced them.
    pub source: Range<usize>,
    /// Its tokens, from the first sound to the last: without the punctuation around it.
    pub tokens: Range<usize>,
}

/// Whether a phoneme symbol is punctuation.
fn is_mark(symbol: char) -> bool {
    ";:,.!?—…\"()“”".contains(symbol)
}

/// Finds the words in chunks of phonemes. The chunks have the words' phonemes in order; only the spaces may differ.
/// Words without a sound are left out, and a word that was cut in two is in both chunks.
pub(super) fn words_in_chunks(chunks: &[String], words: &[SpokenWord], input: &[char]) -> Vec<Vec<ChunkWord>> {
    let sources = sources(words, input);
    let mut words = words.iter().zip(sources).filter(|(word, _)| word.phonemes > 0);
    let mut current = words.next();
    let mut left = current.as_ref().map_or(0, |(word, _)| word.phonemes);
    let find = |chunk: &String| {
        let mut found: Vec<ChunkWord> = Vec::new();
        // whether the last word found is the current one
        let mut is_open = false;
        // the start token comes first
        for (token, symbol) in (1..).zip(chunk.chars()) {
            if symbol == ' ' {
                continue;
            }
            let Some((word, source)) = &current else {
                debug_assert!(false, "more phonemes in the chunks than in the words");
                break;
            };
            if !is_mark(symbol) {
                match found.last_mut().filter(|_| is_open) {
                    Some(open) => open.tokens.end = token + 1,
                    None => found.push(ChunkWord {
                        text: word.text.clone(),
                        source: source.clone(),
                        tokens: token..token + 1,
                    }),
                }
                is_open = true;
            }
            left -= 1;
            if left == 0 {
                current = words.next();
                left = current.as_ref().map_or(0, |(word, _)| word.phonemes);
                is_open = false;
            }
        }
        found
    };
    let found = chunks.iter().map(find).collect();
    debug_assert!(current.is_none(), "more phonemes in the words than in the chunks");
    found
}

/// What identifies a word whatever its case and punctuation, or `None` for one without letters and digits.
fn key(word: impl Iterator<Item = char>) -> Option<String> {
    let key: String = word.filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect();
    (!key.is_empty()).then_some(key)
}

/// The bytes of `input` that every spoken word comes from. Words that are the same in both are matched up (as many as
/// possible, in order); what was spoken between two of them comes from whatever was written between them.
fn sources(spoken: &[SpokenWord], input: &[char]) -> Vec<Range<usize>> {
    let written = written_words(input);
    let mut ids = HashMap::new();
    let mut id = |key: Option<String>| {
        let new = ids.len() as u32 + 1;
        key.map(|key| *ids.entry(key).or_insert(new))
    };
    let written_ids: Vec<Option<u32>> = written.iter().map(|(key, _)| id(key.clone())).collect();
    let spoken_ids: Vec<Option<u32>> = spoken.iter().map(|word| id(key(word.text.chars()))).collect();

    let mut sources: Vec<Range<usize>> = Vec::with_capacity(spoken.len());
    let mut last = 0; // the first written word that is not used up
    let mut matches = common_words(&spoken_ids, &written_ids);
    matches.push((spoken.len(), written.len()));
    for (at, match_in_written) in matches {
        let between = &written[last..match_in_written];
        let source = match (between, sources.last()) {
            ([(_, first), ..], _) => first.start..between[between.len() - 1].1.end,
            // nothing is written there: it must be part of a neighbour
            ([], Some(previous)) => previous.clone(),
            ([], None) => written.first().map_or(0..0, |(_, range)| range.clone()),
        };
        sources.resize(at, source);
        if let Some((_, range)) = written.get(match_in_written) {
            sources.push(range.clone());
        }
        last = match_in_written + 1;
    }
    sources
}

/// The words between spaces, with their bytes.
fn written_words(input: &[char]) -> Vec<(Option<String>, Range<usize>)> {
    let mut byte = 0;
    let mut words = Vec::new();
    for word in input.split_inclusive(|&c| unicode::is_space(c)) {
        let start = byte;
        byte += word.iter().map(|c| c.len_utf8()).sum::<usize>();
        let word = match word {
            [word @ .., last] if unicode::is_space(*last) => word,
            word => word,
        };
        if !word.is_empty() {
            let end = start + word.iter().map(|c| c.len_utf8()).sum::<usize>();
            words.push((key(word.iter().copied()), start..end));
        }
    }
    words
}

/// The index pairs of a longest common subsequence. Takes time and bits by the product of the lengths, which the
/// front end's limit on its text keeps to a few megabytes.
fn common_words(a: &[Option<u32>], b: &[Option<u32>]) -> Vec<(usize, usize)> {
    let is_same = |i: usize, j: usize| a[i].is_some() && a[i] == b[j];
    let width = b.len();
    // Whether it is at least as good to skip a[i] as to skip b[j].
    let mut skip_a = vec![0u64; (a.len() * width).div_ceil(64)];
    // The best lengths for a[i..] and b[j..], for all j of one row at a time.
    let mut below = vec![0u16; width + 1];
    let mut row = vec![0u16; width + 1];
    for i in (0..a.len()).rev() {
        for j in (0..width).rev() {
            if below[j] >= row[j + 1] {
                let bit = i * width + j;
                skip_a[bit / 64] |= 1 << (bit % 64);
            }
            row[j] = if is_same(i, j) { below[j + 1] + 1 } else { below[j].max(row[j + 1]) };
        }
        std::mem::swap(&mut row, &mut below);
    }
    let (mut i, mut j) = (0, 0);
    let mut pairs = Vec::new();
    while i < a.len() && j < width {
        let bit = i * width + j;
        if is_same(i, j) {
            pairs.push((i, j));
            (i, j) = (i + 1, j + 1);
        } else if skip_a[bit / 64] >> (bit % 64) & 1 == 1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spoken(text: &str) -> Vec<SpokenWord> {
        text.split(' ').map(|word| SpokenWord { text: word.to_string(), phonemes: word.len() }).collect()
    }

    #[test]
    fn spoken_words_are_traced_to_what_was_written() {
        for (written, said, expected) in [
            ("Hello,  world!", "Hello, world!", "Hello,|world!"),
            ("He paid $5 for it", "He paid five dollars for it", "He|paid|$5|$5|for|it"),
            ("É 3 4\ttea", "é three four tea", "É|3 4|3 4|tea"),
            ("the $5, the cat", "the five dollars, the cat", "the|$5,|$5,|the|cat"),
            ("salt & a — b", "salt and a b", "salt|&|a|b"),
            ("wow", "oh wow oh", "wow|wow|wow"),
        ] {
            let input: Vec<char> = written.chars().collect();
            let found: Vec<&str> = sources(&spoken(said), &input).into_iter().map(|range| &written[range]).collect();
            assert_eq!(found.join("|"), expected);
        }
        assert_eq!(sources(&spoken("a b"), &[]), [0..0, 0..0]);
        assert!(sources(&[], &['a']).is_empty());
    }

    #[test]
    fn words_are_found_across_chunks_whatever_the_spaces() {
        let word = |text: &str, phonemes| SpokenWord { text: text.to_string(), phonemes };
        let words = [word("“Hi,", 4), word("-", 0), word("you", 2), word("…", 1), word("longest", 4)];
        let input: Vec<char> = "“Hi, - you … longest".chars().collect();
        let chunks = ["“hI, ju ".to_string(), " …lo".to_string(), "ŋɡ".to_string()];
        let found = words_in_chunks(&chunks, &words, &input);
        let brief = |words: &[ChunkWord]| -> Vec<(String, Range<usize>)> {
            words.iter().map(|word| (word.text.clone(), word.tokens.clone())).collect()
        };
        assert_eq!(brief(&found[0]), [("“Hi,".to_string(), 2..4), ("you".to_string(), 6..8)]);
        assert_eq!(brief(&found[1]), [("longest".to_string(), 3..5)]);
        assert_eq!(brief(&found[2]), [("longest".to_string(), 1..3)]);
    }
}
