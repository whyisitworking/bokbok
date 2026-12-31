//! Cuts phonemes into chunks that the model can read.
//!
//! Derived from KittenTTS kittentts2_tiny/frontend (Copyright KittenML, Apache-2.0): `_wrap`; and from
//! kokoro/pipeline.py (Copyright hexgrad, Apache-2.0): `en_tokenize`, `waterfall_last` and `tokens_to_ps`. Changed:
//! ported to Rust. See THIRD_PARTY_NOTICES.md.
use super::misaki::SpokenToken;
use super::symbols::{SymbolTable, START_TOKEN};
use super::unicode::{self, trim_str};
use super::words::ChunkWord;

/// The most phonemes that Kokoro's network takes.
const MAX_KOKORO_PHONEMES: usize = 510;

/// One chunk to speak.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Piece {
    pub tokens: Vec<i32>,
    pub words: Vec<ChunkWord>,
    /// Whether it begins, and ends, where [`Piece::split`] cut a sentence in two.
    pub is_cut: [bool; 2],
}

impl Piece {
    /// Splits a chunk in two, without the space between them. In its middle third, the end of a sentence is best, then
    /// that of a clause; else it is the space nearest to the middle, if there is one. `None` if it is too short to.
    pub fn split(&self, symbols: &SymbolTable, end: &[i32]) -> Option<[Piece; 2]> {
        let phonemes = self.tokens.strip_prefix(&[START_TOKEN])?.strip_suffix(end)?;
        let middle = phonemes.len() / 2;
        let rank = |cut: usize| {
            let last = phonemes[..cut].iter().rfind(|&&token| !symbols.is_any(token, "\"”)"));
            match last {
                Some(&last) if cut.abs_diff(middle) <= phonemes.len() / 6 => {
                    if symbols.is_any(last, ".!?…") {
                        0
                    } else if symbols.is_any(last, ",;:—") {
                        1
                    } else {
                        2
                    }
                }
                _ => 2,
            }
        };
        let spaces = (1..phonemes.len().saturating_sub(1)).filter(|&i| symbols.is_any(phonemes[i], " "));
        let space = spaces.min_by_key(|&i| (rank(i), i.abs_diff(middle)));
        let (first, second) = phonemes.split_at(space.unwrap_or(middle));
        // Like other chunks, the new one does not begin with the space.
        let second = &second[usize::from(space.is_some())..];
        let cut = phonemes.len() - second.len();
        let is_cut = space.is_none_or(|space| rank(space) > 0);
        let [starts_cut, ends_cut] = self.is_cut;
        let chunk = |phonemes: &[i32], offset: usize, is_cut: [bool; 2]| {
            let own = 1 + offset..1 + offset + phonemes.len();
            let words = self.words.iter().filter_map(|word| {
                let tokens = word.tokens.start.max(own.start)..word.tokens.end.min(own.end);
                let tokens = (!tokens.is_empty()).then(|| tokens.start - offset..tokens.end - offset)?;
                Some(ChunkWord { tokens, ..word.clone() })
            });
            Piece { words: words.collect(), tokens: [&[START_TOKEN], phonemes, end].concat(), is_cut }
        };
        (!first.is_empty()).then(|| [chunk(first, 0, [starts_cut, is_cut]), chunk(second, cut, [is_cut, ends_cut])])
    }
}

/// Cuts phonemes into pieces of at most `max_phonemes`, at spaces where possible (`_wrap`).
pub fn wrap(phonemes: &str, max_phonemes: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut rest = phonemes;
    while let Some((limit, _)) = rest.char_indices().nth(max_phonemes) {
        let cut = rest[..limit].rfind(' ').filter(|&cut| cut > 0).unwrap_or(limit);
        pieces.push(&rest[..cut]);
        rest = trim_str(&rest[cut..]);
    }
    if !rest.is_empty() {
        pieces.push(rest);
    }
    pieces
}

/// A chunk for Kokoro.
#[derive(Debug, PartialEq, Eq)]
pub struct Packed {
    pub phonemes: String,
    /// Whether this is only the end of a word that did not fit, too short to be more than a noise by itself.
    pub is_remnant: bool,
}

/// Cuts the pieces of a line into chunks for Kokoro (`en_tokenize`), after a sentence or a pause where possible.
///
/// A chunk still comes out longer if a single word is, or by a symbol, as spaces are miscounted. The Python leaves out
/// what is beyond the 510 that the network takes. Here only a remnant of a symbol or two is to be left out.
pub fn pack(tokens: &[SpokenToken], max_phonemes: usize) -> Vec<Packed> {
    let mut chunks = Vec::new();
    // the chunk being filled, and its length as the Python counts it: without the space at its end after a cut
    let (mut start, mut count) = (0, 0);
    for (i, SpokenToken { phonemes, space_after }) in tokens.iter().enumerate() {
        let len = phonemes.trim_end_matches(unicode::is_space).chars().count();
        let mut space = usize::from(*space_after);
        if count + len > max_phonemes {
            let cut = start + cut_after_pause(&tokens[start..i], count + len, max_phonemes);
            chunks.push(joined(&tokens[start..cut]));
            start = cut;
            count = joined(&tokens[start..i]).chars().count();
            if start == i && len == 0 {
                space = 0;
            }
        }
        count += phonemes.chars().count() + space;
    }
    chunks.push(joined(&tokens[start..]));
    let mut packed = Vec::new();
    for chunk in chunks {
        let phonemes: Vec<char> = chunk.chars().collect();
        for (i, part) in phonemes.chunks(MAX_KOKORO_PHONEMES).enumerate() {
            packed.push(Packed { phonemes: part.iter().collect(), is_remnant: i > 0 && part.len() <= 2 });
        }
    }
    packed
}

/// How many of the pieces to put into a chunk when the next one would make it `next_count` long (`waterfall_last`).
fn cut_after_pause(tokens: &[SpokenToken], next_count: usize, max_phonemes: usize) -> usize {
    let is_any = |token: &SpokenToken, marks: &str| {
        let mut symbols = token.phonemes.chars();
        matches!((symbols.next(), symbols.next()), (Some(symbol), None) if marks.contains(symbol))
    };
    for marks in ["!.?…", ":;", ",—"] {
        let Some(last) = tokens.iter().rposition(|token| is_any(token, marks)) else { continue };
        let is_closed_after = tokens.get(last + 1).is_some_and(|token| is_any(token, ")”"));
        let cut = last + 1 + usize::from(is_closed_after);
        if next_count - joined(&tokens[..cut]).chars().count() <= max_phonemes {
            return cut;
        }
    }
    tokens.len()
}

/// `tokens_to_ps`
fn joined(tokens: &[SpokenToken]) -> String {
    let all: String = tokens
        .iter()
        .flat_map(|SpokenToken { phonemes, space_after }| [phonemes.as_str(), if *space_after { " " } else { "" }])
        .collect();
    trim_str(&all).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapping_prefers_spaces() {
        let long = format!("{} {}", "a".repeat(300), "b".repeat(400));
        let lengths: Vec<usize> = wrap(&long, 350).into_iter().map(str::len).collect();
        assert_eq!(lengths, [300, 350, 50]);
    }

    #[test]
    fn chunks_for_kokoro_end_after_a_pause() {
        let mark = |mark: &str| SpokenToken { phonemes: mark.to_string(), space_after: true };
        let word = |len: usize| mark(&"a".repeat(len));
        let pack = |tokens: &[SpokenToken]| pack(tokens, 510);
        let lens = |tokens: &[SpokenToken]| pack(tokens).iter().map(|chunk| chunk.phonemes.len()).collect::<Vec<_>>();
        assert_eq!(lens(&[word(300), mark(","), word(50), mark("."), word(100), word(100)]), [355, 201]);
        // after the comma, since too much would be left after the full stop
        assert_eq!(lens(&[word(30), mark("."), word(440), mark(","), word(150)]), [475, 150]);
        assert_eq!(lens(&[word(300), word(200), word(100)]), [501, 100]);
        assert_eq!(lens(&[word(1100)]), [510, 510, 80]);
        let is_remnant = |tokens: &[SpokenToken]| pack(tokens).last().is_some_and(|chunk| chunk.is_remnant);
        // Kept to fewer phonemes, nothing is lost up to 510.
        let short = super::pack(
            &[SpokenToken { phonemes: "a".repeat(175) + " ", space_after: false }, word(175), mark("!")],
            350,
        );
        assert_eq!(short.iter().map(|chunk| chunk.phonemes.len()).sum::<usize>(), 352);
        assert_eq!(super::pack(&[word(351)], 350), [Packed { phonemes: "a".repeat(351), is_remnant: false }]);
        assert!(is_remnant(&[word(512)]) && !is_remnant(&[word(513)]) && !is_remnant(&[word(510), word(1)]));
        assert!(pack(&[mark("")]).is_empty() && pack(&[]).is_empty());
    }

    #[test]
    fn long_chunks_split_near_the_middle() {
        let Some(weights) = crate::fe::test_data() else { return };
        let symbols = SymbolTable::load(&weights).unwrap();
        let end = &[10, 0];
        // One word per run of letters, named after its place in the whole.
        let piece = |text: &str| {
            let word = |(at, letters): (usize, &str)| ChunkWord {
                text: String::new(),
                source: 0..0,
                tokens: 1 + at..1 + at + letters.len(),
            };
            let words = text.split(' ').map(|word| (word.as_ptr() as usize - text.as_ptr() as usize, word));
            let words = words.filter(|(_, letters)| !letters.is_empty()).map(word).collect();
            Piece { tokens: symbols.tokens(text, end), words, is_cut: [false; 2] }
        };
        let split = |text| piece(text).split(&symbols, end);
        let expected = |[first, second]: [&str; 2]| {
            let is_cut = !first.ends_with('.');
            let first = Piece { is_cut: [false, is_cut], ..piece(first) };
            Some([first, Piece { is_cut: [is_cut, false], ..piece(second) }])
        };
        assert_eq!(split("a bit of it"), expected(["a bit", "of it"]));
        assert_eq!(split("a, bit it. of a bit"), expected(["a, bit it.", "of a bit"]));
        assert_eq!(split("a bit of, it a bit"), expected(["a bit of,", "it a bit"]));
        assert_eq!(split("a. bit of it a bit"), expected(["a. bit of", "it a bit"]));
        assert_eq!(split("abcd "), expected(["ab", "cd "]));
        assert_eq!(split("abcd"), expected(["ab", "cd"]));
        assert_eq!(split("a"), None);
        assert_eq!(split(""), None);
    }
}
