//! From an app's text to what the model reads, exactly as the original does it, and where each word of it came from.
use super::tokenizer::Tokenizer;
use crate::unicode;
use std::iter;
use std::ops::Range;

/// What is spoken at once.
pub(super) struct Piece {
    pub tokens: Vec<u32>,
    pub words: Vec<PieceWord>,
}

pub(super) struct PieceWord {
    /// Bytes of the app's text.
    pub source: Range<usize>,
    /// Places in the piece's tokens.
    pub tokens: Range<usize>,
}

/// Characters of the longest piece. The trial's speech took up to 0.07 seconds a character in 95% of 180 clips, and the
/// model was made for about 15 seconds.
const LONGEST: usize = 215;

/// No piece has more tokens: a character has up to four bytes, and a byte is a token at worst.
#[cfg(test)]
pub(super) const TEXT_TOKENS: usize = 1024;

/// What the original replaces, in its order.
const REPLACED: [(&str, &str); 9] =
    [("…", ", "), (":", ","), ("—", "-"), ("–", "-"), (" ,", ","), ("“", "\""), ("”", "\""), ("‘", "'"), ("’", "'")];

/// A character of the cleaned text, and where in the app's text it came from. Spaces have no place.
#[derive(Clone, Copy)]
struct Char {
    c: char,
    source: Option<usize>,
}

/// Cuts a text into pieces that the model can speak at once.
pub(super) fn pieces(tokenizer: &Tokenizer, text: &str) -> Vec<Piece> {
    if text.is_empty() {
        let words = Vec::new();
        return vec![Piece { words, ..read(tokenizer, "You need to add some text for me to talk.", 0) }];
    }
    let tags: Vec<_> = tokenizer.tags().map(|(_, text)| text.clone()).collect();
    cuts(text, &tags).into_iter().map(|part| read(tokenizer, &text[part.clone()], part.start)).collect()
}

/// Reads a text that is spoken at once. `offset` is its place in the app's text.
fn read(tokenizer: &Tokenizer, text: &str, offset: usize) -> Piece {
    let chars = cleaned(text);
    let clean: String = chars.iter().map(|char| char.c).collect();
    let tokens = tokenizer.encode(&clean);
    let is_tag = |token: u32| tokenizer.tags().any(|(tag, _)| *tag == token);
    let tags: Vec<_> = tokens.iter().filter(|(token, _)| is_tag(*token)).map(|(_, place)| place.clone()).collect();

    let mut words = Vec::new();
    let mut places = clean.char_indices().map(|(at, _)| at).zip(&chars).peekable();
    while let Some((begin, _)) = places.peek().copied() {
        let apart = |at: usize, char: &Char| char.c == ' ' || tags.iter().any(|tag| tag.contains(&at));
        let word: Vec<_> = iter::from_fn(|| places.next_if(|(at, char)| !apart(*at, char))).collect();
        let Some((last, char)) = word.last() else {
            places.next();
            continue;
        };
        let place = begin..last + char.c.len_utf8();
        let mut sources = word.iter().filter_map(|(_, char)| char.source);
        let Some(first) = sources.next().filter(|_| word.iter().any(|(_, char)| unicode::is_alnum(char.c))) else {
            continue;
        };
        // For the original `Yes ,` is one word, for the app it is `Yes`.
        let end = sources.next_back().unwrap_or(first);
        let end = end + text[end..].chars().next().map_or(0, char::len_utf8);
        let source = &text[first..end];
        let end = first + source.find(unicode::is_space).unwrap_or(source.len());
        let inside = |(token, bytes): &(u32, Range<usize>)| {
            bytes.start < place.end && bytes.end > place.start && !is_tag(*token)
        };
        let from = tokens.iter().position(inside).unwrap_or_default();
        let to = tokens.iter().rposition(inside).map_or(from, |last| last + 1);
        words.push(PieceWord { source: offset + first..offset + end, tokens: from..to });
    }
    Piece { tokens: tokens.into_iter().map(|(token, _)| token).collect(), words }
}

/// What the original's `punc_norm` makes of a text that is not empty.
fn cleaned(text: &str) -> Vec<Char> {
    let mut chars = condensed(text);
    chars.truncate(chars.iter().rposition(|char| char.c != ' ').map_or(0, |last| last + 1));
    if !chars.last().is_some_and(|last| ['.', '!', '?', '-', ','].contains(&last.c)) {
        chars.push(Char { c: '.', source: None });
    }
    chars
}

/// The part of `punc_norm` before it looks at the end.
fn condensed(text: &str) -> Vec<Char> {
    let mut chars: Vec<Char> = Vec::with_capacity(text.len() + 1);
    for (at, c) in text.char_indices() {
        if at == 0 && unicode::is_lower(c) {
            let upper = unicode::upper(c.encode_utf8(&mut [0; 4]));
            chars.extend(upper.chars().map(|c| Char { c, source: Some(0) }));
        } else if !unicode::is_space(c) {
            chars.push(Char { c, source: Some(at) });
        } else if chars.last().is_some_and(|last| last.c != ' ') {
            chars.push(Char { c: ' ', source: None });
        }
    }
    // As `" ".join` has it
    chars.pop_if(|last| last.c == ' ');
    for (old, new) in REPLACED {
        let old: Vec<char> = old.chars().collect();
        let mut replaced = Vec::with_capacity(chars.len() + 1);
        let mut rest = &chars[..];
        while let [first, after @ ..] = rest {
            if rest.len() >= old.len() && rest.iter().zip(&old).all(|(char, old)| char.c == *old) {
                let source = rest[..old.len()].iter().find_map(|char| char.source);
                replaced.extend(new.chars().map(|c| Char { c, source: source.filter(|_| c != ' ') }));
                rest = &rest[old.len()..];
            } else {
                replaced.push(*first);
                rest = after;
            }
        }
        chars = replaced;
    }
    chars
}

/// Cuts a text that is likely to take too long into as few parts as possible, at the ends of sentences. A sentence that
/// is too long by itself is cut at a comma, else at a space, else anywhere but inside a tag. Of several ways the most even
/// one is taken. A short text stays as it is, spaces included.
#[allow(clippy::single_range_in_vec_init)] // one part
fn cuts(text: &str, tags: &[String]) -> Vec<Range<usize>> {
    let chars = condensed(text);
    if cleaned_len(&chars) <= LONGEST {
        return vec![0..text.len()];
    }
    let parts = parts(&chars, &inside_tags(&chars, tags));
    // The best way to cut everything before each part: how many pieces, how uneven, and where the last one starts.
    let mut best = vec![(0, 0, 0)];
    for end in 1..=parts.len() {
        let way = |start: usize| {
            let len = parts[end - 1].end - parts[start].start;
            let fits = len <= LONGEST || start + 1 == end;
            fits.then(|| (best[start].0 + 1, best[start].1 + len * len, start))
        };
        let ways = (0..end).rev().map_while(way);
        best.push(ways.min().unwrap_or((end, usize::MAX, end - 1)));
    }
    let mut pieces = Vec::new();
    let mut end = parts.len();
    while end > 0 {
        let start = best[end].2;
        let sources = || chars[parts[start].start..parts[end - 1].end].iter().filter_map(|char| char.source);
        if let (Some(first), Some(last)) = (sources().next(), sources().next_back()) {
            pieces.push(first..last + text[last..].chars().next().map_or(0, char::len_utf8));
        }
        end = start;
    }
    pieces.reverse();
    pieces
}

/// Without the spaces at the end.
fn cleaned_len(chars: &[Char]) -> usize {
    chars.iter().rposition(|char| char.c != ' ').map_or(0, |last| last + 1)
}

/// Whether there is a tag around the gap before each character.
fn inside_tags(chars: &[Char], tags: &[String]) -> Vec<bool> {
    let mut inside = vec![false; chars.len()];
    for start in (0..chars.len()).filter(|&start| chars[start].c == '[') {
        let is_here = |tag: &&String| {
            let mut found = chars[start..].iter().map(|char| char.c);
            tag.chars().all(|c| found.next() == Some(c))
        };
        if let Some(tag) = tags.iter().find(is_here) {
            inside[start + 1..start + tag.chars().count()].fill(true);
        }
    }
    inside
}

/// Sentences, and parts of those that are too long, without the spaces between them. None is longer than a piece.
fn parts(chars: &[Char], inside_tag: &[bool]) -> Vec<Range<usize>> {
    let mut parts = Vec::new();
    let mut start = 0;
    while let Some(first) = (start..chars.len()).find(|&at| chars[at].c != ' ') {
        start = first;
        let gap = |at: &usize| chars.get(*at).is_none_or(|next| next.c == ' ' && !inside_tag[*at]);
        // What ends later is too long anyway.
        let near = start + 1..=chars.len().min(start + LONGEST);
        let end = near.filter(gap).find(|&at| at == chars.len() || ends_sentence(chars, at));
        let last = |accept: &dyn Fn(usize) -> bool| {
            (start + 1..=start + LONGEST).rev().find(|&at| !inside_tag[at] && accept(at))
        };
        let cut = end.unwrap_or_else(|| {
            let comma = last(&|at| chars[at].c == ' ' && chars[at - 1].c == ',');
            let cut = comma.or_else(|| last(&|at| chars[at].c == ' ')).or_else(|| last(&|_| true));
            cut.unwrap_or(start + LONGEST)
        });
        parts.push(start..start + cleaned_len(&chars[start..cut]));
        start = cut;
    }
    parts
}

/// Whether a sentence ends before the gap at `at`. A short word with a capital and a full stop is taken for an
/// abbreviation, such as `Dr.`: at worst the text is cut somewhere else.
fn ends_sentence(chars: &[Char], at: usize) -> bool {
    let is_quote = |c: char| ['"', '\'', ')'].contains(&c);
    let Some(mark) = (0..at).rev().find(|&i| !is_quote(chars[i].c)) else { return false };
    let next = chars[at..].iter().map(|char| char.c).find(|&c| c != ' ' && !is_quote(c));
    if next.is_some_and(unicode::is_lower) {
        return false;
    }
    match chars[mark].c {
        '!' | '?' => true,
        '.' => {
            let word: Vec<_> =
                chars[..mark].iter().rev().map(|char| char.c).take_while(|&c| unicode::is_alpha(c)).collect();
            !(word.len() <= 3 && word.last().is_some_and(|&first| unicode::is_upper(first)))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chatterbox::tests::model;
    use crate::weights::Weights;

    fn tokenizer() -> Tokenizer {
        Tokenizer::new(&Weights::open(model("chatterbox_nano.ktw")).unwrap()).unwrap()
    }

    /// The texts of the golden file with their tokens.
    fn readings() -> Vec<(String, Vec<u32>)> {
        let golden = Weights::open(model("chatterbox_nano_golden.ktw")).unwrap();
        let lengths = |name| golden.i32(name).unwrap().iter().map(|&n| n as usize).collect::<Vec<_>>();
        let (texts, tokens) = (golden.raw("reading.texts").unwrap(), golden.i32("reading.tokens").unwrap());
        let (mut texts, mut tokens) = (&*texts, &*tokens);
        let sizes = lengths("reading.text_lengths").into_iter().zip(lengths("reading.token_lengths"));
        let reading = |(bytes, count)| {
            let (text, token);
            (text, texts) = texts.split_at(bytes);
            (token, tokens) = tokens.split_at(count);
            (String::from_utf8(text.to_vec()).unwrap(), token.iter().map(|&t| t as u32).collect())
        };
        sizes.map(reading).collect()
    }

    fn sources<'a>(text: &'a str, pieces: &[Piece]) -> Vec<&'a str> {
        pieces.iter().flat_map(|piece| &piece.words).map(|word| &text[word.source.clone()]).collect()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn tokens_match_the_original() {
        let (tokenizer, readings) = (tokenizer(), readings());
        assert!(readings.len() > 15_000);
        for (text, expected) in readings {
            assert_eq!(read(&tokenizer, &text, 0).tokens, expected, "{text:?}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn an_empty_text_speaks_the_originals_sentence() {
        let tokenizer = tokenizer();
        let [piece] = &pieces(&tokenizer, "")[..] else { panic!() };
        assert_eq!(piece.tokens, read(&tokenizer, "You need to add some text for me to talk.", 0).tokens);
        assert!(piece.words.is_empty());
        let [piece] = &pieces(&tokenizer, " \n ")[..] else { panic!() };
        assert_eq!((&*piece.tokens, piece.words.len()), (&[13][..], 0));
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn words_keep_their_place() {
        let tokenizer = tokenizer();
        let text = "“Yes , it’s $5” [laugh] — ok…";
        assert_eq!(sources(text, &pieces(&tokenizer, text)), ["“Yes", "it’s", "$5”", "ok…"]);
        let text = "ßa[laugh]b [clear throat]  c-d 🙂 ½";
        assert_eq!(sources(text, &pieces(&tokenizer, text)), ["ßa", "b", "c-d", "½"]);
    }

    /// The Python version that the word timing was tuned with found the same words and tokens.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn words_match_the_python_version() {
        let (tokenizer, golden) = (tokenizer(), Weights::open(model("chatterbox_nano_golden.ktw")).unwrap());
        for i in 0..30 {
            let text = String::from_utf8(golden.raw(&format!("timing.{i}.string")).unwrap().to_vec()).unwrap();
            let words = read(&tokenizer, &text, 0).words;
            let words = words.iter().flat_map(|w| [w.source.start, w.source.end, w.tokens.start, w.tokens.end]);
            assert!(
                words.map(|n| n as i32).eq(golden.i32(&format!("timing.{i}.words")).unwrap().iter().copied()),
                "{text}"
            );
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn places_are_whole_characters() {
        let tokenizer = tokenizer();
        for (text, _) in readings() {
            for piece in pieces(&tokenizer, &text) {
                let mut end = 0;
                for word in &piece.words {
                    assert!(text.get(word.source.clone()).is_some_and(|word| !word.is_empty()), "{text:?}");
                    assert!(word.source.start >= end, "{text:?}");
                    assert!(word.tokens.start < word.tokens.end && word.tokens.end <= piece.tokens.len(), "{text:?}");
                    end = word.source.end;
                }
            }
        }
    }

    fn lengths(text: &str) -> Vec<usize> {
        let tags = &["[laugh]".to_owned(), "[clear throat]".to_owned()];
        cuts(text, tags).into_iter().map(|part| text[part].chars().count()).collect()
    }

    fn parts<'a>(text: &'a str, tags: &[String]) -> Vec<&'a str> {
        cuts(text, tags).into_iter().map(|part| &text[part]).collect()
    }

    #[test]
    fn short_texts_stay_whole() {
        let text = format!("A{}. B{}.", "a".repeat(105), "b".repeat(105));
        assert_eq!((text.chars().count(), lengths(&text)), (LONGEST, vec![LONGEST]));
        let text = format!("A{}. B{}.", "a".repeat(105), "b".repeat(106));
        assert_eq!(lengths(&text), [107, 108]);
    }

    #[test]
    fn long_texts_are_cut_at_sentences_then_commas_then_spaces() {
        let of = |n: usize| "a".repeat(n);
        // as few as possible, and even
        let text = format!("A{}. B{}. C{}. D{}.", of(98), of(98), of(98), of(98));
        assert_eq!(lengths(&text), [201, 201]);
        let text = format!("A{}. B{}. C{}. D{}.", of(150), of(70), of(70), of(150));
        assert_eq!(lengths(&text), [152, 145, 152]);
        // not after an abbreviation, nor before a small letter; closing quotes stay
        let text = format!("A{} Dr. Who said “no.” Then{}.", of(180), of(180));
        assert_eq!(parts(&text, &[])[1], format!("Then{}.", of(180)));
        // the last comma that fits, then the last space, then anywhere
        let text = format!("A{}, b{}, c{} d.", of(98), of(98), of(98));
        assert_eq!(lengths(&text), [201, 102]);
        let text = format!("A{} b{} c{}.", of(98), of(98), of(98));
        assert_eq!(lengths(&text), [199, 100]);
        assert_eq!(lengths(&of(500)), [215, 215, 70]);
    }

    #[test]
    fn a_text_without_an_end_is_cut_quickly() {
        let start = std::time::Instant::now();
        assert!(cuts(&"word ".repeat(100_000), &[]).len() > 2000);
        assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
    }

    #[test]
    fn a_tag_is_never_cut() {
        let tag = ["[clear throat]".to_owned()];
        for before in 195..225 {
            let text = format!("{}[clear throat]{}", "a".repeat(before), "b".repeat(100));
            assert_eq!(parts(&text, &tag).iter().filter(|part| part.contains(&*tag[0])).count(), 1, "{before}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn pieces_lose_no_word() {
        let (tokenizer, readings) = (tokenizer(), readings());
        for some in readings.chunks(40) {
            let text = some.iter().map(|(text, _)| &**text).collect::<Vec<_>>().join(" ");
            let pieces = pieces(&tokenizer, &text);
            assert!(pieces.iter().all(|piece| !piece.tokens.is_empty() && piece.tokens.len() <= TEXT_TOKENS));
            let whole = read(&tokenizer, &text, 0);
            // A cut without a space makes two words of one: only then may there be more.
            let (parts, whole) = (sources(&text, &pieces), sources(&text, &[whole]));
            if text.split(' ').all(|word| word.chars().count() < 100) {
                assert_eq!(parts, whole);
            } else {
                assert!(parts.len() >= whole.len());
            }
        }
    }
}
