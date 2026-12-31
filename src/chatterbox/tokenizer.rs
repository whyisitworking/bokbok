//! GPT-2's tokenizer, as the original uses it: text to numbers by merging pairs of bytes.
use super::letters::{LETTERS, NUMBERS};
use crate::check;
use crate::error::{Error, Result};
use crate::weights::Weights;
use std::collections::HashMap;
use std::ops::Range;

pub(super) struct Tokenizer {
    /// The token of each byte.
    bytes: [u32; 256],
    /// What a pair of tokens becomes, with the pair's rank: the lowest is merged first.
    merges: HashMap<(u32, u32), Merge>,
    /// Tokens with a text of their own, such as `[laugh]`.
    added: Vec<(u32, String)>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Merge {
    rank: u32,
    token: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}

impl Class {
    fn of(c: char) -> Self {
        let within = |ranges: &[(u32, u32)]| {
            let next = ranges.partition_point(|&(first, _)| first <= c as u32);
            next > 0 && c as u32 <= ranges[next - 1].1
        };
        match c {
            _ if within(&LETTERS) => Self::Letter,
            _ if within(&NUMBERS) => Self::Number,
            _ if c.is_whitespace() => Self::Space,
            _ => Self::Other,
        }
    }
}

impl Tokenizer {
    pub fn new(weights: &Weights) -> Result<Self> {
        let token = |n: i32| {
            let known = |n: &u32| *n < super::language::TEXTS as u32;
            u32::try_from(n).ok().filter(known).ok_or_else(|| Error::new(format!("text token {n} does not exist")))
        };
        let bytes = weights.i32("tokenizer.bytes")?.iter().map(|&n| token(n)).collect::<Result<Vec<_>>>()?;
        let merges = weights.i32("tokenizer.merges")?;
        check!(merges.len().is_multiple_of(3), "tokenizer.merges has {} numbers", merges.len());
        let merge = |(rank, [left, right, merged]): (usize, &[i32; 3])| {
            Ok(((token(*left)?, token(*right)?), Merge { rank: rank as u32, token: token(*merged)? }))
        };
        let added = String::from_utf8_lossy(&weights.raw("tokenizer.added")?).into_owned();
        let line = |line: &str| {
            let (number, text) = line.split_once(' ').filter(|(_, text)| !text.is_empty())?;
            Some((number.parse().ok()?, text.to_owned()))
        };
        let line = |text| line(text).ok_or_else(|| Error::new(format!("tokenizer.added: {text:?}")));
        let added = added.lines().map(line).map(|line| line.and_then(|(n, text)| Ok((token(n)?, text))));
        Ok(Self {
            bytes: bytes.try_into().map_err(|_| Error::new("tokenizer.bytes has not 256 numbers"))?,
            merges: merges.as_chunks().0.iter().enumerate().map(merge).collect::<Result<_>>()?,
            added: added.collect::<Result<_>>()?,
        })
    }

    /// The texts in square brackets that stand for a sound, such as `[laugh]`.
    pub fn tags(&self) -> impl Iterator<Item = &(u32, String)> {
        self.added.iter().filter(|(_, text)| text.starts_with('['))
    }

    /// The tokens of a text, each with its bytes there. A character may be shared by several.
    pub fn encode(&self, text: &str) -> Vec<(u32, Range<usize>)> {
        let mut tokens = Vec::new();
        let mut begin = 0;
        let mut at = 0;
        while at < text.len() {
            let rest = &text.as_bytes()[at..];
            match self.added.iter().find(|(_, added)| rest.starts_with(added.as_bytes())) {
                Some((token, added)) => {
                    self.encode_ordinary(&text[begin..at], begin, &mut tokens);
                    tokens.push((*token, at..at + added.len()));
                    at += added.len();
                    begin = at;
                }
                None => at += 1,
            }
        }
        self.encode_ordinary(&text[begin..], begin, &mut tokens);
        tokens
    }

    /// Cuts a text without added tokens where GPT-2's regular expression does, and encodes the parts:
    ///
    /// ```text
    /// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    /// ```
    fn encode_ordinary(&self, text: &str, offset: usize, tokens: &mut Vec<(u32, Range<usize>)>) {
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            let endings = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
            let run = |text: &str, class| text.find(|c| Class::of(c) != class).unwrap_or(text.len());
            let after_space = rest.strip_prefix(' ').and_then(|rest| rest.chars().next());
            let len = if let Some(ending) = endings.iter().find(|ending| rest.starts_with(**ending)) {
                ending.len()
            } else if let Some(class) = after_space.map(Class::of).filter(|class| *class != Class::Space) {
                1 + run(&rest[1..], class)
            } else if Class::of(first) != Class::Space {
                run(rest, Class::of(first))
            } else {
                // The last space before a word belongs to the word.
                let spaces = run(rest, Class::Space);
                let last = rest[..spaces].chars().next_back().map_or(0, char::len_utf8);
                if spaces < rest.len() && spaces > last {
                    spaces - last
                } else {
                    spaces
                }
            };
            let start = offset + text.len() - rest.len();
            self.merge(&rest.as_bytes()[..len], start, tokens);
            rest = &rest[len..];
        }
    }

    fn merge(&self, bytes: &[u8], start: usize, tokens: &mut Vec<(u32, Range<usize>)>) {
        let first = tokens.len();
        tokens.extend(bytes.iter().enumerate().map(|(i, &byte)| (self.bytes[byte as usize], start + i..start + i + 1)));
        loop {
            let word = &tokens[first..];
            let merge =
                |(i, pair): (usize, &[(u32, Range<usize>)])| Some((*self.merges.get(&(pair[0].0, pair[1].0))?, i));
            let Some((merge, i)) = word.windows(2).enumerate().filter_map(merge).min() else { break };
            tokens[first + i] = (merge.token, word[i].1.start..word[i + 1].1.end);
            tokens.remove(first + i + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chatterbox::tests::model;

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn tokens_cover_the_text_in_order() {
        let tokenizer = Tokenizer::new(&Weights::open(model("chatterbox_nano.ktw")).unwrap()).unwrap();
        for text in
            ["", "Hello  there, [laugh] 你好🙂", "[laugh][clear throat]<|endoftext|>", "a[Laugh] b's", "x\u{3000}  y "]
        {
            let mut end = 0;
            for (_, place) in tokenizer.encode(text) {
                assert_eq!(place.start, end, "{text}");
                end = place.end;
            }
            assert_eq!(end, text.len());
        }
        let tokens: Vec<u32> = tokenizer.encode("Turn left.").into_iter().map(|(token, _)| token).collect();
        assert_eq!(tokens, [17278, 1364, 13]);
    }
}
