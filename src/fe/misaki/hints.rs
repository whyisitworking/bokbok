//! Hints in the text on how to say something (`G2P.preprocess`), written like links in Markdown:
//! `[Kokoro](/kˈOkəɹO/)` gives the phonemes, and `[or](-1)` changes the stress, from -2 to 2. Of any other link only
//! the text in the square brackets is read.
//!
//! misaki finds the tokens of a hint by counting words, which goes wrong after double spaces; here it is by their place.
//! Its flags for numbers (`#a#`) are not supported.
use super::phonology::Emphasis;
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hint {
    Phonemes(String),
    Stress(Emphasis),
}

/// A text without its links.
#[derive(Debug, Default)]
pub struct Plain {
    pub text: Vec<char>,
    /// Where each of its characters was.
    pub places: Vec<usize>,
    /// The hints, with the characters of the text that they are for.
    pub hints: Vec<(Range<usize>, Hint)>,
}

pub fn take_hints(text: &[char]) -> Plain {
    let mut plain = Plain::default();
    let mut at = 0;
    while at < text.len() {
        let start = plain.text.len();
        if let Some((label, target, after)) = link(&text[at..]) {
            plain.text.extend(label);
            plain.places.extend(at + 1..at + 1 + label.len());
            let hint = hint(&target.iter().collect::<String>());
            plain.hints.extend(hint.map(|hint| (start..plain.text.len(), hint)));
            at = text.len() - after.len();
        } else {
            plain.text.push(text[at]);
            plain.places.push(at);
            at += 1;
        }
    }
    plain
}

/// Splits off a link: what is in the square brackets, what is in the round ones, and what follows.
fn link(text: &[char]) -> Option<(&[char], &[char], &[char])> {
    let text = text.strip_prefix(&['['])?;
    let (label, text) = text.split_at(text.iter().position(|&c| c == ']').filter(|&end| end > 0)?);
    let text = text.strip_prefix(&[']', '('])?;
    let (target, text) = text.split_at(text.iter().position(|&c| c == ')')?);
    Some((label, target, &text[1..]))
}

fn hint(target: &str) -> Option<Hint> {
    if let Some(phonemes) = target.strip_prefix('/').filter(|rest| rest.ends_with('/')) {
        return Some(Hint::Phonemes(phonemes.trim_matches('/').to_string()));
    }
    let (is_negative, size) = match target.strip_prefix('-') {
        Some(size) => (true, size),
        None => (false, target.strip_prefix('+').unwrap_or(target)),
    };
    let is_whole = !size.is_empty() && size.bytes().all(|b| b.is_ascii_digit());
    let emphasis = match size.trim_start_matches('0') {
        ".5" if size == "0.5" && is_negative => Emphasis::Reduced,
        ".5" if size == "0.5" => Emphasis::AtLeastSecondary,
        _ if !is_whole => return None,
        "" => Emphasis::Secondary,
        "1" if is_negative => Emphasis::Weaker,
        "1" => Emphasis::Stronger,
        _ if is_negative => Emphasis::None,
        _ => Emphasis::Primary,
    };
    Some(Hint::Stress(emphasis))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_become_their_text() {
        let read = |text: &str| {
            let input: Vec<char> = text.chars().collect();
            let plain = take_hints(&input);
            assert!(plain.places.iter().map(|&place| input[place]).eq(plain.text.iter().copied()));
            (plain.text.into_iter().collect::<String>(), plain.hints)
        };
        let (plain, hints) = read("Say [New York](/nu jɔɹk/), [or](-1) [see](https://example.com) [this].");
        assert_eq!(plain, "Say New York, or see [this].");
        let phonemes = Hint::Phonemes("nu jɔɹk".to_string());
        assert_eq!(hints, [(4..12, phonemes), (14..16, Hint::Stress(Emphasis::Weaker))]);
        for text in ["[](/a/)", "[a] (/a/)", "[a](/a/", "[a", "[[a]"] {
            assert_eq!(read(text), (text.to_string(), Vec::new()));
        }
        assert_eq!(read("[a [b](+2)").0, "a [b");
        for target in ["", "/", "a", "+", "-", "1.5", "00.5", "#a#", "/a"] {
            assert_eq!(hint(target), None, "{target}");
        }
    }
}
