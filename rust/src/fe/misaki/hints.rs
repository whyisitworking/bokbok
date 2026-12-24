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

/// The text without the links, and the hints with the characters of it that they are for.
pub fn take_hints(text: &[char]) -> (Vec<char>, Vec<(Range<usize>, Hint)>) {
    let mut plain = Vec::with_capacity(text.len());
    let mut hints = Vec::new();
    let mut rest = text;
    while let [first, after @ ..] = rest {
        if let Some((label, target, after)) = link(rest) {
            let start = plain.len();
            plain.extend(label);
            hints.extend(hint(&target.iter().collect::<String>()).map(|hint| (start..plain.len(), hint)));
            rest = after;
        } else {
            plain.push(*first);
            rest = after;
        }
    }
    (plain, hints)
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
            let (plain, hints) = take_hints(&text.chars().collect::<Vec<_>>());
            (plain.into_iter().collect::<String>(), hints)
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
