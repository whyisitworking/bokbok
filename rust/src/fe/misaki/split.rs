//! Cuts text into words and their parts (`G2P.retokenize`).
//!
//! spaCy's tokens are cut further where scripts, cases and digits meet ("iPhone12" -> "i", "Phone", "12"), and parts
//! written without spaces between them are gathered into words again, across spaCy's tokens. Punctuation and symbols
//! get their phonemes here already.
use super::phonology::is_pause;
use super::word::{Currency, Part, Tag};
use crate::error::Result;
use crate::fe::regex::{Dialect, Options, Regex};
use crate::fe::spacy::{Tagger, Tokenizer};
use crate::fe::unicode;
use crate::weights::Weights;

/// The parts of a token. The first alternative that matches wins, so their order matters.
const PART: &str = concat!(
    // quotes and apostrophes before a word
    r"^['‘’]+",
    // a capital before a capitalized word: the "A" of "AClass"
    r"|\p{Lu}(?=\p{Lu}\p{Ll})",
    // a number with its separators, and with its sign if that starts the token
    r"|(?:^-)?(?:\d?[,.]?\d)+",
    // hyphens and underscores
    r"|[-_]+",
    // several quotes inside a word; a single one can be an apostrophe
    r"|['‘’]{2,}",
    // letters up to where a capital follows a small letter: the "camel" of "camelCase"
    r"|\p{L}*?(?:['‘’]\p{L})*?\p{Ll}(?=\p{Lu})",
    // any other word, with apostrophes that have a letter on both sides: "don't"
    r"|\p{L}+(?:['‘’]\p{L})*",
    // any other character by itself
    r"|[^-_\p{L}'‘’\d]",
    // quotes and apostrophes after a word
    r"|['‘’]+$",
);

/// The parts of a word written without spaces; most words have one, and none is empty.
pub type Word<'a> = Vec<Part<'a>>;

/// Tokenizes, tags and splits text.
pub struct Splitter {
    tokenizer: Tokenizer,
    tagger: Tagger,
    part: Regex,
}

impl Splitter {
    pub fn load(weights: &Weights) -> Result<Self> {
        let options = Options { dialect: Dialect::Regex, ..Options::default() };
        Ok(Splitter {
            tokenizer: Tokenizer::load(weights)?,
            tagger: Tagger::load(weights)?,
            part: Regex::with_options(PART, options)?,
        })
    }

    /// The words of `text`.
    pub fn words(&mut self, text: &[char]) -> Vec<Word<'_>> {
        let tokens = self.tokenizer.tokenize(text);
        let tags: Vec<Tag> = self.tagger.tag(&tokens).into_iter().map(Tag).collect();
        let mut words: Vec<Word> = Vec::new();
        // whether the next part belongs to the last word
        let mut is_word_open = false;
        let mut currency = None;
        for (i, token) in tokens.iter().enumerate() {
            let mut parts = split_token(&self.part, &token.text, tags[i], token.space_after);
            let is_last_number = tags.get(i + 1) != Some(&Tag::NUMBER);
            for j in 0..parts.len() {
                settle(&mut parts, j, is_last_number, &mut currency);
            }
            for mut part in parts {
                let is_settled = part.is_settled();
                let stays_open = !is_settled && !part.space_after;
                match words.last_mut() {
                    Some(word) if is_word_open && !is_settled => {
                        part.is_head = false;
                        word.push(part);
                    }
                    _ => words.push(vec![part]),
                }
                is_word_open = stays_open;
            }
        }
        words
    }
}

fn split_token<'a>(part: &Regex, token: &str, tag: Tag<'a>, space_after: bool) -> Vec<Part<'a>> {
    let chars: Vec<char> = token.chars().collect();
    let mut parts: Vec<Part> =
        part.find_iter(&chars).map(|span| Part::new(chars[span].iter().collect(), tag, false)).collect();
    if let Some(last) = parts.last_mut() {
        last.space_after = space_after;
    }
    parts
}

/// Settles part `j` of a token if it is punctuation or a symbol, and tracks the currency of amounts:
/// a currency symbol is silent, and applies to the numbers that follow it.
fn settle(parts: &mut [Part], j: usize, is_last_number: bool, currency: &mut Option<Currency>) {
    let is_last_part = j + 1 == parts.len();
    let joins_letters = || {
        let (before, after) = (parts.get(j.wrapping_sub(1)), parts.get(j + 1));
        let before = before.and_then(|part| part.text.chars().next_back());
        let after = after.and_then(|part| part.text.chars().next());
        before.is_some_and(unicode::is_alpha) && after.is_some_and(unicode::is_alpha)
    };
    let is_two_for_to = parts[j].text == "2" && joins_letters();
    let part = &mut parts[j];
    if let Some(symbol) = Currency::from_symbol(&part.text).filter(|_| part.tag == Tag::CURRENCY) {
        *currency = Some(symbol);
        part.phonemes = Some(String::new());
    } else if let Some(phonemes) = punctuation_phonemes(&part.text, part.tag) {
        part.phonemes = Some(phonemes);
    } else if currency.is_some() {
        if part.tag != Tag::NUMBER {
            *currency = None;
        } else if is_last_part && is_last_number {
            part.currency = *currency;
        }
    } else if is_two_for_to {
        part.alias = Some("to");
    }
}

/// What stands for punctuation in the phoneme string. A word that the tagger mistook for punctuation is
/// not affected.
fn punctuation_phonemes(text: &str, tag: Tag) -> Option<String> {
    if tag == Tag::COLON && matches!(text, "-" | "–") {
        return Some("—".to_string());
    }
    if !tag.is_punctuation() || unicode::lower(text).bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    Some(match tag.0 {
        "-LRB-" => "(".to_string(),
        "-RRB-" => ")".to_string(),
        "``" => "“".to_string(),
        "\"\"" | "''" => "”".to_string(),
        _ => text.chars().filter(|&c| is_spoken_punctuation(c)).collect(),
    })
}

/// Punctuation that reaches the phoneme string.
fn is_spoken_punctuation(c: char) -> bool {
    is_pause(c) || matches!(c, '"' | '“' | '”')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_cut_where_scripts_and_cases_meet() {
        let options = Options { dialect: Dialect::Regex, ..Options::default() };
        let part = Regex::with_options(PART, options).unwrap();
        for (token, expected) in [
            ("iPhone12", "i|Phone|12"),
            ("AClass", "A|Class"),
            ("camelCase", "camel|Case"),
            ("don't", "don't"),
            ("-1,000.5", "-1,000.5"),
            ("'90s'", "'|90|s|'"),
            ("mother-in_law", "mother|-|in|_|law"),
            ("a''b", "a|''|b"),
            ("€5", "€|5"),
        ] {
            let parts = split_token(&part, token, Tag::ADJECTIVE, false);
            let texts: Vec<&str> = parts.iter().map(|part| part.text.as_str()).collect();
            assert_eq!(texts.join("|"), expected);
        }
    }
}
