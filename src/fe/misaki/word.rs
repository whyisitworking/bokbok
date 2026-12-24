//! Words and their parts, as the lexicon and the G2P see them.
use super::phonology::Emphasis;
use crate::fe::spacy::joined_text;
use crate::fe::unicode;

/// A Penn Treebank part-of-speech tag, as the tagger names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tag<'a>(pub &'a str);

impl<'a> Tag<'a> {
    pub const PROPER_NOUN: Tag<'static> = Tag("NNP");
    pub const NUMBER: Tag<'static> = Tag("CD");
    pub const DETERMINER: Tag<'static> = Tag("DT");
    pub const PREPOSITION: Tag<'static> = Tag("IN");
    pub const TO: Tag<'static> = Tag("TO");
    pub const PRONOUN: Tag<'static> = Tag("PRP");
    pub const PAST_TENSE: Tag<'static> = Tag("VBD");
    pub const ADJECTIVE: Tag<'static> = Tag("JJ");
    /// Internet and email addresses
    pub const ADDRESS: Tag<'static> = Tag("ADD");
    pub const CURRENCY: Tag<'static> = Tag("$");
    pub const COLON: Tag<'static> = Tag(":");

    /// The word class the lexicon lists pronunciations under when it has none for the exact tag.
    pub fn word_class(self) -> &'a str {
        let starts_with_any = |prefixes: &[&str]| prefixes.iter().any(|prefix| self.0.starts_with(prefix));
        if starts_with_any(&["VB"]) {
            "VERB"
        } else if self.is_noun() {
            "NOUN"
        } else if starts_with_any(&["ADV", "RB"]) {
            "ADV"
        } else if starts_with_any(&["ADJ", "JJ"]) {
            "ADJ"
        } else {
            self.0
        }
    }

    pub fn is_noun(self) -> bool {
        self.0.starts_with("NN")
    }

    pub fn is_punctuation(self) -> bool {
        matches!(self.0, "." | "," | "-LRB-" | "-RRB-" | "``" | "\"\"" | "''" | ":" | "$" | "#" | "NFP")
    }
}

/// The currencies misaki can name, in the order of their symbols' code points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Currency {
    Dollar,
    Pound,
    Euro,
}

impl Currency {
    pub fn from_symbol(symbol: &str) -> Option<Self> {
        match symbol {
            "$" => Some(Currency::Dollar),
            "£" => Some(Currency::Pound),
            "€" => Some(Currency::Euro),
            _ => None,
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Currency::Dollar => "dollar",
            Currency::Pound => "pound",
            Currency::Euro => "euro",
        }
    }

    pub fn subunit(self) -> &'static str {
        match self {
            Currency::Dollar | Currency::Euro => "cent",
            Currency::Pound => "pence",
        }
    }
}

/// A word, or a part of one that is written without spaces, like the two halves of "T-shirt" and the hyphen
/// between them. This is misaki's `MToken`.
#[derive(Clone, Debug)]
pub struct Part<'a> {
    pub text: String,
    pub tag: Tag<'a>,
    /// Whether a space follows.
    pub space_after: bool,
    /// The pronunciation, once known; empty for parts that are silent.
    pub phonemes: Option<String>,
    /// False for the later parts of a word written without spaces.
    pub is_head: bool,
    /// Another word to pronounce instead: the 2 in "B2B" is "to".
    pub alias: Option<&'static str>,
    /// The currency of an amount.
    pub currency: Option<Currency>,
    /// The stress that a hint in the text asks for.
    pub stress: Option<Emphasis>,
    /// Whether the phonemes are set off from those of the part before.
    pub space_before_phonemes: bool,
}

impl<'a> Part<'a> {
    pub fn new(text: String, tag: Tag<'a>, space_after: bool) -> Self {
        Part {
            text,
            tag,
            space_after,
            phonemes: None,
            is_head: true,
            alias: None,
            currency: None,
            stress: None,
            space_before_phonemes: false,
        }
    }

    /// One part for a whole run of parts (`merge_tokens`), without phonemes. It has the tag of the part with
    /// the most letters, counting capitals twice. `None` for an empty run.
    pub fn merged(parts: &[Part<'a>]) -> Option<Self> {
        let (first, last) = (parts.first()?, parts.last()?);
        // of several maxima, `max_by_key` takes the last
        let heaviest = parts.iter().rev().max_by_key(|part| capital_weight(&part.text))?;
        let mut merged = Part::new(written(parts), heaviest.tag, last.space_after);
        merged.is_head = first.is_head;
        merged.currency = parts.iter().filter_map(|part| part.currency).max();
        let mut stresses = parts.iter().filter_map(|part| part.stress);
        merged.stress = stresses.next().filter(|&stress| stresses.all(|other| other == stress));
        Some(merged)
    }

    /// Whether it is settled how to say the part, so that it cannot be merged with others.
    pub fn is_settled(&self) -> bool {
        self.alias.is_some() || self.phonemes.is_some()
    }
}

/// The text that `parts` were cut from.
pub fn written(parts: &[Part]) -> String {
    joined_text(parts.iter().map(|part| (part.text.as_str(), part.space_after)))
}

fn capital_weight(text: &str) -> usize {
    let is_lower = |c: char| match c.is_ascii() {
        true => !c.is_ascii_uppercase(),
        false => unicode::is_unchanged_by_lower(c.encode_utf8(&mut [0; 4])),
    };
    text.chars().map(|c| if is_lower(c) { 1 } else { 2 }).sum()
}

/// What comes after a word. The text is read backwards, so this is known when a word is looked up.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    /// Whether the next sound is a vowel; `None` before a pause or the end.
    pub vowel_follows: Option<bool>,
    /// Whether the next word is "to".
    pub to_follows: bool,
}
