//! The two pieces of spaCy that misaki runs: the English [`Tokenizer`] with the rules of en_core_web_sm
//! 3.8.0, and the [`Tagger`] network that assigns Penn Treebank tags.
//!
//! Derived from spaCy 3.8 and thinc (Copyright ExplosionAI GmbH, spaCy GmbH, Matthew Honnibal; MIT).
//! Changed: ported to Rust. See THIRD_PARTY_NOTICES.md and licenses/MIT-spaCy.txt.
mod hash;
mod tagger;
mod tokenizer;

pub use tagger::Tagger;
pub use tokenizer::Tokenizer;

/// A token of the tokenized text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    /// The characters of the token (spaCy's ORTH).
    pub text: String,
    /// The normal form, if a tokenizer rule sets one: "n't" has the norm "not".
    pub norm: Option<String>,
    /// Whether a single space follows.
    pub space_after: bool,
}

impl Token {
    fn new(text: &[char]) -> Self {
        Token { text: text.iter().collect(), norm: None, space_after: false }
    }
}

/// The text that tokens were cut from, given each one's text and whether a space follows it. A space after the last
/// one is left out.
pub fn joined_text<'t>(tokens: impl IntoIterator<Item = (&'t str, bool)>) -> String {
    let mut joined = String::new();
    let mut is_space_due = false;
    for (text, space_after) in tokens {
        if is_space_due {
            joined.push(' ');
        }
        joined += text;
        is_space_due = space_after;
    }
    joined
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joined_text_has_only_inner_spaces() {
        assert_eq!(joined_text([("New", true), ("York", false), ("!", true)]), "New York!");
    }
}
