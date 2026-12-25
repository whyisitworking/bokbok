//! Replacement templates (`re/_parser.py`, `parse_template`): text, and `\1` to `\9` for groups.
use super::{syntax_error, Captures, Regex};
use crate::error::Result;

enum Piece {
    Text(Vec<char>),
    Group(usize),
}

/// A replacement for [`Regex::replace`], parsed once.
pub struct Template {
    pieces: Vec<Piece>,
}

impl Template {
    /// Parses `source` as a replacement for matches of `regex`.
    pub fn new(regex: &Regex, source: &str) -> Result<Self> {
        let mut parts = source.split('\\');
        let text = |text: &str| Piece::Text(text.chars().collect());
        let mut pieces: Vec<Piece> = parts.next().map(text).into_iter().collect();
        for part in parts {
            let mut rest = part.chars();
            let group = match rest.next().and_then(|c| c.to_digit(10)) {
                Some(group @ 1..) if !rest.as_str().starts_with(|c: char| c.is_ascii_digit()) => group as usize,
                _ => return syntax_error(format!("\\{part} is not supported in a replacement")),
            };
            if group > regex.group_count() {
                return syntax_error(format!("invalid group reference {group}"));
            }
            pieces.extend([Piece::Group(group), text(rest.as_str())]);
        }
        Ok(Template { pieces })
    }

    /// The replacement for one match. Groups that did not take part are empty.
    pub fn expand(&self, captures: &Captures) -> Vec<char> {
        let mut out = Vec::new();
        for piece in &self.pieces {
            match piece {
                Piece::Text(text) => out.extend_from_slice(text),
                Piece::Group(group) => out.extend_from_slice(captures.get(*group).unwrap_or_default()),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn substitute(pattern: &str, template: &str, text: &str) -> Result<String> {
        let regex = Regex::new(pattern)?;
        let text: Vec<char> = text.chars().collect();
        let template = Template::new(&regex, template)?;
        Ok(regex.replace(&text, &template, None).unwrap_or(text).into_iter().collect())
    }

    #[test]
    fn groups_expand() {
        assert_eq!(substitute("(a)(b)?", r"<\1\2>", "ab-a").unwrap(), "<ab>-<a>");
        assert_eq!(substitute("a", "", "banana").unwrap(), "bnn");
    }

    #[test]
    fn bad_templates_are_errors() {
        for template in [r"\2", r"\0", r"\11", r"\g<1>", r"\n", "\\", r"\\"] {
            assert!(substitute("(a)", template, "a").is_err(), "{template}");
        }
    }
}
