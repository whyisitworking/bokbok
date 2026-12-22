//! Replacement templates (`re/_parser.py`, `parse_template`): `\1`, `\g<1>`, `\g<name>` and escapes.
use super::parse::is_identifier;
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
        let source: Vec<char> = source.chars().collect();
        let mut parser = TemplateParser { regex, rest: &source, text: Vec::new(), pieces: Vec::new() };
        parser.parse()?;
        Ok(Template { pieces: parser.pieces })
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

struct TemplateParser<'a> {
    regex: &'a Regex,
    rest: &'a [char],
    /// Literal text since the last group.
    text: Vec<char>,
    pieces: Vec<Piece>,
}

impl TemplateParser<'_> {
    fn next(&mut self) -> Option<char> {
        let (&c, rest) = self.rest.split_first()?;
        self.rest = rest;
        Some(c)
    }

    /// Takes the next character if it is a digit below `radix`, and returns its value.
    fn next_digit(&mut self, radix: u32) -> Option<u32> {
        let digit = self.rest.first()?.to_digit(radix)?;
        self.next();
        Some(digit)
    }

    fn parse(&mut self) -> Result<()> {
        while let Some(c) = self.next() {
            if c == '\\' {
                self.escape()?;
            } else {
                self.text.push(c);
            }
        }
        self.end_text();
        Ok(())
    }

    fn end_text(&mut self) {
        if !self.text.is_empty() {
            self.pieces.push(Piece::Text(std::mem::take(&mut self.text)));
        }
    }

    fn push_group(&mut self, group: usize) -> Result<()> {
        if group > self.regex.group_count() {
            return syntax_error(format!("invalid group reference {group}"));
        }
        self.end_text();
        self.pieces.push(Piece::Group(group));
        Ok(())
    }

    fn escape(&mut self) -> Result<()> {
        let Some(c) = self.next() else {
            return syntax_error("bad escape (end of pattern)");
        };
        let literal = match c {
            'g' => return self.named_group(),
            '0' => {
                let high = self.next_digit(8);
                let low = high.and_then(|_| self.next_digit(8));
                let code = [high, low].into_iter().flatten().fold(0, |code, digit| code * 8 + digit);
                char::from(code as u8) // at most 0o77
            }
            '1'..='9' => return self.numbered_group(c),
            'a' => '\x07',
            'b' => '\x08',
            'f' => '\x0C',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'v' => '\x0B',
            '\\' => '\\',
            _ if c.is_ascii_alphabetic() => return syntax_error(format!("bad escape \\{c}")),
            _ => {
                self.text.push('\\');
                c
            }
        };
        self.text.push(literal);
        Ok(())
    }

    /// `\1` to `\99`, or three octal digits.
    fn numbered_group(&mut self, first: char) -> Result<()> {
        let tens = first.to_digit(10).unwrap_or(0);
        let Some(ones) = self.next_digit(10) else {
            return self.push_group(tens as usize);
        };
        if tens < 8 && ones < 8 {
            if let Some(last) = self.next_digit(8) {
                return match u8::try_from(tens * 64 + ones * 8 + last) {
                    Ok(code) => {
                        self.text.push(char::from(code));
                        Ok(())
                    }
                    Err(_) => syntax_error("octal escape value outside of range 0-0o377"),
                };
            }
        }
        self.push_group((tens * 10 + ones) as usize)
    }

    /// `\g<name>` or `\g<number>`.
    fn named_group(&mut self) -> Result<()> {
        if self.next() != Some('<') {
            return syntax_error("missing <");
        }
        let Some(end) = self.rest.iter().position(|&c| c == '>') else {
            return syntax_error("missing >, unterminated name");
        };
        let name: String = self.rest[..end].iter().collect();
        self.rest = &self.rest[end + 1..];
        let group = if name.is_empty() {
            return syntax_error("missing group name");
        } else if is_identifier(&name) {
            self.regex.program.group_names.get(&name).copied()
        } else if name.bytes().all(|b| b.is_ascii_digit()) {
            name.parse().ok()
        } else {
            return syntax_error("bad character in group name");
        };
        match group {
            Some(group) => self.push_group(group),
            None => syntax_error(format!("unknown group {name}")),
        }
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
    fn groups_and_escapes_expand() {
        assert_eq!(substitute("(a)(?P<x>b)?", r"<\1\g<x>\n>", "ab-a").unwrap(), "<ab\n>-<a\n>");
        assert_eq!(substitute("a", r"\101\0\.", "a").unwrap(), "A\0\\.");
    }

    #[test]
    fn bad_templates_are_errors() {
        for template in [r"\2", r"\g<y>", r"\g<1", r"\g1", r"\q", "\\", r"\777"] {
            assert!(substitute("(a)", template, "a").is_err(), "{template}");
        }
    }
}
