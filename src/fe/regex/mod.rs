//! A backtracking regex engine with the semantics of CPython 3.11's `re`, on slices of `char`.
//!
//! It exists so that the front end makes exactly the same splits and substitutions as its Python
//! reference; it also covers the few features of the `regex` module that misaki's subtokenizer uses
//! ([`Dialect::Regex`]).
//!
//! The structure is CPython's. `parse` builds the tree of `re/_parser.py` (with its prefix factoring and
//! branch-to-set rewrites), `compile` follows `re/_compiler.py` (including the IGNORECASE rules), and
//! `exec` behaves as `sre_lib.h`: which groups are set after backtracking, zero-width repeat protection
//! and empty matches all come out the same. The matcher keeps its own stack, so long inputs cannot
//! overflow the native one. `first` adds speed-ups that do not change results.
//!
//! Derived from CPython 3.11's re module (Lib/re/_parser.py, _compiler.py, _casefix.py; Modules/_sre),
//! Copyright (c) 2001-2026 Python Software Foundation, PSF License v2. Changed: rewritten in Rust.
//! See THIRD_PARTY_NOTICES.md and licenses/PSF-Python-3.11.txt.
mod ast;
mod class;
mod compile;
mod exec;
mod first;
mod parse;
mod template;

use crate::error::{Error, Result};
use compile::Program;
use exec::{Accept, Matcher};
use std::ops::Range;
pub use template::Template;

/// Which Python module's syntax a pattern is written in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dialect {
    /// The standard library's `re`.
    #[default]
    Re,
    /// The `regex` module: adds `\p{L}`, `\p{Lu}`, `\p{Ll}` and `\P{..}`, and has its own `\d`.
    Regex,
}

/// Compilation options: `re`'s flags and the dialect.
#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// `re.IGNORECASE`
    pub ignore_case: bool,
    /// `re.DOTALL`
    pub dot_all: bool,
    /// `re.MULTILINE`
    pub multi_line: bool,
    /// The pattern's syntax.
    pub dialect: Dialect,
}

/// An error in a pattern or a replacement template.
fn syntax_error<T>(message: impl std::fmt::Display) -> Result<T> {
    Err(Error::new(format!("regex: {message}")))
}

/// A compiled pattern.
pub struct Regex {
    program: Program,
}

impl Regex {
    /// Compiles `pattern` as `re.compile(pattern)`. Syntax the engine does not support is an error.
    pub fn new(pattern: &str) -> Result<Self> {
        Self::with_options(pattern, Options::default())
    }

    /// Compiles `pattern` as `re.compile(pattern, re.IGNORECASE)`.
    pub fn ignoring_case(pattern: &str) -> Result<Self> {
        Self::with_options(pattern, Options { ignore_case: true, ..Options::default() })
    }

    /// Compiles `pattern` with explicit options.
    pub fn with_options(pattern: &str, options: Options) -> Result<Self> {
        let pattern: Vec<char> = pattern.chars().collect();
        Ok(Regex { program: compile::compile(&parse::parse(&pattern, options)?)? })
    }

    /// The number of capturing groups.
    pub fn group_count(&self) -> usize {
        self.program.group_count
    }

    /// `re.search(text)`: the span of the leftmost match. Cheaper than [`captures_at`](Self::captures_at).
    pub fn find(&self, text: &[char]) -> Option<Range<usize>> {
        Matcher::new(&self.program, text).search(0, Accept::Any)
    }

    /// `re.search(text, start)`: the leftmost match from `start` on, with its groups.
    pub fn captures_at<'t>(&self, text: &'t [char], start: usize) -> Option<Captures<'t>> {
        let mut matcher = Matcher::new(&self.program, text);
        let span = matcher.search(start.min(text.len()), Accept::Any)?;
        Some(Captures::new(text, span, &matcher))
    }

    /// `re.match(text, start)`: a match that begins exactly at `start`.
    pub fn match_at<'t>(&self, text: &'t [char], start: usize) -> Option<Captures<'t>> {
        self.anchored(text, start.min(text.len()), Accept::Any)
    }

    /// `re.fullmatch(text)`
    pub fn full_match<'t>(&self, text: &'t [char]) -> Option<Captures<'t>> {
        self.anchored(text, 0, Accept::WholeText)
    }

    fn anchored<'t>(&self, text: &'t [char], start: usize, accept: Accept) -> Option<Captures<'t>> {
        if text.len() - start < self.program.min_width {
            return None;
        }
        let mut matcher = Matcher::new(&self.program, text);
        let end = matcher.match_from(start, accept)?;
        Some(Captures::new(text, start..end, &matcher))
    }

    /// The spans of all matches, as `re.finditer`.
    pub fn find_iter<'r, 't>(&'r self, text: &'t [char]) -> impl Iterator<Item = Range<usize>> + use<'r, 't> {
        let mut scan = Scan::new(self, text);
        std::iter::from_fn(move || scan.next_span())
    }

    /// All matches with their groups, as `re.finditer`: they do not overlap, and may be empty.
    pub fn captures_iter<'r, 't>(&'r self, text: &'t [char]) -> impl Iterator<Item = Captures<'t>> + use<'r, 't> {
        let mut scan = Scan::new(self, text);
        std::iter::from_fn(move || {
            let span = scan.next_span()?;
            Some(Captures::new(text, span, &scan.matcher))
        })
    }

    /// `re.sub` with a function, for the first `limit` matches (all if `None`). Matches for which the
    /// function returns `None` stay as they are. The result is `None` if nothing changed.
    pub fn replace_with<'t, R: IntoIterator<Item = char>>(
        &self,
        text: &'t [char],
        limit: Option<usize>,
        mut replacement: impl FnMut(&Captures<'t>) -> Option<R>,
    ) -> Option<Vec<char>> {
        let mut out: Option<Vec<char>> = None;
        let mut copied = 0;
        for captures in self.captures_iter(text).take(limit.unwrap_or(usize::MAX)) {
            if let Some(replacement) = replacement(&captures) {
                let out = out.get_or_insert_with(|| Vec::with_capacity(text.len() + 16));
                out.extend_from_slice(&text[copied..captures.span().start]);
                out.extend(replacement);
                copied = captures.span().end;
            }
        }
        let mut out = out?;
        out.extend_from_slice(&text[copied..]);
        Some(out)
    }

    /// `re.sub` with a template. The result is `None` if there was no match.
    pub fn replace(&self, text: &[char], template: &Template, limit: Option<usize>) -> Option<Vec<char>> {
        self.replace_with(text, limit, |captures| Some(template.expand(captures)))
    }

    /// `re.split`: the text between the first `limit` matches (all if `None`), with the captured groups in
    /// between; a group that did not take part is `None`.
    pub fn split<'t>(&self, text: &'t [char], limit: Option<usize>) -> Vec<Option<&'t [char]>> {
        let mut pieces = Vec::new();
        let mut start = 0;
        for captures in self.captures_iter(text).take(limit.unwrap_or(usize::MAX)) {
            pieces.push(Some(&text[start..captures.span().start]));
            pieces.extend((1..=self.group_count()).map(|group| captures.get(group)));
            start = captures.span().end;
        }
        pieces.push(Some(&text[start..]));
        pieces
    }
}

/// Successive searches. After an empty match, the next one may start at the same place but not be empty.
struct Scan<'r, 't> {
    matcher: Matcher<'r, 't>,
    position: usize,
    accept: Accept,
}

impl<'r, 't> Scan<'r, 't> {
    fn new(regex: &'r Regex, text: &'t [char]) -> Self {
        Scan { matcher: Matcher::new(&regex.program, text), position: 0, accept: Accept::Any }
    }

    fn next_span(&mut self) -> Option<Range<usize>> {
        let span = self.matcher.search(self.position, self.accept)?;
        self.accept = if span.is_empty() { Accept::NonEmpty } else { Accept::Any };
        self.position = span.end;
        Some(span)
    }
}

/// One match: the text it was found in and the spans of its groups. Group 0 is the whole match.
#[derive(Clone, Debug)]
pub struct Captures<'t> {
    text: &'t [char],
    span: Range<usize>,
    groups: Vec<Option<Range<usize>>>,
}

impl<'t> Captures<'t> {
    fn new(text: &'t [char], span: Range<usize>, matcher: &Matcher) -> Self {
        Captures { text, span, groups: matcher.groups().collect() }
    }

    /// The span of the whole match.
    pub fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    /// The span of a group, if the group exists and took part in the match.
    pub fn group_span(&self, group: usize) -> Option<Range<usize>> {
        match group {
            0 => Some(self.span()),
            _ => self.groups.get(group - 1)?.clone(),
        }
    }

    /// The text of a group, if it took part in the match.
    pub fn get(&self, group: usize) -> Option<&'t [char]> {
        self.text.get(self.group_span(group)?)
    }

    /// The text of a group as a string; empty if the group did not take part.
    pub fn string(&self, group: usize) -> String {
        self.get(group).unwrap_or_default().iter().collect()
    }

    /// Everything after the match.
    pub fn rest(&self) -> &'t [char] {
        &self.text[self.span.end..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(s: &str) -> Vec<char> {
        s.chars().collect()
    }

    fn spans(pattern: &str, text: &str) -> Vec<Range<usize>> {
        Regex::new(pattern).unwrap().find_iter(&chars(text)).collect()
    }

    #[test]
    fn groups_can_be_read_from_every_match() {
        let number = Regex::new(r"(\d+) (\w+)").unwrap();
        let units: Vec<String> = number.captures_iter(&chars("10 km, 5 mi")).map(|m| m.string(2)).collect();
        assert_eq!(units, ["km", "mi"]);
    }

    #[test]
    fn empty_matches_are_found_between_others() {
        // Python 3.7+: an empty match may touch the end of the previous match
        assert_eq!(spans("x*", "axb"), [0..0, 1..2, 2..2, 3..3]);
    }

    #[test]
    fn groups_keep_the_last_iteration() {
        let regex = Regex::new("(?:(a)|(b))+").unwrap();
        let text = chars("ab");
        let captures = regex.captures_at(&text, 0).unwrap();
        assert_eq!((captures.group_span(1), captures.group_span(2)), (Some(0..1), Some(1..2)));
    }

    #[test]
    fn unchanged_matches_are_copied_through() {
        let digits = Regex::new(r"\d").unwrap();
        let odd_only = |m: &Captures| (m.string(0) != "2").then_some(['#']);
        assert_eq!(digits.replace_with(&chars("a1b2c3"), None, odd_only), Some(chars("a#b2c#")));
        assert_eq!(digits.replace_with(&chars("2"), None, odd_only), None);
    }

    #[test]
    fn long_inputs_do_not_overflow_the_stack() {
        let text = vec!['a'; 200_000];
        assert_eq!(Regex::new("(?:a|b)*").unwrap().find(&text), Some(0..200_000));
        assert_eq!(Regex::new("(a)*?$").unwrap().find(&text), Some(0..200_000));
    }

    #[test]
    fn bad_patterns_are_errors() {
        let deep = "(".repeat(100_000);
        for pattern in ["(", ")", "a**", "[z-a]", r"\1", "(?<=a*)b", "(?P<x>a)(?P<x>b)", "a{2,1}", &deep] {
            assert!(Regex::new(pattern).is_err(), "{}", &pattern[..pattern.len().min(20)]);
        }
    }
}
