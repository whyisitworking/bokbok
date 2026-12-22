//! spaCy's rule-based tokenizer (`spacy/tokenizer.pyx`, 3.8).
//!
//! Text is cut at whitespace, then each chunk is peeled from both ends with the prefix and suffix patterns
//! until a special case (such as "don't") or nothing more is found; what is left is split at infixes. A
//! second pass finds the special cases that peeling cannot see because they contain affixes themselves.
//! spaCy's cache is left out: it only ever returns what recomputing would.
use super::{joined_text, Token};
use crate::error::{Error, Result};
use crate::fe::data::{text, StrTable};
use crate::fe::regex::Regex;
use crate::fe::unicode::is_space;
use crate::weights::Weights;
use std::collections::HashMap;
use std::ops::Range;

/// Separates the tokens of a rule in the data file, and the text of a token from its norm.
const TOKEN_SEPARATOR: char = '\x1d';
const NORM_SEPARATOR: char = '\x1f';

/// The English tokenizer.
pub struct Tokenizer {
    /// The tokens of each special case.
    rules: HashMap<Vec<char>, Vec<Token>>,
    longest_rule: usize,
    /// The special cases the second pass looks for, as token texts, grouped by their first token.
    phrases: HashMap<String, Vec<Vec<String>>>,
    affixes: Affixes,
}

struct Affixes {
    prefix: Regex,
    suffix: Regex,
    infix: Regex,
    url: Regex,
}

impl Affixes {
    fn load(weights: &Weights) -> Result<Self> {
        let regex = |name: &str| Regex::new(&text(&weights.raw(name)?));
        Ok(Affixes {
            prefix: regex("spacy.prefix_search")?,
            suffix: regex("spacy.suffix_search")?,
            infix: regex("spacy.infix_finditer")?,
            url: regex("spacy.url_match")?,
        })
    }

    fn prefix_len(&self, s: &[char]) -> usize {
        self.prefix.find(s).map_or(0, |span| span.len())
    }

    fn suffix_len(&self, s: &[char]) -> usize {
        self.suffix.find(s).map_or(0, |span| span.len())
    }

    /// Whether `s` contains something that peeling would take apart.
    fn would_split(&self, s: &[char]) -> bool {
        self.prefix_len(s) != 0 || self.infix.find(s).is_some() || self.suffix_len(s) != 0 || s.contains(&' ')
    }
}

fn parse_rule(value: &str) -> Result<Vec<Token>> {
    let parse_token = |token: &str| {
        let (text, norm) = token.split_once(NORM_SEPARATOR).ok_or_else(|| Error::new("bad tokenizer rule"))?;
        let norm = Some(norm).filter(|norm| !norm.is_empty()).map(str::to_string);
        Ok(Token { text: text.to_string(), norm, space_after: false })
    };
    value.split(TOKEN_SEPARATOR).map(parse_token).collect()
}

impl Tokenizer {
    /// Loads the rules and patterns from the front end's data file.
    pub fn load(weights: &Weights) -> Result<Self> {
        let table = StrTable::open(weights, "spacy.rules")?;
        let rules = table
            .iter()
            .map(|(key, value)| Ok((text(key).chars().collect(), parse_rule(&text(value))?)))
            .collect::<Result<HashMap<Vec<char>, Vec<Token>>>>()?;
        let mut tokenizer = Tokenizer {
            longest_rule: rules.keys().map(Vec::len).max().unwrap_or(0),
            rules,
            phrases: HashMap::new(),
            affixes: Affixes::load(weights)?,
        };
        tokenizer.phrases = tokenizer.find_phrases();
        Ok(tokenizer)
    }

    /// The special cases that peeling can miss, tokenized as they would be without any special cases.
    fn find_phrases(&self) -> HashMap<String, Vec<Vec<String>>> {
        let mut phrases: HashMap<String, Vec<Vec<String>>> = HashMap::new();
        for rule in self.rules.keys().filter(|rule| self.affixes.would_split(rule)) {
            let mut tokens = Vec::new();
            self.tokenize_chunks(rule, false, &mut tokens);
            let texts: Vec<String> = tokens.into_iter().map(|token| token.text).collect();
            if let Some(first) = texts.first() {
                phrases.entry(first.clone()).or_default().push(texts);
            }
        }
        phrases
    }

    /// Splits `text` into tokens.
    pub fn tokenize(&self, text: &[char]) -> Vec<Token> {
        let mut tokens = Vec::new();
        self.tokenize_chunks(text, true, &mut tokens);
        self.apply_phrases(tokens)
    }

    fn rule(&self, s: &[char]) -> Option<&[Token]> {
        if s.len() > self.longest_rule {
            return None;
        }
        self.rules.get(s).map(Vec::as_slice)
    }

    /// Cuts the text into runs of whitespace and of other characters (`_tokenize_affixes`). A single space
    /// between two chunks is not a token, but noted on the token before it.
    fn tokenize_chunks(&self, text: &[char], with_rules: bool, tokens: &mut Vec<Token>) {
        let mut rest = text;
        while let Some(first) = rest.first() {
            let is_space_run = is_space(*first);
            let len = rest.iter().position(|&c| is_space(c) != is_space_run).unwrap_or(rest.len());
            let (chunk, after) = rest.split_at(len);
            self.tokenize_chunk(chunk, with_rules, tokens);
            rest = after;
            if let Some((' ', after)) = after.split_first() {
                // more whitespace after this space would be a token of its own
                rest = after;
                if let Some(last) = tokens.last_mut() {
                    last.space_after = true;
                }
            }
        }
    }

    /// Tokenizes a chunk that is all whitespace or has none (`_split_affixes` and `_attach_tokens`).
    fn tokenize_chunk(&self, chunk: &[char], with_rules: bool, tokens: &mut Vec<Token>) {
        let rule = |s: &[char]| if with_rules { self.rule(s) } else { None };
        if let Some(special) = rule(chunk) {
            tokens.extend_from_slice(special);
            return;
        }
        let mut suffixes = Vec::new();
        let mut core = chunk;
        while !core.is_empty() && rule(core).is_none() {
            let prefix_len = self.affixes.prefix_len(core);
            let (prefix, without_prefix) = core.split_at(prefix_len);
            if prefix_len != 0 && rule(without_prefix).is_some() {
                tokens.push(Token::new(prefix));
                core = without_prefix;
                break;
            }
            let suffix_len = self.affixes.suffix_len(without_prefix);
            let (without_suffix, suffix) = core.split_at(core.len() - suffix_len);
            if suffix_len != 0 && rule(without_suffix).is_some() {
                suffixes.push(suffix);
                core = without_suffix;
                break;
            }
            if prefix_len == 0 && suffix_len == 0 {
                break;
            }
            if prefix_len != 0 {
                tokens.push(Token::new(prefix));
            }
            if suffix_len != 0 {
                suffixes.push(suffix);
            }
            core = &core[prefix_len..core.len() - suffix_len];
        }
        match rule(core) {
            Some(special) => tokens.extend_from_slice(special),
            None => self.split_infixes(core, tokens),
        }
        tokens.extend(suffixes.into_iter().rev().map(Token::new));
    }

    fn split_infixes(&self, core: &[char], tokens: &mut Vec<Token>) {
        if core.is_empty() {
            return;
        }
        if self.affixes.url.match_at(core, 0).is_some() {
            tokens.push(Token::new(core));
            return;
        }
        let mut start = 0;
        // an infix at the very start is not split off
        for infix in self.affixes.infix.find_iter(core).filter(|infix| infix.start != 0) {
            if infix.start != start {
                tokens.push(Token::new(&core[start..infix.start]));
            }
            if !infix.is_empty() {
                tokens.push(Token::new(&core[infix.clone()]));
            }
            start = infix.end;
        }
        if start < core.len() {
            tokens.push(Token::new(&core[start..]));
        }
    }

    /// The second pass (`_apply_special_cases`): replaces token sequences that spell a special case.
    fn apply_phrases(&self, tokens: Vec<Token>) -> Vec<Token> {
        let spans = select_spans(self.find_phrase_spans(&tokens), tokens.len());
        if spans.is_empty() {
            return tokens;
        }
        let mut out = Vec::with_capacity(tokens.len());
        let mut done = 0;
        for span in spans {
            out.extend_from_slice(&tokens[done..span.start]);
            done = span.end;
            let matched = &tokens[span];
            let written = joined_text(matched.iter().map(|token| (token.text.as_str(), token.space_after)));
            match self.rule(&written.chars().collect::<Vec<_>>()) {
                Some(special) => {
                    out.extend_from_slice(special);
                    if let (Some(new), Some(old)) = (out.last_mut(), matched.last()) {
                        new.space_after = old.space_after;
                    }
                }
                // the tokens match but the spaces between them do not
                None => out.extend_from_slice(matched),
            }
        }
        out.extend_from_slice(&tokens[done..]);
        out
    }

    fn find_phrase_spans(&self, tokens: &[Token]) -> Vec<Range<usize>> {
        let mut spans = Vec::new();
        for (start, token) in tokens.iter().enumerate() {
            for phrase in self.phrases.get(&token.text).into_iter().flatten() {
                let window = tokens.get(start..start + phrase.len());
                if window.is_some_and(|window| window.iter().map(|token| &token.text).eq(phrase)) {
                    spans.push(start..start + phrase.len());
                }
            }
        }
        spans
    }
}

/// `_filter_special_spans`: prefers longer spans, then earlier ones, and drops spans whose first or last
/// token is taken. (A dropped span still blocks its tokens, as in spaCy.)
fn select_spans(mut spans: Vec<Range<usize>>, token_count: usize) -> Vec<Range<usize>> {
    if spans.is_empty() {
        return spans;
    }
    spans.sort_by_key(|span| (std::cmp::Reverse(span.len()), span.start));
    let mut is_taken = vec![false; token_count];
    spans.retain(|span| {
        let is_free = !is_taken[span.start] && !is_taken[span.end - 1];
        is_taken[span.clone()].fill(true);
        is_free
    });
    spans.sort_by_key(|span| span.start);
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longer_spans_win_and_dropped_ones_still_block() {
        assert_eq!(select_spans(vec![0..2, 1..4, 4..5], 5), [1..4, 4..5]);
        // 2..4 loses to 0..3 but still takes token 3
        assert_eq!(select_spans(vec![0..3, 2..4, 3..4, 4..6], 6), [0..3, 4..6]);
    }
}
