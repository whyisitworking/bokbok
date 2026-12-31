//! Pattern text to parse tree, as `re/_parser.py`, for the syntax that the front end's patterns use. Any other is an
//! error.
use super::ast::{Node, Pattern, Position, Sequence, UNBOUNDED};
use super::class::{Category, ClassItem};
use super::{syntax_error, Dialect, Options};
use crate::error::Result;

/// Parsing, compiling and analysing recurse once per nested group, so nesting is limited. (Matching does
/// not recurse.)
const MAX_NESTING: usize = 200;

/// Parses a whole pattern.
pub fn parse(source: &[char], options: Options) -> Result<Pattern> {
    // spaCy asks for Unicode matching in one of its patterns. There is no other mode here.
    let source = source.strip_prefix(&['(', '?', 'u', ')']).unwrap_or(source);
    let mut parser = Parser { source, position: 0, dialect: options.dialect, group_count: 0 };
    let body = parser.alternation(0)?;
    if parser.peek().is_some() {
        return syntax_error("unbalanced parenthesis");
    }
    Ok(Pattern { body, ignore_case: options.ignore_case, group_count: parser.group_count })
}

struct Parser<'p> {
    source: &'p [char],
    position: usize,
    dialect: Dialect,
    /// Capturing groups so far.
    group_count: usize,
}

impl Parser<'_> {
    // ---- reading ----

    fn peek(&self) -> Option<char> {
        self.source.get(self.position).copied()
    }

    fn eat(&mut self, expected: char) -> bool {
        self.eat_if(|c| c == expected).is_some()
    }

    fn eat_if(&mut self, accept: impl Fn(char) -> bool) -> Option<char> {
        let c = self.peek().filter(|&c| accept(c))?;
        self.position += 1;
        Some(c)
    }

    /// The next character, or an error at the end of the pattern.
    fn next(&mut self, missing: &str) -> Result<char> {
        match self.eat_if(|_| true) {
            Some(c) => Ok(c),
            None => syntax_error(missing),
        }
    }

    /// Reads a non-empty name up to `terminator`.
    fn name(&mut self, terminator: char) -> Result<String> {
        let mut name = String::new();
        loop {
            match self.next("missing terminator, unterminated name")? {
                c if c == terminator => break,
                c => name.push(c),
            }
        }
        if name.is_empty() {
            return syntax_error("missing name");
        }
        Ok(name)
    }

    // ---- sequences and branches ----

    fn alternation(&mut self, depth: usize) -> Result<Sequence> {
        if depth > MAX_NESTING {
            return syntax_error("pattern nested too deeply");
        }
        let mut alternatives = vec![self.sequence(depth)?];
        while self.eat('|') {
            alternatives.push(self.sequence(depth)?);
        }
        Ok(if alternatives.len() == 1 { alternatives.remove(0) } else { simplify_branch(alternatives) })
    }

    /// Parses up to the next `|`, `)` or the end.
    fn sequence(&mut self, depth: usize) -> Result<Sequence> {
        let mut sequence = Sequence::new();
        while let Some(c) = self.eat_if(|c| !matches!(c, '|' | ')')) {
            match c {
                '\\' => sequence.push(self.escape()?),
                '[' => sequence.push(self.class()?),
                '(' => sequence.push(self.group(depth)?),
                '.' => sequence.push(Node::Any),
                '^' => sequence.push(Node::At(Position::TextStart)),
                '$' => sequence.push(Node::At(Position::LastLineEnd)),
                '*' => self.repeat(&mut sequence, 0, UNBOUNDED)?,
                '+' => self.repeat(&mut sequence, 1, UNBOUNDED)?,
                '?' => self.repeat(&mut sequence, 0, 1)?,
                '{' => match self.counts()? {
                    Some((min, max)) => self.repeat(&mut sequence, min, max)?,
                    None => sequence.push(Node::Literal('{'.into())),
                },
                _ => sequence.push(Node::Literal(c.into())),
            }
        }
        Ok(sequence.into_iter().flat_map(unwrap_plain_group).collect())
    }

    // ---- repeats ----

    /// Parses the rest of `{m}`, `{m,}`, `{,n}` or `{m,n}`; anything else makes the `{` a literal.
    fn counts(&mut self) -> Result<Option<(u32, u32)>> {
        if self.peek() == Some('}') {
            return Ok(None);
        }
        let start = self.position;
        let min = self.count();
        let max = if self.eat(',') { self.count() } else { min };
        if !self.eat('}') {
            self.position = start;
            return Ok(None);
        }
        let to_count = |count: Option<u64>, default| match count.map(u32::try_from) {
            None => Ok(default),
            Some(Ok(count)) if count != UNBOUNDED => Ok(count),
            _ => syntax_error("the repetition number is too large"),
        };
        let (min, max) = (to_count(min, 0)?, to_count(max, UNBOUNDED)?);
        if max < min {
            return syntax_error("min repeat greater than max repeat");
        }
        Ok(Some((min, max)))
    }

    /// A decimal number (saturating), if there is one.
    fn count(&mut self) -> Option<u64> {
        let mut count = None;
        while let Some(digit) = self.peek().and_then(|c| c.to_digit(10)) {
            self.position += 1;
            count = Some(count.unwrap_or(0u64).saturating_mul(10).saturating_add(digit.into()));
        }
        count
    }

    /// Turns the last item of `sequence` into a repeat of itself.
    fn repeat(&mut self, sequence: &mut Sequence, min: u32, max: u32) -> Result<()> {
        let body = match sequence.pop() {
            None | Some(Node::At(_)) => return syntax_error("nothing to repeat"),
            Some(Node::Repeat { .. }) => return syntax_error("multiple repeat"),
            Some(item) => unwrap_plain_group(item),
        };
        let greedy = !self.eat('?');
        if greedy && self.peek() == Some('+') {
            return syntax_error("possessive quantifiers are not supported");
        }
        sequence.push(Node::Repeat { min, max, greedy, body });
        Ok(())
    }

    // ---- groups ----

    /// Parses the rest of a `(...)`.
    fn group(&mut self, depth: usize) -> Result<Node> {
        if !self.eat('?') {
            self.group_count += 1;
            let index = Some(self.group_count);
            return Ok(Node::Group { index, body: self.group_body(depth)? });
        }
        let is_behind = self.eat('<');
        match self.next("unexpected end of pattern")? {
            ':' if !is_behind => Ok(Node::Group { index: None, body: self.group_body(depth)? }),
            c @ ('=' | '!') => Ok(Node::Look { behind: is_behind, negated: c == '!', body: self.group_body(depth)? }),
            // named groups, flags, conditions, comments and atomic groups
            c => syntax_error(format!("(?{}{c} is not supported", if is_behind { "<" } else { "" })),
        }
    }

    fn group_body(&mut self, depth: usize) -> Result<Sequence> {
        let body = self.alternation(depth + 1)?;
        if self.eat(')') {
            Ok(body)
        } else {
            syntax_error("missing ), unterminated subpattern")
        }
    }

    // ---- escapes and classes ----

    /// The escapes that mean the same inside and outside `[...]`.
    fn shared_escape(&mut self, c: char) -> Result<Option<ClassItem>> {
        let digit = match self.dialect {
            Dialect::Re => Category::Digit,
            Dialect::Regex => Category::RegexDigit,
        };
        let category = |category, negated| ClassItem::Category { category, negated };
        Ok(Some(match c {
            'a' => ClassItem::Literal(0x07),
            'f' => ClassItem::Literal(0x0C),
            'n' => ClassItem::Literal('\n'.into()),
            'r' => ClassItem::Literal('\r'.into()),
            't' => ClassItem::Literal('\t'.into()),
            'v' => ClassItem::Literal(0x0B),
            'd' | 'D' => category(digit, c == 'D'),
            's' | 'S' => category(Category::Space, c == 'S'),
            'w' | 'W' => category(Category::Word, c == 'W'),
            'p' | 'P' if self.dialect == Dialect::Regex => category(self.property()?, c == 'P'),
            'x' => ClassItem::Literal(self.hex_escape(2)?),
            'u' => ClassItem::Literal(self.hex_escape(4)?),
            'U' => ClassItem::Literal(self.hex_escape(8)?),
            _ => return Ok(None),
        }))
    }

    /// The `{..}` of `\p{..}`.
    fn property(&mut self) -> Result<Category> {
        if !self.eat('{') {
            return syntax_error("missing { after \\p");
        }
        match self.name('}')?.as_str() {
            "L" | "Letter" => Ok(Category::Letter),
            "Lu" | "Uppercase_Letter" => Ok(Category::UppercaseLetter),
            "Ll" | "Lowercase_Letter" => Ok(Category::LowercaseLetter),
            name => syntax_error(format!("unsupported property \\p{{{name}}}")),
        }
    }

    fn hex_escape(&mut self, len: usize) -> Result<u32> {
        let mut code = 0;
        for _ in 0..len {
            let Some(digit) = self.eat_if(|c| c.is_ascii_hexdigit()).and_then(|c| c.to_digit(16)) else {
                return syntax_error("incomplete escape");
            };
            code = code * 16 + digit;
        }
        if code > char::MAX.into() {
            return syntax_error("escape out of range");
        }
        Ok(code)
    }

    /// The rest of an escape outside `[...]`.
    fn escape(&mut self) -> Result<Node> {
        let c = self.next("bad escape (end of pattern)")?;
        if let Some(item) = self.shared_escape(c)? {
            return Ok(match item {
                ClassItem::Literal(code) => Node::Literal(code),
                item => Node::Class { negated: false, items: vec![item] },
            });
        }
        match c {
            'A' => Ok(Node::At(Position::TextStart)),
            'Z' => Ok(Node::At(Position::TextEnd)),
            'b' => Ok(Node::At(Position::WordBoundary)),
            'B' => Ok(Node::At(Position::NotWordBoundary)),
            '0'..='9' => syntax_error("back-references and octal escapes are not supported"),
            _ if c.is_ascii_alphabetic() => syntax_error(format!("bad escape \\{c}")),
            _ => Ok(Node::Literal(c.into())),
        }
    }

    /// The rest of a `[...]`.
    fn class(&mut self) -> Result<Node> {
        const UNTERMINATED: &str = "unterminated character set";
        let negated = self.eat('^');
        let mut items: Vec<ClassItem> = Vec::new();
        loop {
            let c = self.next(UNTERMINATED)?;
            // a leading ']' is a literal
            if c == ']' && !items.is_empty() {
                break;
            }
            let first = self.class_item(c)?;
            if !self.eat('-') {
                items.push(first);
                continue;
            }
            let c = self.next(UNTERMINATED)?;
            if c == ']' {
                items.extend([first, ClassItem::Literal('-'.into())]);
                break;
            }
            match (first, self.class_item(c)?) {
                (ClassItem::Literal(first), ClassItem::Literal(last)) if first <= last => {
                    items.push(ClassItem::Range(first, last));
                }
                _ => return syntax_error("bad character range"),
            }
        }
        remove_duplicates(&mut items);
        Ok(match items[..] {
            [ClassItem::Literal(code)] if negated => Node::NotLiteral(code),
            [ClassItem::Literal(code)] => Node::Literal(code),
            _ => Node::Class { negated, items },
        })
    }

    /// One member of a `[...]` that starts with `c`: a character or an escape.
    fn class_item(&mut self, c: char) -> Result<ClassItem> {
        if c != '\\' {
            return Ok(ClassItem::Literal(c.into()));
        }
        let c = self.next("unterminated character set")?;
        if let Some(item) = self.shared_escape(c)? {
            return Ok(item);
        }
        match c {
            'b' => Ok(ClassItem::Literal(0x08)),
            '0'..='9' => syntax_error("octal escapes are not supported"),
            _ if c.is_ascii_alphanumeric() => syntax_error(format!("bad escape \\{c}")),
            _ => Ok(ClassItem::Literal(c.into())),
        }
    }
}

/// The contents of a group that does not capture; any other node as it is.
fn unwrap_plain_group(node: Node) -> Sequence {
    match node {
        Node::Group { index: None, body } => body,
        node => vec![node],
    }
}

fn remove_duplicates(items: &mut Vec<ClassItem>) {
    let mut unique = Vec::with_capacity(items.len());
    for item in items.drain(..) {
        if !unique.contains(&item) {
            unique.push(item);
        }
    }
    *items = unique;
}

/// `re`'s rewrites of `a|b|c`: a common prefix moves in front of the branch, and a branch of single
/// characters becomes a set.
fn simplify_branch(mut alternatives: Vec<Sequence>) -> Sequence {
    let mut sequence = Sequence::new();
    while let Some(prefix) = common_first_item(&alternatives) {
        sequence.push(prefix);
        for alternative in &mut alternatives {
            alternative.remove(0);
        }
    }
    sequence.push(match merged_class(&alternatives) {
        Some(items) => Node::Class { negated: false, items },
        None => Node::Branch(alternatives),
    });
    sequence
}

fn common_first_item(alternatives: &[Sequence]) -> Option<Node> {
    let (first, others) = alternatives.split_first()?;
    let prefix = first.first()?;
    let is_common = others.iter().all(|other| other.first().is_some_and(|node| node.is_same_item(prefix)));
    is_common.then(|| prefix.clone())
}

fn merged_class(alternatives: &[Sequence]) -> Option<Vec<ClassItem>> {
    let mut merged = Vec::new();
    for alternative in alternatives {
        match &alternative[..] {
            [Node::Literal(code)] => merged.push(ClassItem::Literal(*code)),
            [Node::Class { negated: false, items }] => merged.extend_from_slice(items),
            _ => return None,
        }
    }
    remove_duplicates(&mut merged);
    Some(merged)
}
