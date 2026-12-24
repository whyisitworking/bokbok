//! Pattern text to parse tree, as `re/_parser.py`.
use super::ast::{FlagChange, FlagSet, Node, Pattern, Position, Sequence, Width, UNBOUNDED};
use super::class::{Category, ClassItem};
use super::{syntax_error, Dialect, Options};
use crate::error::Result;
use crate::fe::unicode;
use std::collections::BTreeMap;

/// Parsing, compiling and analysing recurse once per nested group, so nesting is limited. (Matching does
/// not recurse.)
const MAX_NESTING: usize = 200;

/// Parses a whole pattern.
pub fn parse(source: &[char], options: Options) -> Result<Pattern> {
    let mut parser = Parser {
        source,
        position: 0,
        options,
        groups: vec![GroupState { width: Width::default(), is_open: false }],
        names: BTreeMap::new(),
    };
    let body = parser.alternation(0)?;
    if parser.peek().is_some() {
        return syntax_error("unbalanced parenthesis");
    }
    Ok(Pattern {
        body,
        options: parser.options,
        group_names: parser.names,
        group_widths: parser.groups.into_iter().map(|group| group.width).collect(),
    })
}

/// Whether `name` can name a group. (Close to `str.isidentifier`: letters, underscores, and digits after
/// the first character.)
pub fn is_identifier(name: &str) -> bool {
    let is_start = |c| c == '_' || unicode::is_alpha(c);
    name.starts_with(is_start) && name.chars().all(|c| is_start(c) || unicode::is_decimal(c))
}

struct GroupState {
    width: Width,
    is_open: bool,
}

struct Parser<'p> {
    source: &'p [char],
    position: usize,
    options: Options,
    /// Entry 0 stands for the whole pattern.
    groups: Vec<GroupState>,
    names: BTreeMap<String, usize>,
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

    fn expect_group_end(&mut self) -> Result<()> {
        if self.eat(')') {
            Ok(())
        } else {
            syntax_error("missing ), unterminated subpattern")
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
            return syntax_error("missing group name");
        }
        Ok(name)
    }

    /// Reads up to `max_len` digits below `radix`: their value and how many there were.
    fn digits(&mut self, radix: u32, max_len: usize) -> (u32, usize) {
        let (mut value, mut len) = (0, 0);
        while len < max_len {
            let Some(digit) = self.peek().and_then(|c| c.to_digit(radix)) else { break };
            value = value * radix + digit;
            len += 1;
            self.position += 1;
        }
        (value, len)
    }

    // ---- sequences and branches ----

    fn alternation(&mut self, depth: usize) -> Result<Sequence> {
        if depth > MAX_NESTING {
            return syntax_error("pattern nested too deeply");
        }
        let mut alternatives = vec![self.sequence(depth, depth == 0)?];
        while self.eat('|') {
            alternatives.push(self.sequence(depth, false)?);
        }
        Ok(if alternatives.len() == 1 { alternatives.remove(0) } else { simplify_branch(alternatives) })
    }

    /// Parses up to the next `|`, `)` or the end. `may_set_flags`: `(?i)` is allowed as the first item.
    fn sequence(&mut self, depth: usize, may_set_flags: bool) -> Result<Sequence> {
        let mut sequence = Sequence::new();
        while let Some(c) = self.eat_if(|c| !matches!(c, '|' | ')')) {
            match c {
                '\\' => sequence.push(self.escape()?),
                '[' => sequence.push(self.class()?),
                '(' => {
                    let may_set_flags = may_set_flags && sequence.is_empty();
                    sequence.extend(self.group(depth, may_set_flags)?);
                }
                '.' => sequence.push(Node::Any),
                '^' => sequence.push(Node::At(Position::LineStart)),
                '$' => sequence.push(Node::At(Position::LineEnd)),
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

    /// Parses the rest of a `(...)`; comments and global flags leave no node.
    fn group(&mut self, depth: usize, may_set_flags: bool) -> Result<Option<Node>> {
        if !self.eat('?') {
            return self.capturing_group(depth, None).map(Some);
        }
        let node = match self.next("unexpected end of pattern")? {
            'P' => self.python_extension(depth)?,
            ':' => self.scoped_group(depth, None)?,
            '#' => {
                while self.next("missing ), unterminated comment")? != ')' {}
                return Ok(None);
            }
            '=' => self.look(depth, false, false)?,
            '!' => self.look(depth, false, true)?,
            '<' => match self.next("unexpected end of pattern")? {
                '=' => self.look(depth, true, false)?,
                '!' => self.look(depth, true, true)?,
                _ => return syntax_error("unknown extension ?<"),
            },
            '(' => self.conditional(depth)?,
            '>' => return syntax_error("atomic groups are not supported"),
            c if c == '-' || c.is_ascii_alphabetic() => {
                let (change, is_global) = self.inline_flags(c)?;
                if !is_global {
                    let change = Some(change).filter(|&change| change != FlagChange::default());
                    self.scoped_group(depth, change)?
                } else if may_set_flags {
                    self.options = change.apply(self.options);
                    return Ok(None);
                } else {
                    return syntax_error("global flags not at the start of the expression");
                }
            }
            c => return syntax_error(format!("unknown extension ?{c}")),
        };
        Ok(Some(node))
    }

    /// `(...)` or `(?P<name>...)`
    fn capturing_group(&mut self, depth: usize, name: Option<String>) -> Result<Node> {
        let index = self.groups.len();
        if let Some(name) = name {
            if self.names.insert(name, index).is_some() {
                return syntax_error("redefinition of group name");
            }
        }
        self.groups.push(GroupState { width: Width::default(), is_open: true });
        let body = self.alternation(depth + 1)?;
        self.expect_group_end()?;
        self.groups[index] = GroupState { width: self.width(&body), is_open: false };
        Ok(Node::Group { index: Some(index), flags: None, body })
    }

    /// `(?:...)` or `(?i:...)`
    fn scoped_group(&mut self, depth: usize, flags: Option<FlagChange>) -> Result<Node> {
        let body = self.alternation(depth + 1)?;
        self.expect_group_end()?;
        Ok(Node::Group { index: None, flags, body })
    }

    /// `(?P<name>...)` or `(?P=name)`
    fn python_extension(&mut self, depth: usize) -> Result<Node> {
        if self.eat('<') {
            let name = self.name('>')?;
            if !is_identifier(&name) {
                return syntax_error("bad character in group name");
            }
            self.capturing_group(depth, Some(name))
        } else if self.eat('=') {
            let name = self.name(')')?;
            let group = self.group_named(&name)?;
            self.backreference(group)
        } else {
            syntax_error("unknown extension ?P")
        }
    }

    fn look(&mut self, depth: usize, behind: bool, negated: bool) -> Result<Node> {
        let body = self.alternation(depth + 1)?;
        self.expect_group_end()?;
        Ok(Node::Look { behind, negated, body })
    }

    /// `(?(group)yes|no)`
    fn conditional(&mut self, depth: usize) -> Result<Node> {
        let name = self.name(')')?;
        let group = if is_identifier(&name) {
            self.group_named(&name)?
        } else if name.bytes().all(|b| b.is_ascii_digit()) {
            name.parse().unwrap_or(usize::MAX)
        } else {
            return syntax_error("bad character in group name");
        };
        if group == 0 {
            return syntax_error("bad group number");
        }
        if depth >= MAX_NESTING {
            return syntax_error("pattern nested too deeply");
        }
        let yes = self.sequence(depth + 1, false)?;
        let no = if self.eat('|') { Some(self.sequence(depth + 1, false)?) } else { None };
        if self.peek() == Some('|') {
            return syntax_error("conditional backref with more than two branches");
        }
        self.expect_group_end()?;
        // the group may be defined inside the branches
        if group >= self.groups.len() {
            return syntax_error("invalid group reference");
        }
        Ok(Node::Conditional { group, yes, no })
    }

    /// Parses the letters of `(?ims-ims:` or `(?ims)`; `first` was already read. The second value is true
    /// for the global form without a group.
    fn inline_flags(&mut self, first: char) -> Result<(FlagChange, bool)> {
        let mut change = FlagChange::default();
        let mut c = first;
        while !matches!(c, ')' | '-' | ':') {
            change.on.insert(c)?;
            c = self.next("missing -, : or )")?;
        }
        if c == ')' {
            return Ok((change, true));
        }
        if c == '-' {
            let mut off = FlagSet::default();
            c = self.next("missing flag")?;
            loop {
                if c == 'u' {
                    return syntax_error("cannot turn off flag 'u'");
                }
                off.insert(c)?;
                c = self.next("missing :")?;
                if c == ':' {
                    break;
                }
            }
            change.off = off;
        }
        if change.on.intersects(change.off) {
            return syntax_error("bad inline flags: flag turned on and off");
        }
        Ok((change, false))
    }

    fn group_named(&self, name: &str) -> Result<usize> {
        match self.names.get(name) {
            Some(&group) => Ok(group),
            None => syntax_error(format!("unknown group name {name}")),
        }
    }

    fn backreference(&self, group: usize) -> Result<Node> {
        match self.groups.get(group) {
            None => syntax_error(format!("invalid group reference {group}")),
            Some(state) if state.is_open => syntax_error("cannot refer to an open group"),
            Some(_) => Ok(Node::Backreference(group)),
        }
    }

    fn width(&self, sequence: &[Node]) -> Width {
        let widths: Vec<Width> = self.groups.iter().map(|group| group.width).collect();
        Width::of(sequence, &widths)
    }

    // ---- escapes and classes ----

    /// The escapes that mean the same inside and outside `[...]`.
    fn shared_escape(&mut self, c: char) -> Result<Option<ClassItem>> {
        let digit = match self.options.dialect {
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
            'p' | 'P' if self.options.dialect == Dialect::Regex => category(self.property()?, c == 'P'),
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
        match self.digits(16, len) {
            (code, read) if read == len && code <= char::MAX.into() => Ok(code),
            _ => syntax_error("incomplete or out of range escape"),
        }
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
            '0' => Ok(Node::Literal(self.digits(8, 2).0)),
            '1'..='9' => self.numeric_escape(),
            _ if c.is_ascii_alphabetic() => syntax_error(format!("bad escape \\{c}")),
            _ => Ok(Node::Literal(c.into())),
        }
    }

    /// `\1` to `\99`, or three octal digits. The first digit was already read.
    fn numeric_escape(&mut self) -> Result<Node> {
        self.position -= 1;
        let start = self.position;
        if let (code, 3) = self.digits(8, 3) {
            return octal_literal(code).map(Node::Literal);
        }
        self.position = start;
        let (group, _) = self.digits(10, 2);
        self.backreference(group as usize)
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
            '0'..='7' => {
                self.position -= 1;
                octal_literal(self.digits(8, 3).0).map(ClassItem::Literal)
            }
            _ if c.is_ascii_alphanumeric() => syntax_error(format!("bad escape \\{c}")),
            _ => Ok(ClassItem::Literal(c.into())),
        }
    }
}

fn octal_literal(code: u32) -> Result<u32> {
    if code > 0o377 {
        return syntax_error("octal escape value outside of range 0-0o377");
    }
    Ok(code)
}

/// The contents of a group that neither captures nor changes flags; any other node as it is.
fn unwrap_plain_group(node: Node) -> Sequence {
    match node {
        Node::Group { index: None, flags: None, body } => body,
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
