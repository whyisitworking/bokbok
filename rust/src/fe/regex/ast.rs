//! The parse tree of a pattern: the same shape as the lists `re/_parser.py` builds.
use super::class::ClassItem;
use super::{syntax_error, Options};
use crate::error::Result;
use std::collections::BTreeMap;

/// The upper bound of a repeat without one, as in `*`. (`re` uses the same value.)
pub const UNBOUNDED: u32 = u32::MAX;

/// Nodes matched one after another.
pub type Sequence = Vec<Node>;

/// One item of a pattern. Characters are code points rather than `char`, because Python patterns may name
/// lone surrogates (which match nothing here).
#[derive(Clone, Debug)]
pub enum Node {
    Literal(u32),
    NotLiteral(u32),
    /// `.`
    Any,
    Class {
        negated: bool,
        items: Vec<ClassItem>,
    },
    At(Position),
    Branch(Vec<Sequence>),
    Group {
        /// The number of a capturing group.
        index: Option<usize>,
        /// Options switched inside the group, as in `(?i:...)`.
        flags: Option<FlagChange>,
        body: Sequence,
    },
    Repeat {
        min: u32,
        max: u32,
        greedy: bool,
        body: Sequence,
    },
    Look {
        behind: bool,
        negated: bool,
        body: Sequence,
    },
    Backreference(usize),
    /// `(?(1)yes|no)`
    Conditional {
        group: usize,
        yes: Sequence,
        no: Option<Sequence>,
    },
}

impl Node {
    /// Equality as Python compares parse tree items when it factors out common prefixes: composite nodes
    /// are never equal.
    pub fn is_same_item(&self, other: &Node) -> bool {
        match (self, other) {
            (Node::Literal(a), Node::Literal(b)) | (Node::NotLiteral(a), Node::NotLiteral(b)) => a == b,
            (Node::Any, Node::Any) => true,
            (Node::At(a), Node::At(b)) => a == b,
            (Node::Backreference(a), Node::Backreference(b)) => a == b,
            (Node::Class { negated: n, items: a }, Node::Class { negated: m, items: b }) => n == m && a == b,
            _ => false,
        }
    }
}

/// A condition on the current position. The parser writes `^` and `$` as the line positions, whatever the
/// flags; the compiler turns them into their text versions where MULTILINE is off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    /// `\A`, and `^` without MULTILINE
    TextStart,
    /// `^` with MULTILINE
    LineStart,
    /// `\Z`
    TextEnd,
    /// `$` without MULTILINE: the end, or just before a final newline
    LastLineEnd,
    /// `$` with MULTILINE
    LineEnd,
    /// `\b`
    WordBoundary,
    /// `\B`
    NotWordBoundary,
}

/// The flags an inline group such as `(?i)` or `(?i:...)` can name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlagSet {
    pub ignore_case: bool,
    pub multi_line: bool,
    pub dot_all: bool,
}

impl FlagSet {
    /// Adds the flag with this letter.
    pub fn insert(&mut self, letter: char) -> Result<()> {
        match letter {
            'i' => self.ignore_case = true,
            'm' => self.multi_line = true,
            's' => self.dot_all = true,
            'u' => {} // Unicode matching is the only mode
            'a' | 'L' | 't' | 'x' => return syntax_error(format!("flag (?{letter}) is not supported")),
            _ => return syntax_error("unknown flag"),
        }
        Ok(())
    }

    pub fn intersects(self, other: FlagSet) -> bool {
        (self.ignore_case && other.ignore_case)
            || (self.multi_line && other.multi_line)
            || (self.dot_all && other.dot_all)
    }
}

/// Flags switched on and off by an inline group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlagChange {
    pub on: FlagSet,
    pub off: FlagSet,
}

impl FlagChange {
    pub fn apply(self, options: Options) -> Options {
        let FlagChange { on, off } = self;
        Options {
            ignore_case: (options.ignore_case || on.ignore_case) && !off.ignore_case,
            multi_line: (options.multi_line || on.multi_line) && !off.multi_line,
            dot_all: (options.dot_all || on.dot_all) && !off.dot_all,
            dialect: options.dialect,
        }
    }
}

/// A parsed pattern.
pub struct Pattern {
    pub body: Sequence,
    /// The options, including those set by a leading `(?i)`.
    pub options: Options,
    pub group_names: BTreeMap<String, usize>,
    /// The width of every group; entry 0 stands for the whole pattern and is not used.
    pub group_widths: Vec<Width>,
}

/// The least and greatest number of characters something can match (saturating).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Width {
    pub min: u64,
    pub max: u64,
}

impl Width {
    const ONE: Width = Width { min: 1, max: 1 };

    /// The width of `sequence`, given the widths of the groups it may refer back to.
    pub fn of(sequence: &[Node], groups: &[Width]) -> Width {
        sequence.iter().map(|node| Self::of_node(node, groups)).fold(Width::default(), Self::then)
    }

    fn of_node(node: &Node, groups: &[Width]) -> Width {
        match node {
            Node::Literal(_) | Node::NotLiteral(_) | Node::Any | Node::Class { .. } => Width::ONE,
            Node::At(_) | Node::Look { .. } => Width::default(),
            Node::Branch(alternatives) => {
                alternatives.iter().map(|a| Self::of(a, groups)).reduce(Self::or).unwrap_or_default()
            }
            Node::Group { body, .. } => Self::of(body, groups),
            Node::Repeat { min, max, body, .. } => {
                let once = Self::of(body, groups);
                let max = if *max == UNBOUNDED { u64::MAX } else { u64::from(*max) };
                Width { min: once.min.saturating_mul(u64::from(*min)), max: once.max.saturating_mul(max) }
            }
            Node::Backreference(group) => groups.get(*group).copied().unwrap_or_default(),
            Node::Conditional { yes, no, .. } => {
                Self::of(yes, groups).or(no.as_ref().map_or(Width::default(), |no| Self::of(no, groups)))
            }
        }
    }

    fn then(self, next: Width) -> Width {
        Width { min: self.min.saturating_add(next.min), max: self.max.saturating_add(next.max) }
    }

    fn or(self, other: Width) -> Width {
        Width { min: self.min.min(other.min), max: self.max.max(other.max) }
    }
}
