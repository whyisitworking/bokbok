//! The parse tree of a pattern: the same shape as the lists `re/_parser.py` builds.
use super::class::ClassItem;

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
}

impl Node {
    /// Equality as Python compares parse tree items when it factors out common prefixes: composite nodes
    /// are never equal.
    pub fn is_same_item(&self, other: &Node) -> bool {
        match (self, other) {
            (Node::Literal(a), Node::Literal(b)) | (Node::NotLiteral(a), Node::NotLiteral(b)) => a == b,
            (Node::Any, Node::Any) => true,
            (Node::At(a), Node::At(b)) => a == b,
            (Node::Class { negated: n, items: a }, Node::Class { negated: m, items: b }) => n == m && a == b,
            _ => false,
        }
    }
}

/// A condition on the current position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    /// `^` and `\A`
    TextStart,
    /// `\Z`
    TextEnd,
    /// `$`: the end, or just before a final newline
    LastLineEnd,
    /// `\b`
    WordBoundary,
    /// `\B`
    NotWordBoundary,
}

/// A parsed pattern.
pub struct Pattern {
    pub body: Sequence,
    pub ignore_case: bool,
    /// The number of capturing groups.
    pub group_count: usize,
}

/// The least and greatest number of characters something can match (saturating).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Width {
    pub min: u64,
    pub max: u64,
}

impl Width {
    const ONE: Width = Width { min: 1, max: 1 };

    /// The width of `sequence`.
    pub fn of(sequence: &[Node]) -> Width {
        sequence.iter().map(Self::of_node).fold(Width::default(), Self::then)
    }

    fn of_node(node: &Node) -> Width {
        match node {
            Node::Literal(_) | Node::NotLiteral(_) | Node::Any | Node::Class { .. } => Width::ONE,
            Node::At(_) | Node::Look { .. } => Width::default(),
            Node::Branch(alternatives) => alternatives.iter().map(|a| Self::of(a)).reduce(Self::or).unwrap_or_default(),
            Node::Group { body, .. } => Self::of(body),
            Node::Repeat { min, max, body, .. } => {
                let once = Self::of(body);
                let max = if *max == UNBOUNDED { u64::MAX } else { u64::from(*max) };
                Width { min: once.min.saturating_mul(u64::from(*min)), max: once.max.saturating_mul(max) }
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
