//! Parse tree to program, following `re/_compiler.py`.
use super::ast::{Node, Pattern, Position, Sequence, Width};
use super::class::{case_variants, is_cased_code, lower_code, CharClass};
use super::first::{Analyzer, BranchTable, FirstSet};
use super::{syntax_error, Options};
use crate::error::Result;
use std::collections::BTreeMap;

/// Index of an instruction.
pub type Address = u32;

/// A test of a single character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// Any character but a newline
    AnyButNewline,
    Any,
    Literal(u32),
    NotLiteral(u32),
    /// Compares the lower case of the character with the operand
    LiteralIgnoringCase(u32),
    NotLiteralIgnoringCase(u32),
    /// Index into [`Program::classes`]
    Class(u32),
    /// Tests the lower case of the character
    ClassIgnoringCase(u32),
}

/// One instruction. Unless it says otherwise, execution continues with the next one.
#[derive(Clone, Copy, Debug)]
pub enum Instruction {
    Unit(Unit),
    At(Position),
    /// Stores the position: slot `2 * (g - 1)` is the start of group `g`, the next slot its end
    Mark(u32),
    /// Greedy or lazy repeat of a single-character item
    RepeatUnit {
        unit: Unit,
        min: u32,
        max: u32,
        greedy: bool,
    },
    /// Starts a repeat of what follows, up to the [`Until`](Self::Until) at `until`
    Repeat {
        min: u32,
        max: u32,
        until: Address,
    },
    /// Decides whether to run the innermost repeat's body again
    Until {
        greedy: bool,
    },
    /// Tries the alternatives in table `index` of [`Program::branches`]; each jumps to `end`
    Branch {
        index: u32,
        end: Address,
    },
    Jump(Address),
    /// Runs the code that follows, up to its `Success`, as a condition that starts `behind` characters
    /// back; continues at `next`
    Look {
        behind: u32,
        negated: bool,
        next: Address,
    },
    Backreference {
        group: u32,
        ignore_case: bool,
    },
    /// Continues at `otherwise` if the group is not set
    IfGroup {
        group: u32,
        otherwise: Address,
    },
    Success,
}

/// A compiled pattern.
pub struct Program {
    pub code: Vec<Instruction>,
    pub classes: Vec<CharClass>,
    pub branches: Vec<BranchTable>,
    pub group_count: usize,
    pub group_names: BTreeMap<String, usize>,
    /// No match is shorter than this.
    pub min_width: usize,
    /// The pattern starts with `^` or `\A`.
    pub is_anchored: bool,
    /// What a match can start with; `None` if that says nothing (it may be empty, or start with anything).
    pub first: Option<FirstSet>,
    /// Literal characters every match starts with.
    pub prefix: Vec<char>,
}

/// Compiles a parsed pattern.
pub fn compile(pattern: &Pattern) -> Result<Program> {
    let mut compiler =
        Compiler { group_widths: &pattern.group_widths, code: Vec::new(), classes: Vec::new(), branches: Vec::new() };
    compiler.sequence(&pattern.body, pattern.options)?;
    compiler.emit(Instruction::Success);
    let Compiler { code, classes, branches, .. } = compiler;
    let analyzer = Analyzer { code: &code, classes: &classes, branches: &branches };
    let first = FirstSet::of_code(&analyzer, 0);
    let branches = branches.iter().map(|starts| BranchTable::new(&analyzer, starts)).collect();
    let is_anchored = matches!(code.first(), Some(Instruction::At(Position::TextStart)));
    Ok(Program {
        prefix: literal_prefix(&code),
        code,
        classes,
        branches,
        group_count: pattern.group_widths.len() - 1,
        group_names: pattern.group_names.clone(),
        min_width: usize::try_from(Width::of(&pattern.body, &pattern.group_widths).min).unwrap_or(usize::MAX),
        is_anchored,
        first,
    })
}

fn literal_prefix(code: &[Instruction]) -> Vec<char> {
    let literal = |instruction: &Instruction| match instruction {
        Instruction::Unit(Unit::Literal(code)) => char::from_u32(*code),
        _ => None,
    };
    code.iter().map_while(literal).collect()
}

struct Compiler<'p> {
    group_widths: &'p [Width],
    code: Vec<Instruction>,
    classes: Vec<CharClass>,
    /// The start addresses of the alternatives of every branch.
    branches: Vec<Vec<Address>>,
}

impl Compiler<'_> {
    /// The address of the next instruction.
    fn here(&self) -> Address {
        self.code.len() as Address
    }

    fn emit(&mut self, instruction: Instruction) {
        self.code.push(instruction);
    }

    /// Emits a placeholder that [`patch`](Self::patch) replaces once the target address is known.
    fn reserve(&mut self) -> usize {
        self.code.push(Instruction::Success);
        self.code.len() - 1
    }

    fn patch(&mut self, at: usize, instruction: Instruction) {
        self.code[at] = instruction;
    }

    fn sequence(&mut self, sequence: &[Node], options: Options) -> Result<()> {
        sequence.iter().try_for_each(|node| self.node(node, options))
    }

    fn node(&mut self, node: &Node, options: Options) -> Result<()> {
        if let Some(unit) = self.unit(node, options) {
            self.emit(Instruction::Unit(unit));
            return Ok(());
        }
        match node {
            Node::Literal(_) | Node::NotLiteral(_) | Node::Any | Node::Class { .. } => {} // units
            Node::At(position) => self.emit(Instruction::At(match position {
                Position::LineStart if !options.multi_line => Position::TextStart,
                Position::LineEnd if !options.multi_line => Position::LastLineEnd,
                position => *position,
            })),
            Node::Branch(alternatives) => self.branch(alternatives, options)?,
            Node::Group { index, flags, body } => {
                let options = flags.map_or(options, |change| change.apply(options));
                match index {
                    Some(index) => {
                        let slot = 2 * (*index as u32 - 1);
                        self.emit(Instruction::Mark(slot));
                        self.sequence(body, options)?;
                        self.emit(Instruction::Mark(slot + 1));
                    }
                    None => self.sequence(body, options)?,
                }
            }
            Node::Repeat { min, max, greedy, body } => self.repeat(*min, *max, *greedy, body, options)?,
            Node::Look { behind, negated, body } => self.look(*behind, *negated, body, options)?,
            Node::Backreference(group) => {
                self.emit(Instruction::Backreference { group: *group as u32, ignore_case: options.ignore_case })
            }
            Node::Conditional { group, yes, no } => {
                let condition = self.reserve();
                self.sequence(yes, options)?;
                let otherwise = match no {
                    Some(no) => {
                        let jump = self.reserve();
                        let otherwise = self.here();
                        self.sequence(no, options)?;
                        self.patch(jump, Instruction::Jump(self.here()));
                        otherwise
                    }
                    None => self.here(),
                };
                self.patch(condition, Instruction::IfGroup { group: *group as u32, otherwise });
            }
        }
        Ok(())
    }

    /// The test for a node that always matches exactly one character.
    fn unit(&mut self, node: &Node, options: Options) -> Option<Unit> {
        match node {
            Node::Any if options.dot_all => Some(Unit::Any),
            Node::Any => Some(Unit::AnyButNewline),
            Node::Literal(code) => Some(self.literal(*code, false, options)),
            Node::NotLiteral(code) => Some(self.literal(*code, true, options)),
            Node::Class { negated, items } => {
                let (class, ignore_case) = CharClass::compile(*negated, items, options);
                Some(self.class(class, ignore_case))
            }
            Node::Group { index: None, flags, body } => match &body[..] {
                [node] => self.unit(node, flags.map_or(options, |change| change.apply(options))),
                _ => None,
            },
            _ => None,
        }
    }

    fn literal(&mut self, code: u32, negated: bool, options: Options) -> Unit {
        if !options.ignore_case || !is_cased_code(code) {
            return if negated { Unit::NotLiteral(code) } else { Unit::Literal(code) };
        }
        let lower = lower_code(code);
        match &case_variants(lower)[..] {
            [_] if negated => Unit::NotLiteralIgnoringCase(lower),
            [_] => Unit::LiteralIgnoringCase(lower),
            variants => self.class(CharClass::of_codes(negated, variants), true),
        }
    }

    fn class(&mut self, class: CharClass, ignore_case: bool) -> Unit {
        let index = self.classes.len() as u32;
        self.classes.push(class);
        if ignore_case {
            Unit::ClassIgnoringCase(index)
        } else {
            Unit::Class(index)
        }
    }

    fn repeat(&mut self, min: u32, max: u32, greedy: bool, body: &[Node], options: Options) -> Result<()> {
        if let [node] = body {
            if let Some(unit) = self.unit(node, options) {
                self.emit(Instruction::RepeatUnit { unit, min, max, greedy });
                return Ok(());
            }
        }
        let start = self.reserve();
        self.sequence(body, options)?;
        self.patch(start, Instruction::Repeat { min, max, until: self.here() });
        self.emit(Instruction::Until { greedy });
        Ok(())
    }

    fn look(&mut self, behind: bool, negated: bool, body: &[Node], options: Options) -> Result<()> {
        let width = if behind { Width::of(body, self.group_widths) } else { Width::default() };
        if width.min != width.max {
            return syntax_error("look-behind requires fixed-width pattern");
        }
        let Ok(behind) = u32::try_from(width.min) else {
            return syntax_error("looks too much behind");
        };
        let start = self.reserve();
        self.sequence(body, options)?;
        self.emit(Instruction::Success);
        self.patch(start, Instruction::Look { behind, negated, next: self.here() });
        Ok(())
    }

    fn branch(&mut self, alternatives: &[Sequence], options: Options) -> Result<()> {
        // nested branches take the following indices
        let index = self.branches.len();
        self.branches.push(Vec::with_capacity(alternatives.len()));
        let branch = self.reserve();
        let mut jumps = Vec::with_capacity(alternatives.len());
        for alternative in alternatives {
            let start = self.here();
            self.branches[index].push(start);
            self.sequence(alternative, options)?;
            jumps.push(self.reserve());
        }
        let end = self.here();
        self.patch(branch, Instruction::Branch { index: index as u32, end });
        jumps.into_iter().for_each(|jump| self.patch(jump, Instruction::Jump(end)));
        Ok(())
    }
}
