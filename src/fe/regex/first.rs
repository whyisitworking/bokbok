//! First-character analysis: which characters a match, or one alternative of a branch, can start with.
//!
//! The matcher uses it to skip start positions and alternatives that must fail. It changes nothing but
//! speed, which it does a lot for spaCy's patterns with their hundreds of alternatives.
use super::class::{merge_ranges, ranges_contain, AsciiSet, CharClass, CodeRange};
use super::compile::{Address, Instruction, Unit};
use std::ops::Range;

const MAX_CODE: u32 = char::MAX as u32;

/// Whether `unit` accepts `c`.
#[inline]
pub fn unit_accepts(classes: &[CharClass], unit: Unit, c: char) -> bool {
    use crate::fe::unicode::re_lower;
    match unit {
        Unit::AnyButNewline => c != '\n',
        Unit::Any => true,
        Unit::Literal(code) => c as u32 == code,
        Unit::NotLiteral(code) => c as u32 != code,
        Unit::LiteralIgnoringCase(code) => re_lower(c) as u32 == code,
        Unit::NotLiteralIgnoringCase(code) => re_lower(c) as u32 != code,
        Unit::Class(index) => classes[index as usize].contains(c),
        Unit::ClassIgnoringCase(index) => classes[index as usize].contains(re_lower(c)),
    }
}

/// A set of possible first characters.
#[derive(Clone, Debug, Default)]
pub struct FirstSet {
    /// Sorted and disjoint once the analysis is done.
    ranges: Vec<CodeRange>,
    /// Tests that cannot be written as a few ranges.
    units: Vec<Unit>,
    ascii: AsciiSet,
}

/// What the code from some address on can start with.
struct Analysis {
    /// `None`: any character.
    first: Option<FirstSet>,
    /// Whether that code can match without consuming a character.
    is_nullable: bool,
}

impl FirstSet {
    /// What a match of the code at `start` can start with, or `None` if that rules nothing out.
    pub fn of_code(analyzer: &Analyzer, start: Address) -> Option<FirstSet> {
        let analysis = analyzer.analyze(start);
        let mut set = analysis.first.filter(|_| !analysis.is_nullable)?;
        merge_ranges(&mut set.ranges);
        set.ascii = AsciiSet::from_fn(|c| set.contains_slow(analyzer.classes, c));
        Some(set)
    }

    #[inline]
    pub fn contains(&self, classes: &[CharClass], c: char) -> bool {
        self.ascii.get(c).unwrap_or_else(|| self.contains_slow(classes, c))
    }

    fn contains_slow(&self, classes: &[CharClass], c: char) -> bool {
        ranges_contain(&self.ranges, c as u32) || self.units.iter().any(|&unit| unit_accepts(classes, unit, c))
    }

    fn add(&mut self, classes: &[CharClass], unit: Unit) {
        match unit {
            Unit::Any => self.ranges.push((0, MAX_CODE)),
            Unit::AnyButNewline => self.add_all_but('\n'.into()),
            Unit::Literal(code) => self.ranges.push((code, code)),
            Unit::NotLiteral(code) => self.add_all_but(code),
            Unit::Class(index) => match classes[index as usize].as_ranges() {
                Some(ranges) => self.ranges.extend_from_slice(ranges),
                None => self.units.push(unit),
            },
            _ => self.units.push(unit),
        }
    }

    fn add_all_but(&mut self, code: u32) {
        if code > 0 {
            self.ranges.push((0, code - 1));
        }
        if code < MAX_CODE {
            self.ranges.push((code + 1, MAX_CODE));
        }
    }
}

/// The parts of a program that the analysis reads.
pub struct Analyzer<'p> {
    pub code: &'p [Instruction],
    pub classes: &'p [CharClass],
    /// The start addresses of the alternatives of every branch.
    pub branches: &'p [Vec<Address>],
}

impl Analyzer<'_> {
    /// Follows the code from `address` to the end of its sequence, or to the first character it must
    /// consume.
    fn analyze(&self, mut address: Address) -> Analysis {
        let mut first = Some(FirstSet::default());
        loop {
            let mut is_nullable = true;
            address = match self.code[address as usize] {
                Instruction::Unit(unit) => {
                    self.add_unit(&mut first, unit);
                    is_nullable = false;
                    address
                }
                Instruction::RepeatUnit { unit, min, max, .. } => {
                    if max > 0 {
                        self.add_unit(&mut first, unit);
                        is_nullable = min == 0;
                    }
                    address + 1
                }
                Instruction::Repeat { min, max, until } => {
                    if max > 0 {
                        let body_is_nullable = self.merge(&mut first, address + 1);
                        is_nullable = min == 0 || body_is_nullable;
                    }
                    until + 1
                }
                Instruction::Branch { index, end } => {
                    is_nullable = false;
                    for &start in &self.branches[index as usize] {
                        is_nullable |= self.merge(&mut first, start);
                    }
                    end
                }
                Instruction::Mark(_) | Instruction::At(_) => address + 1,
                Instruction::Look { next, .. } => next,
                Instruction::Backreference { .. } | Instruction::IfGroup { .. } => {
                    return Analysis { first: None, is_nullable: true };
                }
                Instruction::Jump(_) | Instruction::Until { .. } | Instruction::Success => {
                    return Analysis { first, is_nullable: true };
                }
            };
            if !is_nullable {
                return Analysis { first, is_nullable };
            }
        }
    }

    fn add_unit(&self, first: &mut Option<FirstSet>, unit: Unit) {
        match first {
            Some(set) if unit != Unit::Any => set.add(self.classes, unit),
            _ => *first = None,
        }
    }

    /// Adds what the code at `address` can start with; returns whether that code is nullable.
    fn merge(&self, first: &mut Option<FirstSet>, address: Address) -> bool {
        let Analysis { first: other, is_nullable } = self.analyze(address);
        match (first.as_mut(), other) {
            (Some(set), Some(other)) => {
                set.ranges.extend(other.ranges);
                for unit in other.units {
                    if !set.units.contains(&unit) {
                        set.units.push(unit);
                    }
                }
            }
            _ => *first = None,
        }
        is_nullable
    }
}

/// One alternative of a branch.
pub struct Alternative {
    pub start: Address,
    /// The characters it can start with, if they have to be tested when matching because they do not come
    /// as ranges.
    pub guard: Option<FirstSet>,
}

/// The alternatives of a branch and, for every next character, those worth trying.
pub struct BranchTable {
    alternatives: Vec<Alternative>,
    /// Candidate lists for all cases, one after another; each in pattern order.
    candidates: Vec<u32>,
    /// Code points are cut into segments with the same candidates; these are the segments' first codes.
    segment_starts: Vec<u32>,
    segments: Vec<Range<u32>>,
    /// The segment of each ASCII character.
    ascii: [u32; 128],
    /// The candidates at the end of the text.
    at_end: Range<u32>,
}

impl BranchTable {
    /// Builds the table for the branch whose alternatives start at `starts`.
    pub fn new(analyzer: &Analyzer, starts: &[Address]) -> Self {
        let firsts: Vec<Option<FirstSet>> = starts.iter().map(|&start| FirstSet::of_code(analyzer, start)).collect();
        // alternatives whose first characters are plain ranges only appear in the segments they cover
        let ranges_of = |first: &Option<FirstSet>| match first {
            Some(set) if set.units.is_empty() => Some(set.ranges.clone()),
            _ => None,
        };
        let ranges: Vec<Option<Vec<CodeRange>>> = firsts.iter().map(ranges_of).collect();

        let mut segment_starts = vec![0];
        for &(first, last) in ranges.iter().flatten().flatten() {
            segment_starts.push(first);
            if last < MAX_CODE {
                segment_starts.push(last + 1);
            }
        }
        segment_starts.sort_unstable();
        segment_starts.dedup();

        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); segment_starts.len()];
        for (index, ranges) in (0u32..).zip(&ranges) {
            match ranges {
                None => lists.iter_mut().for_each(|list| list.push(index)),
                Some(ranges) => {
                    for &(first, last) in ranges {
                        let from = segment_starts.partition_point(|&start| start < first);
                        let to = segment_starts.partition_point(|&start| start <= last);
                        lists[from..to].iter_mut().for_each(|list| list.push(index));
                    }
                }
            }
        }

        let mut candidates = Vec::new();
        let mut append = |list: &[u32]| {
            let from = candidates.len() as u32;
            candidates.extend_from_slice(list);
            from..candidates.len() as u32
        };
        let segments = lists.iter().map(|list| append(list)).collect();
        // at the end of the text only an alternative that may be empty can match
        let nullable: Vec<u32> =
            (0u32..).zip(&firsts).filter(|(_, first)| first.is_none()).map(|(index, _)| index).collect();
        let at_end = append(&nullable);

        let guard = |first: Option<FirstSet>| first.filter(|set| !set.units.is_empty());
        let alternatives =
            starts.iter().zip(firsts).map(|(&start, first)| Alternative { start, guard: guard(first) }).collect();
        let ascii = std::array::from_fn(|code| segment_of(&segment_starts, code as u32) as u32);
        BranchTable { alternatives, candidates, segment_starts, segments, ascii, at_end }
    }

    /// The candidates before the character `next` (`None` at the end of the text), to be passed to
    /// [`candidate`](Self::candidate).
    #[inline]
    pub fn candidates(&self, next: Option<char>) -> Range<u32> {
        let Some(c) = next else { return self.at_end.clone() };
        let segment = match self.ascii.get(c as usize) {
            Some(&segment) => segment as usize,
            None => segment_of(&self.segment_starts, c as u32),
        };
        self.segments[segment].clone()
    }

    #[inline]
    pub fn candidate(&self, index: u32) -> &Alternative {
        &self.alternatives[self.candidates[index as usize] as usize]
    }
}

fn segment_of(segment_starts: &[u32], code: u32) -> usize {
    // the first segment starts at 0
    segment_starts.partition_point(|&start| start <= code) - 1
}
