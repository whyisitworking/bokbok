//! The matcher: a port of `sre_lib.h`'s `SRE(match)` with an explicit stack.
//!
//! Where sre calls itself for "the rest of the pattern", this pushes a [`Continuation`] that says what to
//! do with the answer, and goes on. Two things decide which groups are set in the end, and are kept
//! exactly as in sre: when group marks are saved and restored, and that a group is unset once the count
//! of valid marks ([`Marks::len`]) drops below it.
use super::ast::{Position, UNBOUNDED};
use super::class::CharClass;
use super::compile::{Address, Instruction, Program, Unit};
use super::first::unit_accepts;
use crate::fe::unicode::{is_word, re_lower};
use std::cell::RefCell;
use std::ops::ControlFlow::{self, Break, Continue};
use std::ops::Range;

/// Which ends of a match are acceptable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accept {
    Any,
    /// Not the empty match at the start position
    NonEmpty,
    /// Only a match that ends at the end of the text
    WholeText,
}

/// The start and end positions of the groups.
#[derive(Default)]
struct Marks {
    slots: Vec<Option<usize>>,
    /// How many slots are valid; those beyond hold leftovers of abandoned attempts.
    len: usize,
    /// Slots saved while something is tried that may change them.
    saved: Vec<Option<usize>>,
}

/// What [`Marks::save`] noted down.
#[derive(Clone, Copy)]
struct SavedMarks {
    len: usize,
    /// Whether the slots themselves were saved, or only their number.
    has_slots: bool,
}

impl Marks {
    fn set(&mut self, slot: usize, position: usize) {
        if slot >= self.len {
            self.slots[self.len..slot].fill(None);
            self.len = slot + 1;
        }
        self.slots[slot] = Some(position);
    }

    /// The span of a group counted from 0.
    fn group(&self, group: usize) -> Option<Range<usize>> {
        let valid = self.slots.get(..self.len)?;
        let (start, end) = ((*valid.get(2 * group)?)?, (*valid.get(2 * group + 1)?)?);
        (start <= end).then_some(start..end)
    }

    fn save(&mut self, with_slots: bool) -> SavedMarks {
        if with_slots {
            self.saved.extend_from_slice(&self.slots[..self.len]);
        }
        SavedMarks { len: self.len, has_slots: with_slots }
    }

    /// Goes back to the saved marks, and keeps them for another try.
    fn restore(&mut self, saved: SavedMarks) {
        if saved.has_slots {
            let from = self.saved.len() - saved.len;
            self.slots[..saved.len].copy_from_slice(&self.saved[from..]);
        }
        self.len = saved.len;
    }

    /// Forgets the saved marks.
    fn discard(&mut self, saved: SavedMarks) {
        if saved.has_slots {
            self.saved.truncate(self.saved.len() - saved.len);
        }
    }
}

/// A running repeat of a group.
struct Repeat {
    min: u32,
    max: u32,
    body: Address,
    /// Iterations started so far.
    count: usize,
    /// Where the last optional iteration started: an iteration that consumed nothing is not followed by
    /// another one.
    last_start: Option<usize>,
    /// The repeat around this one.
    outer: Option<usize>,
}

impl Repeat {
    fn may_continue(&self, count: usize, position: usize) -> bool {
        (self.max == UNBOUNDED || count < self.max as usize) && self.last_start != Some(position)
    }
}

/// A repeat of a single-character item, waiting for the rest of the pattern to match.
#[derive(Clone, Copy)]
struct UnitTail {
    /// The code after the repeat.
    tail: Address,
    /// Where the tail is tried next.
    position: usize,
    /// Characters that may still be given back (greedy) or taken (lazy).
    slack: usize,
    marks: SavedMarks,
}

/// What to do once the code being run has matched or failed.
enum Continuation {
    /// Try the next candidate of a branch.
    Branch {
        index: u32,
        candidates: Range<u32>,
        position: usize,
        marks: SavedMarks,
    },
    /// Give one character back and try the tail again.
    Greedy(UnitTail),
    /// Take one more character and try the tail again.
    Lazy {
        unit: Unit,
        state: UnitTail,
    },
    /// Leave the repeat.
    EndRepeat {
        outer: Option<usize>,
    },
    /// An iteration of a repeat that is not optional.
    Required {
        repeat: usize,
        count: usize,
    },
    /// An optional iteration of a greedy repeat; failing that, try the tail.
    GreedyIteration {
        repeat: usize,
        count: usize,
        tail: Address,
        position: usize,
        last_start: Option<usize>,
        marks: SavedMarks,
    },
    /// The code after a greedy repeat.
    GreedyTail {
        repeat: usize,
    },
    /// The code after a lazy repeat; failing that, try another iteration.
    LazyTail {
        repeat: usize,
        count: usize,
        position: usize,
        marks: SavedMarks,
    },
    /// An optional iteration of a lazy repeat.
    LazyIteration {
        repeat: usize,
        count: usize,
        last_start: Option<usize>,
    },
    /// A lookahead or lookbehind.
    Look {
        next: Address,
        position: usize,
    },
    NegativeLook {
        next: Address,
        position: usize,
        marks: SavedMarks,
    },
}

struct Frame {
    continuation: Continuation,
    /// [`Thread::is_top_level`] of the code that waits.
    is_top_level: bool,
}

/// Buffers that are reused from one match to the next.
#[derive(Default)]
struct Buffers {
    marks: Marks,
    repeats: Vec<Repeat>,
    stack: Vec<Frame>,
}

thread_local! {
    static BUFFER_POOL: RefCell<Vec<Buffers>> = const { RefCell::new(Vec::new()) };
}

impl Buffers {
    fn take() -> Self {
        BUFFER_POOL.try_with(|pool| pool.borrow_mut().pop()).ok().flatten().unwrap_or_default()
    }

    /// Keeps the buffers for the next match on this thread, unless a hard match made them large.
    fn give_back(self) {
        /// A match rarely starts while another one is still being looked at.
        const MAX_POOLED: usize = 2;
        const MAX_ENTRIES: usize = 4096;
        let is_large =
            self.stack.capacity().max(self.repeats.capacity()).max(self.marks.saved.capacity()) > MAX_ENTRIES;
        if is_large {
            return;
        }
        // while the thread shuts down there is no pool, and the buffers are just freed
        let _ = BUFFER_POOL.try_with(|pool| {
            let mut pool = pool.borrow_mut();
            if pool.len() < MAX_POOLED {
                pool.push(self);
            }
        });
    }
}

/// Where execution is.
struct Thread {
    address: Address,
    position: usize,
    /// Whether the end of the code is the end of the match, not of a lookaround.
    is_top_level: bool,
}

/// Runs a program on a text.
pub struct Matcher<'r, 't> {
    program: &'r Program,
    text: &'t [char],
    buffers: Buffers,
    /// The innermost repeat being run.
    repeat: Option<usize>,
    start: usize,
    accept: Accept,
}

impl Drop for Matcher<'_, '_> {
    fn drop(&mut self) {
        std::mem::take(&mut self.buffers).give_back();
    }
}

impl<'r, 't> Matcher<'r, 't> {
    pub fn new(program: &'r Program, text: &'t [char]) -> Self {
        let mut buffers = Buffers::take();
        buffers.marks.slots.clear();
        buffers.marks.slots.resize(2 * program.group_count, None);
        Matcher { program, text, buffers, repeat: None, start: 0, accept: Accept::Any }
    }

    /// The spans of the capturing groups after a match.
    pub fn groups(&self) -> impl Iterator<Item = Option<Range<usize>>> + '_ {
        (0..self.program.group_count).map(|group| self.buffers.marks.group(group))
    }

    /// `SRE(search)`: the leftmost match from `from` on. `accept` applies to matches that start at `from`.
    pub fn search(&mut self, from: usize, accept: Accept) -> Option<Range<usize>> {
        let program = self.program;
        let text = self.text;
        // the last position with enough text left
        let last = text.len().checked_sub(program.min_width).filter(|&last| last >= from)?;
        let mut attempt = |start: usize| {
            let accept = if start == from { accept } else { Accept::Any };
            self.match_from(start, accept).map(|end| start..end)
        };
        if program.is_anchored {
            return if from == 0 { attempt(0) } else { None };
        }
        let Some(first) = &program.first else {
            return (from..=last).find_map(attempt);
        };
        let starts = (from..).zip(&text[from..]).take(last - from + 1);
        match program.prefix[..] {
            [first, _, ..] => starts
                .filter(|&(start, &c)| c == first && text[start..].starts_with(&program.prefix))
                .find_map(|(start, _)| attempt(start)),
            _ => starts.filter(|&(_, &c)| first.contains(&program.classes, c)).find_map(|(start, _)| attempt(start)),
        }
    }

    /// Matches at exactly `start`, and returns the end of the match.
    pub fn match_from(&mut self, start: usize, accept: Accept) -> Option<usize> {
        self.start = start;
        self.accept = accept;
        self.repeat = None;
        self.buffers.marks.len = 0;
        self.buffers.marks.saved.clear();
        self.buffers.repeats.clear();
        self.buffers.stack.clear();
        let mut thread = Thread { address: 0, position: start, is_top_level: true };
        loop {
            let mut matched = self.run(&mut thread);
            // hand the answer down the stack until something goes on running
            loop {
                let Some(frame) = self.buffers.stack.pop() else {
                    return matched.then_some(thread.position);
                };
                thread.is_top_level = frame.is_top_level;
                match self.resume(frame.continuation, matched, &mut thread) {
                    Continue(()) => break,
                    Break(answer) => matched = answer,
                }
            }
        }
    }

    fn accepts_end(&self, thread: &Thread) -> bool {
        !thread.is_top_level
            || match self.accept {
                Accept::Any => true,
                Accept::NonEmpty => thread.position != self.start,
                Accept::WholeText => thread.position == self.text.len(),
            }
    }

    /// Runs `address` at `position`, and `continuation` after that.
    fn call(&mut self, thread: &mut Thread, continuation: Continuation, address: Address, position: usize) {
        self.buffers.stack.push(Frame { continuation, is_top_level: thread.is_top_level });
        thread.address = address;
        thread.position = position;
    }

    /// Saves the marks for something that may be tried more than once. The slots can only change under
    /// our feet inside a repeat.
    fn save_marks(&mut self) -> SavedMarks {
        let is_repeating = self.repeat.is_some();
        self.buffers.marks.save(is_repeating)
    }

    /// Executes instructions until the thread's code has matched or failed.
    fn run(&mut self, thread: &mut Thread) -> bool {
        let program = self.program;
        let text = self.text;
        loop {
            let next = thread.address + 1;
            match program.code[thread.address as usize] {
                Instruction::Unit(unit) => match text.get(thread.position) {
                    Some(&c) if unit_accepts(&program.classes, unit, c) => thread.position += 1,
                    _ => return false,
                },
                Instruction::At(position) => {
                    if !is_at(text, thread.position, position) {
                        return false;
                    }
                }
                Instruction::Mark(slot) => self.buffers.marks.set(slot as usize, thread.position),
                Instruction::Jump(target) => {
                    thread.address = target;
                    continue;
                }
                Instruction::Success => return self.accepts_end(thread),
                Instruction::Branch { index, .. } => {
                    let candidates = program.branches[index as usize].candidates(text.get(thread.position).copied());
                    let marks = self.save_marks();
                    if self.try_branch(thread, index, candidates, thread.position, marks).is_break() {
                        return false;
                    }
                    continue;
                }
                Instruction::RepeatUnit { unit, min, max, greedy } => {
                    let start = thread.position;
                    let min = min as usize;
                    let max = if max == UNBOUNDED { usize::MAX } else { max as usize };
                    let wanted = if greedy { max } else { min };
                    let count = count_units(&program.classes, unit, &text[start..], wanted);
                    if count < min {
                        return false;
                    }
                    thread.position = start + count;
                    let is_last = matches!(program.code[next as usize], Instruction::Success);
                    if is_last && (!greedy || thread.position == text.len()) && self.accepts_end(thread) {
                        return true;
                    }
                    let marks = self.save_marks();
                    let slack = if greedy { count - min } else { max - count };
                    let state = UnitTail { tail: next, position: thread.position, slack, marks };
                    if greedy {
                        if self.try_greedy(thread, state).is_break() {
                            return false;
                        }
                    } else {
                        self.call(thread, Continuation::Lazy { unit, state }, next, state.position);
                    }
                    continue;
                }
                Instruction::Repeat { min, max, until } => {
                    let outer = self.repeat;
                    self.repeat = Some(self.buffers.repeats.len());
                    let repeat = Repeat { min, max, body: next, count: 0, last_start: None, outer };
                    self.buffers.repeats.push(repeat);
                    self.call(thread, Continuation::EndRepeat { outer }, until, thread.position);
                    continue;
                }
                Instruction::Until { greedy } => {
                    self.until(thread, greedy, next);
                    continue;
                }
                Instruction::Look { behind, negated, next } => {
                    let position = thread.position;
                    match position.checked_sub(behind as usize) {
                        Some(start) => {
                            let continuation = if negated {
                                Continuation::NegativeLook { next, position, marks: self.save_marks() }
                            } else {
                                Continuation::Look { next, position }
                            };
                            self.call(thread, continuation, thread.address + 1, start);
                            thread.is_top_level = false;
                        }
                        None if negated => thread.address = next,
                        None => return false,
                    }
                    continue;
                }
                Instruction::Backreference { group, ignore_case } => {
                    let Some(span) = self.buffers.marks.group(group as usize - 1) else { return false };
                    let len = span.len();
                    let Some(here) = text[thread.position..].get(..len) else { return false };
                    let is_same = |(&a, &b): (&char, &char)| a == b || (ignore_case && re_lower(a) == re_lower(b));
                    if !here.iter().zip(&text[span]).all(is_same) {
                        return false;
                    }
                    thread.position += len;
                }
                Instruction::IfGroup { group, otherwise } => {
                    if self.buffers.marks.group(group as usize - 1).is_none() {
                        thread.address = otherwise;
                        continue;
                    }
                }
            }
            thread.address = next;
        }
    }

    /// The end of a repeat's body: runs the body again or the code after it, at `tail`.
    fn until(&mut self, thread: &mut Thread, greedy: bool, tail: Address) {
        // `Until` only runs inside its `Repeat`, so there is one
        let Some(index) = self.repeat else { return };
        let position = thread.position;
        let repeat = &mut self.buffers.repeats[index];
        let (count, body) = (repeat.count, repeat.body);
        if count < repeat.min as usize {
            repeat.count = count + 1;
            self.call(thread, Continuation::Required { repeat: index, count }, body, position);
        } else if !greedy {
            self.repeat = repeat.outer;
            let marks = self.save_marks();
            let continuation = Continuation::LazyTail { repeat: index, count, position, marks };
            self.call(thread, continuation, tail, position);
        } else if repeat.may_continue(count, position) {
            repeat.count = count + 1;
            let last_start = repeat.last_start.replace(position);
            let marks = self.buffers.marks.save(true);
            let continuation =
                Continuation::GreedyIteration { repeat: index, count, tail, position, last_start, marks };
            self.call(thread, continuation, body, position);
        } else {
            self.repeat = repeat.outer;
            self.call(thread, Continuation::GreedyTail { repeat: index }, tail, position);
        }
    }

    /// Tries the first of the remaining `candidates` whose guard allows it; breaks if there is none.
    fn try_branch(
        &mut self,
        thread: &mut Thread,
        index: u32,
        mut candidates: Range<u32>,
        position: usize,
        marks: SavedMarks,
    ) -> ControlFlow<bool> {
        let program = self.program;
        let table = &program.branches[index as usize];
        let next = self.text.get(position);
        while let Some(candidate) = candidates.next() {
            let alternative = table.candidate(candidate);
            let is_possible = alternative
                .guard
                .as_ref()
                .is_none_or(|guard| next.is_some_and(|&c| guard.contains(&program.classes, c)));
            if is_possible {
                let continuation = Continuation::Branch { index, candidates, position, marks };
                self.call(thread, continuation, alternative.start, position);
                return Continue(());
            }
        }
        self.buffers.marks.discard(marks);
        Break(false)
    }

    /// Tries the tail of a greedy single-character repeat, at the last position where it can match.
    fn try_greedy(&mut self, thread: &mut Thread, mut state: UnitTail) -> ControlFlow<bool> {
        if let Instruction::Unit(Unit::Literal(code)) = self.program.code[state.tail as usize] {
            let first = state.position - state.slack;
            // one more than the slack: the tail starts after the repeated characters
            let window = &self.text[first..self.text.len().min(state.position + 1)];
            match window.iter().rposition(|&c| c as u32 == code) {
                Some(slack) => state = UnitTail { position: first + slack, slack, ..state },
                None => {
                    self.buffers.marks.discard(state.marks);
                    return Break(false);
                }
            }
        }
        self.call(thread, Continuation::Greedy(state), state.tail, state.position);
        Continue(())
    }

    /// Goes on after the code that `continuation` waited for has matched or failed: either sets up
    /// `thread` to run something else, or breaks with an answer for the next frame.
    fn resume(&mut self, continuation: Continuation, matched: bool, thread: &mut Thread) -> ControlFlow<bool> {
        match continuation {
            Continuation::Branch { index, candidates, position, marks } => {
                if matched {
                    self.buffers.marks.discard(marks);
                    return Break(true);
                }
                self.buffers.marks.restore(marks);
                self.try_branch(thread, index, candidates, position, marks)
            }
            Continuation::Greedy(state) => {
                if matched {
                    self.buffers.marks.discard(state.marks);
                    return Break(true);
                }
                self.buffers.marks.restore(state.marks);
                if state.slack == 0 {
                    self.buffers.marks.discard(state.marks);
                    return Break(false);
                }
                let (position, slack) = (state.position - 1, state.slack - 1);
                self.try_greedy(thread, UnitTail { position, slack, ..state })
            }
            Continuation::Lazy { unit, state } => {
                if matched {
                    self.buffers.marks.discard(state.marks);
                    return Break(true);
                }
                self.buffers.marks.restore(state.marks);
                let can_take_more = state.slack > 0
                    && self.text.get(state.position).is_some_and(|&c| unit_accepts(&self.program.classes, unit, c));
                if !can_take_more {
                    self.buffers.marks.discard(state.marks);
                    return Break(false);
                }
                let state = UnitTail { position: state.position + 1, slack: state.slack - 1, ..state };
                self.call(thread, Continuation::Lazy { unit, state }, state.tail, state.position);
                Continue(())
            }
            Continuation::EndRepeat { outer } => {
                self.buffers.repeats.pop();
                self.repeat = outer;
                Break(matched)
            }
            Continuation::Required { repeat, count } => {
                if !matched {
                    self.buffers.repeats[repeat].count = count;
                }
                Break(matched)
            }
            Continuation::GreedyIteration { repeat, count, tail, position, last_start, marks } => {
                let state = &mut self.buffers.repeats[repeat];
                state.last_start = last_start;
                if matched {
                    self.buffers.marks.discard(marks);
                    return Break(true);
                }
                state.count = count;
                self.repeat = state.outer;
                self.buffers.marks.restore(marks);
                self.buffers.marks.discard(marks);
                self.call(thread, Continuation::GreedyTail { repeat }, tail, position);
                Continue(())
            }
            Continuation::GreedyTail { repeat } => {
                self.repeat = Some(repeat);
                Break(matched)
            }
            Continuation::LazyTail { repeat, count, position, marks } => {
                self.repeat = Some(repeat);
                if matched {
                    self.buffers.marks.discard(marks);
                    return Break(true);
                }
                self.buffers.marks.restore(marks);
                self.buffers.marks.discard(marks);
                let state = &mut self.buffers.repeats[repeat];
                if !state.may_continue(count, position) {
                    return Break(false);
                }
                state.count = count + 1;
                let last_start = state.last_start.replace(position);
                let body = state.body;
                self.call(thread, Continuation::LazyIteration { repeat, count, last_start }, body, position);
                Continue(())
            }
            Continuation::LazyIteration { repeat, count, last_start } => {
                let state = &mut self.buffers.repeats[repeat];
                state.last_start = last_start;
                if !matched {
                    state.count = count;
                }
                Break(matched)
            }
            Continuation::Look { next, position } => {
                if !matched {
                    return Break(false);
                }
                thread.address = next;
                thread.position = position;
                Continue(())
            }
            Continuation::NegativeLook { next, position, marks } => {
                if !matched {
                    self.buffers.marks.restore(marks);
                }
                self.buffers.marks.discard(marks);
                if matched {
                    return Break(false);
                }
                thread.address = next;
                thread.position = position;
                Continue(())
            }
        }
    }
}

/// How many characters at the start of `text`, at most `max`, are accepted by `unit`.
fn count_units(classes: &[CharClass], unit: Unit, text: &[char], max: usize) -> usize {
    fn count(text: &[char], accept: impl Fn(char) -> bool) -> usize {
        text.iter().position(|&c| !accept(c)).unwrap_or(text.len())
    }
    let text = &text[..text.len().min(max)];
    // the common cases get loops of their own
    match unit {
        Unit::Any => text.len(),
        Unit::AnyButNewline => count(text, |c| c != '\n'),
        Unit::Literal(code) => count(text, |c| c as u32 == code),
        Unit::Class(index) => {
            let class = &classes[index as usize];
            count(text, |c| class.contains(c))
        }
        _ => count(text, |c| unit_accepts(classes, unit, c)),
    }
}

fn is_at(text: &[char], at: usize, position: Position) -> bool {
    let next = text.get(at).copied();
    let previous = || at.checked_sub(1).and_then(|before| text.get(before)).copied();
    let is_boundary = || previous().is_some_and(is_word) != next.is_some_and(is_word);
    match position {
        Position::TextStart => at == 0,
        Position::LineStart => at == 0 || previous() == Some('\n'),
        Position::TextEnd => next.is_none(),
        Position::LastLineEnd => next.is_none() || (next == Some('\n') && at + 1 == text.len()),
        Position::LineEnd => next.is_none() || next == Some('\n'),
        // in an empty text neither \b nor \B matches
        Position::WordBoundary => is_boundary(),
        Position::NotWordBoundary => !text.is_empty() && !is_boundary(),
    }
}
