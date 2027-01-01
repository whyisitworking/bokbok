//! From the text's tokens to speech tokens, for several pieces of a text at once.
use super::language::{Cache, Id, Input, Language, Output, Prefix, SPEECHES, START, STOP, TOGETHER};
use super::sampling::{candidates, choose, ChatterboxSampling, Random};
use super::text::Piece;
use crate::runtime::Runtime;
use std::collections::BTreeMap;

/// Speech tokens of the longest piece, 40 seconds. Nothing is that long unless the model has lost its way.
pub(super) const LONGEST: usize = 1001;

/// What the model says for a piece of the text.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Spoken {
    pub piece: usize,
    /// Only those that stand for sound.
    pub tokens: Vec<u32>,
    /// `[speech token][text token]`: where the model looked when it chose the token.
    pub shares: Vec<f32>,
    /// It did not end by itself.
    pub endless: bool,
}

/// Speaks pieces side by side and hands them out in order. What is said for a piece depends on its text, its number and
/// the seed, but not on the others.
pub(super) struct Speaking {
    pieces: Vec<Piece>,
    pub seed: u64,
    pub sampling: ChatterboxSampling,
    width: usize,
    /// Pieces that were begun.
    started: usize,
    /// Pieces that were handed out.
    returned: usize,
    active: Vec<Active>,
    finished: BTreeMap<usize, Spoken>,
    spare: Vec<Cache>,
    out: Output,
    /// What to say instead of what the model chooses, to compare speeds: speech tokens for every piece.
    #[cfg(any(test, feature = "probes"))]
    pub script: Option<Vec<Vec<u32>>>,
    #[cfg(test)]
    pub(super) hooks: Hooks,
}

#[cfg(test)]
#[derive(Default)]
pub(super) struct Hooks {
    /// Used instead of random numbers, for every piece.
    numbers: Vec<Vec<f32>>,
    /// This piece never ends.
    endless: Option<usize>,
    /// Gets an entry for every pass of the model.
    pub(super) log: Option<std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>>,
}

struct Active {
    cache: Cache,
    random: Random,
    /// What the model has yet to read.
    unread: Vec<Id>,
    /// Everything it said, for the penalty.
    said: Vec<u32>,
    spoken: Spoken,
}

impl Speaking {
    /// Speaks up to `width` pieces side by side.
    pub fn new(pieces: Vec<Piece>, seed: u64, width: usize) -> Self {
        assert!((1..=TOGETHER).contains(&width));
        Self {
            pieces,
            seed,
            sampling: ChatterboxSampling::default(),
            width,
            started: 0,
            returned: 0,
            active: Vec::new(),
            finished: BTreeMap::new(),
            spare: Vec::new(),
            out: Output::default(),
            #[cfg(any(test, feature = "probes"))]
            script: None,
            #[cfg(test)]
            hooks: Hooks::default(),
        }
    }

    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    /// The next piece. The others move on in the meantime.
    pub fn next(&mut self, rt: &mut Runtime, language: &Language, prefix: &Prefix) -> Option<Spoken> {
        while self.returned < self.pieces.len() {
            if let Some(spoken) = self.take() {
                return Some(spoken);
            }
            self.begin(language);
            self.step(rt, language, prefix);
        }
        None
    }

    /// The next piece, if the model has already said it.
    pub fn take(&mut self) -> Option<Spoken> {
        let spoken = self.finished.remove(&self.returned)?;
        self.returned += 1;
        Some(spoken)
    }

    /// Goes on with the pieces until `enough` says so or enough of them wait.
    pub fn work_ahead(&mut self, rt: &mut Runtime, language: &Language, prefix: &Prefix, enough: impl Fn() -> bool) {
        while self.finished.len() < self.width && !enough() {
            self.begin(language);
            if self.active.is_empty() {
                break;
            }
            self.step(rt, language, prefix);
        }
    }

    /// Begins as many pieces as there is room for. The first is alone, so that it is heard soon.
    fn begin(&mut self, language: &Language) {
        let width = if self.returned == 0 { 1 } else { self.width };
        while self.started < self.pieces.len()
            && self.active.len() < width
            // Hardly more than `width` wait, so memory does not grow with the text.
            && self.active.len() + self.finished.len() <= self.width
        {
            let mut cache = self.spare.pop().unwrap_or_else(|| language.cache());
            cache.clear();
            let text = self.pieces[self.started].tokens.iter().map(|&id| Id::Text(id));
            self.active.push(Active {
                cache,
                random: Random::new(self.seed, self.started as u64),
                unread: text.chain([Id::Speech(START)]).collect(),
                said: Vec::new(),
                spoken: Spoken { piece: self.started, tokens: Vec::new(), shares: Vec::new(), endless: false },
            });
            self.started += 1;
        }
    }

    /// One pass of the model: a token of every piece, and more of those that are still reading their text.
    fn step(&mut self, rt: &mut Runtime, language: &Language, prefix: &Prefix) {
        #[cfg(test)]
        self.hooks.log.iter().for_each(|log| log.lock().unwrap().push("pass"));
        let mut room = TOGETHER - self.active.len();
        let mut inputs = Vec::with_capacity(TOGETHER);
        let mut choosing = Vec::new();
        for (of, active) in self.active.iter_mut().enumerate() {
            let count = active.unread.len().min(1 + room);
            room -= count - 1;
            let begin = inputs.len();
            inputs.extend(active.unread.drain(..count).map(|id| Input { id, of, wants: false }));
            if active.unread.is_empty() {
                inputs[begin..].last_mut().expect("a piece always has something to read").wants = true;
                choosing.push(of);
            }
        }
        let mut caches: Vec<_> = self.active.iter_mut().map(|active| &mut active.cache).collect();
        language.pass(rt, prefix, &mut caches, &inputs, &mut self.out);

        let mut shares = &*self.out.shares;
        let mut turns = Vec::with_capacity(choosing.len());
        let waiting = self.active.iter_mut().enumerate().filter(|(of, _)| choosing.contains(of));
        for ((_, active), logits) in waiting.zip(self.out.logits.as_chunks::<SPEECHES>().0) {
            let own;
            (own, shares) = shares.split_at(self.pieces[active.spoken.piece].tokens.len());
            turns.push((active, logits, own));
        }
        let sampling = &self.sampling;
        #[cfg(any(test, feature = "probes"))]
        let script = self.script.as_deref();
        #[cfg(test)]
        let hooks = &self.hooks;
        rt.pool.for_each_mut(&mut turns, |_, (active, logits, shares)| {
            let earlier = if active.said.is_empty() { &[START][..] } else { &active.said };
            #[allow(unused_mut)]
            let (mut candidates, mut number) = (candidates(&logits[..], earlier, sampling), active.random.uniform());
            #[cfg(test)]
            {
                if hooks.endless == Some(active.spoken.piece) {
                    candidates.retain(|(id, _)| *id != STOP);
                }
                number = hooks.numbers.get(active.spoken.piece).map_or(number, |numbers| numbers[active.said.len()]);
            }
            #[allow(unused_mut)]
            let mut token = choose(&candidates, number);
            #[cfg(any(test, feature = "probes"))]
            if let Some(script) = script {
                token = script[active.spoken.piece].get(active.said.len()).copied().unwrap_or(STOP);
            }
            active.take(token, shares);
        });
        for of in (0..self.active.len()).rev().filter(|of| choosing.contains(of)) {
            if self.active[of].unread.is_empty() {
                let Active { cache, spoken, .. } = self.active.swap_remove(of);
                self.spare.push(cache);
                self.finished.insert(spoken.piece, spoken);
            }
        }
    }
}

impl Active {
    /// Says a token, and reads it next unless that was all.
    fn take(&mut self, token: u32, shares: &[f32]) {
        self.said.push(token);
        if token < START {
            self.spoken.tokens.push(token);
            self.spoken.shares.extend(shares);
        }
        self.spoken.endless = token != STOP && self.said.len() == LONGEST;
        if token != STOP && !self.spoken.endless {
            self.unread.push(Id::Speech(token));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::language::tests::{cases, closeness, floats, golden_of, load, Case, CASES};
    use super::*;

    const FILE: &str = "chatterbox_nano.ktw";

    fn pieces(order: &[usize]) -> Vec<Piece> {
        pieces_of(&cases("chatterbox_nano"), order)
    }

    fn pieces_of(cases: &[Case], order: &[usize]) -> Vec<Piece> {
        order.iter().map(|&i| Piece { tokens: cases[i].text.clone(), words: Vec::new() }).collect()
    }

    fn speak(file: &str, mut speaking: Speaking) -> Vec<Spoken> {
        let (mut rt, language, prefix) = load(file);
        std::iter::from_fn(|| speaking.next(&mut rt, &language, &prefix)).collect()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_seed_decides_and_the_width_does_not() {
        let order = [0, 4, 0, 3, 0, 0];
        let of = |seed, width| speak(FILE, Speaking::new(pieces(&order), seed, width));
        let one = of(1, 1);
        assert!(one.iter().map(|spoken| spoken.piece).eq(0..order.len()), "in order");
        assert!(one.iter().zip(pieces(&order)).all(|(spoken, piece)| {
            spoken.shares.len() == spoken.tokens.len() * piece.tokens.len() && !spoken.endless
        }));
        assert!(one[0].tokens != one[2].tokens, "every piece has its own numbers");
        assert!(one == of(1, 2) && one == of(1, 4));
        assert!(one != of(2, 4));
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn an_endless_piece_stops_and_holds_up_nobody() {
        let order = [0, 0, 0, 0, 0, 0, 0, 0];
        let usual = speak(FILE, Speaking::new(pieces(&order), 1, 4));
        let mut speaking = Speaking::new(pieces(&order), 1, 4);
        speaking.hooks.endless = Some(1);
        let spoken = speak(FILE, speaking);
        assert!(spoken[1].endless && (990..=LONGEST).contains(&spoken[1].tokens.len()), "{}", spoken[1].tokens.len());
        assert!((0..8).filter(|&i| i != 1).all(|i| spoken[i] == usual[i]));
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_first_piece_runs_alone_and_few_wait() {
        let (mut rt, language, prefix) = load(FILE);
        let mut speaking = Speaking::new(pieces(&[0, 1, 0, 0, 0, 0, 0, 0]), 1, 2);
        assert_eq!(speaking.next(&mut rt, &language, &prefix).unwrap().piece, 0);
        assert!(speaking.active.is_empty() && speaking.started == 1);
        assert_eq!(speaking.next(&mut rt, &language, &prefix).unwrap().piece, 1);
        assert!(speaking.finished.len() <= 2 && speaking.started <= 5, "{}", speaking.started);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn work_ahead_stops_when_enough_waits() {
        let (mut rt, language, prefix) = load(FILE);
        let order = [0; 9];
        let usual = speak(FILE, Speaking::new(pieces(&order), 1, 4));
        let mut speaking = Speaking::new(pieces(&order), 1, 4);
        assert!(speaking.take().is_none());
        let mut spoken = vec![speaking.next(&mut rt, &language, &prefix).unwrap()];
        speaking.work_ahead(&mut rt, &language, &prefix, || true);
        assert!(speaking.started == 1, "nothing more was wanted");
        while speaking.returned < order.len() {
            speaking.work_ahead(&mut rt, &language, &prefix, || false);
            let left = order.len() - speaking.returned;
            assert!((left.min(4)..=5).contains(&speaking.finished.len()), "{} wait", speaking.finished.len());
            spoken.push(speaking.take().unwrap());
        }
        speaking.work_ahead(&mut rt, &language, &prefix, || false);
        assert!(speaking.next(&mut rt, &language, &prefix).is_none() && speaking.active.is_empty());
        assert!(spoken == usual);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_same_numbers_give_pytorchs_tokens() {
        gives_pytorchs_tokens("chatterbox_nano");
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn turbo_the_same_numbers_give_pytorchs_tokens() {
        gives_pytorchs_tokens("chatterbox_turbo");
    }

    fn gives_pytorchs_tokens(name: &str) {
        let (golden, cases) = (golden_of(name), cases(name));
        let mut speaking = Speaking::new(pieces_of(&cases, &[0, 1, 2, 3, 4]), 0, 4);
        speaking.hooks.numbers = CASES.map(|name| floats(&golden, &format!("{name}.uniform"))).into();
        for (spoken, case) in speak(&format!("{name}_fp32.ktw"), speaking).iter().zip(cases) {
            assert_eq!(spoken.tokens, case.tokens[..case.tokens.len() - 1]);
            assert!(closeness(&case.shares[..spoken.shares.len()], &spoken.shares) > 60.0);
        }
    }
}
