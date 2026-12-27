//! How the next speech token is chosen, in the original's order: temperature, the best 1000, the best 95%, and then a
//! penalty for what was said before.
use std::f32::consts::TAU;

const TEMPERATURE: f32 = 0.8;
const MOST: usize = 1000;
/// The best tokens that together have this probability are kept.
const LIKELY: f64 = 0.95;
const PENALTY: f32 = 1.2;

/// Random numbers that depend on the seed and the piece of the text alone (SplitMix64).
#[derive(Clone)]
pub(super) struct Random(u64);

impl Random {
    pub fn new(seed: u64, piece: u64) -> Self {
        Self(Self(Self(seed).next().wrapping_add(piece)).next())
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// From 0 to less than 1.
    pub fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1 << 24) as f32
    }

    /// Normal numbers with variance 1, two at a time as Box and Muller make them.
    pub fn normal(&mut self, out: &mut [f32]) {
        for pair in out.chunks_mut(2) {
            let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
            let (sine, cosine) = (TAU * self.uniform()).sin_cos();
            pair.iter_mut().zip([radius * cosine, radius * sine]).for_each(|(x, number)| *x = number);
        }
    }
}

/// The tokens that may come next and their probabilities, by number. `earlier` is what was said before.
pub(super) fn candidates(logits: &[f32], earlier: &[u32]) -> Vec<(u32, f32)> {
    let mut best: Vec<_> = (0..).zip(logits.iter().map(|x| x / TEMPERATURE)).collect();
    if best.len() > MOST {
        let (_, &mut (_, least), _) = best.select_nth_unstable_by(MOST - 1, |a, b| b.1.total_cmp(&a.1));
        // More than that if several are equally good, like the original.
        best.retain(|(_, score)| *score >= least);
    }
    best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let weights = probabilities(&best);
    let mut sum = 0.0;
    let better = |p: &f32| {
        let before = sum;
        sum += f64::from(*p);
        before < LIKELY
    };
    best.truncate(weights.iter().copied().take_while(better).count().max(1));
    best.sort_unstable_by_key(|(id, _)| *id);

    let mut said = vec![false; logits.len()];
    earlier.iter().for_each(|&id| said[id as usize] = true);
    for (_, score) in best.iter_mut().filter(|(id, _)| said[*id as usize]) {
        *score = if *score < 0.0 { *score * PENALTY } else { *score / PENALTY };
    }
    let weights = probabilities(&best);
    best.iter_mut().zip(weights).for_each(|((_, score), p)| *score = p);
    best
}

fn probabilities(scores: &[(u32, f32)]) -> Vec<f32> {
    let largest = scores.iter().fold(f32::NEG_INFINITY, |largest, (_, score)| largest.max(*score));
    let weights: Vec<_> = scores.iter().map(|(_, score)| (score - largest).exp()).collect();
    let sum = weights.iter().map(|w| f64::from(*w)).sum::<f64>();
    weights.into_iter().map(|w| (f64::from(w) / sum) as f32).collect()
}

/// The candidate at this place, from 0 to less than 1, if they lie side by side with a width of their probability.
pub(super) fn choose(candidates: &[(u32, f32)], number: f32) -> u32 {
    let total: f64 = candidates.iter().map(|(_, p)| f64::from(*p)).sum();
    let mut sum = 0.0;
    let reaches = |(_, p): &&(u32, f32)| {
        sum += f64::from(*p);
        sum > f64::from(number) * total
    };
    candidates.iter().find(reaches).or(candidates.last()).map_or(0, |(id, _)| *id)
}

#[cfg(test)]
mod tests {
    use super::super::language::tests::{floats, golden, tokens};
    use super::super::language::{SPEECHES, START};
    use super::*;

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn candidates_match_transformers() {
        let golden = golden();
        let (logits, history) = (floats(&golden, "medium.logits"), tokens(&golden, "medium.tokens"));
        let expected = floats(&golden, "medium.probabilities");
        let mut left_out = 0;
        for (row, expected) in tokens(&golden, "medium.rows").iter().zip(expected.chunks(SPEECHES)) {
            let row = *row as usize;
            let earlier = if row == 0 { &[START] } else { &history[..row] };
            let mut actual = vec![0.0; SPEECHES];
            candidates(&logits[row * SPEECHES..][..SPEECHES], earlier)
                .iter()
                .for_each(|&(id, p)| actual[id as usize] = p);
            for (expected, actual) in expected.iter().zip(&actual) {
                assert_eq!(*expected > 0.0, *actual > 0.0, "row {row}");
                assert!((expected - actual).abs() < 1e-5, "row {row}: {expected} {actual}");
                left_out += usize::from(*actual == 0.0);
            }
        }
        assert!(left_out > 0);
    }

    #[test]
    fn one_sure_token_is_kept() {
        let mut logits = [0.0; 2000];
        logits[7] = 100.0;
        assert_eq!(candidates(&logits, &[]), [(7, 1.0)]);
        assert_eq!(candidates(&[3.0], &[0]), [(0, 1.0)]);
    }

    #[test]
    fn the_penalty_comes_last() {
        // Token 1 stays among the best 95%, whatever the penalty makes of it.
        let of = |earlier: &[u32]| candidates(&[2.0, 2.0, -9.0], earlier);
        assert_eq!(of(&[]), [(0, 0.5), (1, 0.5)]);
        let share = 1.0 / (1.0 + (2.5f32 - 2.5 / 1.2).exp());
        assert!((of(&[1, 1])[1].1 - share).abs() < 1e-6);
        let of = candidates(&[-1.0, -1.0], &[0]);
        assert!((of[0].1 - 1.0 / (1.0 + 0.25f32.exp())).abs() < 1e-6, "{of:?}");
    }

    #[test]
    fn draws_follow_the_probabilities() {
        let logits: Vec<f32> = [0.4f32, 0.1, 0.19, 0.06, 0.25].iter().map(|p| p.ln() * 0.8).collect();
        let (expected, mut random, mut counts) = (candidates(&logits, &[]), Random::new(1, 0), [0; 5]);
        assert_eq!(expected.len(), 5);
        (0..100_000).for_each(|_| counts[choose(&expected, random.uniform()) as usize] += 1);
        for (id, p) in expected {
            assert!((counts[id as usize] as f32 / 1e5 - p).abs() < 0.01);
        }
        let two = [(3, 0.5), (8, 0.5)];
        assert_eq!([0.0, 0.499, 0.5, 0.999_999_94].map(|number| choose(&two, number)), [3, 3, 8, 8]);
    }

    #[test]
    fn pieces_have_their_own_numbers() {
        let numbers = |seed, piece| {
            let mut random = Random::new(seed, piece);
            [(); 4].map(|()| random.uniform())
        };
        assert_eq!(numbers(5, 1), numbers(5, 1));
        let all = [numbers(5, 1), numbers(5, 0), numbers(5, 2), numbers(6, 1), numbers(0, 0), numbers(1, 5)];
        (0..all.len()).for_each(|i| assert!(!all[i + 1..].contains(&all[i])));
    }

    #[test]
    fn normal_numbers_are_normal() {
        let mut x = vec![0.0; 1_000_001];
        Random::new(3, 0).normal(&mut x);
        let mean = |f: &dyn Fn(f64) -> f64| x.iter().map(|x| f(f64::from(*x))).sum::<f64>() / x.len() as f64;
        assert!(
            mean(&|x| x).abs() < 0.005
                && (mean(&|x| x * x) - 1.0).abs() < 0.005
                && (mean(&|x| x.powi(4)) - 3.0).abs() < 0.05
        );
        assert!((mean(&|x| f64::from(x > 1.959_964)) - 0.025).abs() < 0.001);
        let next: f64 = x.windows(2).map(|x| f64::from(x[0] * x[1])).sum::<f64>() / x.len() as f64;
        assert!(next.abs() < 0.005);
    }
}
