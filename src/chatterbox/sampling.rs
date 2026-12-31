//! How the next speech token is chosen, in the original's order: temperature, the best 1000, the best 95%, and then a
//! penalty for what was said before.
use crate::error::{check, Result};
use std::f32::consts::TAU;

/// How freely [`ChatterboxTts`](crate::ChatterboxTts) chooses what to say next. The defaults are the original's, and what
/// Bokbok was tested with. Far from them, the model can stumble, repeat itself or lose its way.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ChatterboxSampling {
    /// Higher is livelier and less certain, lower is more even. From 0.01 to 100; the default is 0.8.
    pub temperature: f32,
    /// Chooses among the likeliest sounds that together have this probability. Above 0, up to 1; the default is 0.95.
    pub top_p: f32,
    /// Chooses among so many of the likeliest sounds. At least 1; the default is 1000.
    pub top_k: usize,
    /// Above 1, what was said before becomes less likely. From 0.01 to 100; the default is 1.2.
    pub repetition_penalty: f32,
}

impl Default for ChatterboxSampling {
    fn default() -> Self {
        Self { temperature: 0.8, top_p: 0.95, top_k: 1000, repetition_penalty: 1.2 }
    }
}

impl ChatterboxSampling {
    pub(super) fn checked(self) -> Result<Self> {
        let Self { temperature, top_p, top_k, repetition_penalty } = self;
        // Beyond this, the numbers would overflow. Something that is not a number is in no range.
        let range = 0.01..=100.0;
        check!(range.contains(&temperature), "a temperature of {temperature}, not 0.01 to 100");
        check!(top_p > 0.0 && top_p <= 1.0, "top-p is {top_p}, not above 0 and up to 1");
        check!(top_k >= 1, "top-k is 0, but at least 1 sound is needed to choose from");
        check!(range.contains(&repetition_penalty), "a repetition penalty of {repetition_penalty}, not 0.01 to 100");
        Ok(self)
    }
}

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
pub(super) fn candidates(logits: &[f32], earlier: &[u32], sampling: &ChatterboxSampling) -> Vec<(u32, f32)> {
    let ChatterboxSampling { temperature, top_p, top_k, repetition_penalty: penalty } = *sampling;
    // By its decimal digits, as in Python: the nearest f64 to 0.95 is not the nearest f32.
    let likely = if top_p == 1.0 { f64::INFINITY } else { top_p.to_string().parse().unwrap_or(f64::from(top_p)) };
    let mut best: Vec<_> = (0..).zip(logits.iter().map(|x| x / temperature)).collect();
    if best.len() > top_k {
        let (_, &mut (_, least), _) = best.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
        // More than that if several are equally good, like the original.
        best.retain(|(_, score)| *score >= least);
    }
    best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let weights = probabilities(&best);
    let mut sum = 0.0;
    let better = |p: &f32| {
        let before = sum;
        sum += f64::from(*p);
        before < likely
    };
    best.truncate(weights.iter().copied().take_while(better).count().max(1));
    best.sort_unstable_by_key(|(id, _)| *id);

    let mut said = vec![false; logits.len()];
    earlier.iter().for_each(|&id| said[id as usize] = true);
    for (_, score) in best.iter_mut().filter(|(id, _)| said[*id as usize]) {
        *score = if *score < 0.0 { *score * penalty } else { *score / penalty };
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
    use super::super::tests::model;
    use super::*;
    use crate::weights::Weights;

    fn usual(logits: &[f32], earlier: &[u32]) -> Vec<(u32, f32)> {
        candidates(logits, earlier, &ChatterboxSampling::default())
    }

    fn compare_with_transformers(expected: &[f32], sampling: ChatterboxSampling) {
        let golden = golden();
        let (logits, history) = (floats(&golden, "medium.logits"), tokens(&golden, "medium.tokens"));
        let sampling = sampling.checked().unwrap();
        let mut left_out = 0;
        for (row, expected) in tokens(&golden, "medium.rows").iter().zip(expected.chunks(SPEECHES)) {
            let row = *row as usize;
            let earlier = if row == 0 { &[START] } else { &history[..row] };
            let mut actual = vec![0.0; SPEECHES];
            candidates(&logits[row * SPEECHES..][..SPEECHES], earlier, &sampling)
                .iter()
                .for_each(|&(id, p)| actual[id as usize] = p);
            for (expected, actual) in expected.iter().zip(&actual) {
                assert_eq!(*expected > 0.0, *actual > 0.0, "row {row}");
                assert!((expected - actual).abs() < 1e-5, "row {row}: {expected} {actual}");
                left_out += usize::from(*actual == 0.0);
            }
        }
        assert!(left_out > 0 || sampling.top_p == 1.0);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn candidates_match_transformers() {
        compare_with_transformers(&floats(&golden(), "medium.probabilities"), ChatterboxSampling::default());
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn settings_match_transformers() {
        let golden = Weights::open(model("chatterbox_nano_settings_golden.ktw")).unwrap();
        for (i, numbers) in floats(&golden, "settings").as_chunks::<4>().0.iter().enumerate() {
            let [temperature, top_p, top_k, repetition_penalty] = *numbers;
            let sampling = ChatterboxSampling { temperature, top_p, top_k: top_k as usize, repetition_penalty };
            compare_with_transformers(&floats(&golden, &format!("probabilities.{i}")), sampling);
        }
    }

    #[test]
    fn impossible_settings_are_refused() {
        let usual = ChatterboxSampling::default();
        usual.checked().unwrap();
        ChatterboxSampling { temperature: 0.01, top_p: 1.0, top_k: usize::MAX, repetition_penalty: 100.0 }
            .checked()
            .unwrap();
        for wrong in [0.0, -1.0, 101.0, f32::NAN, f32::INFINITY] {
            assert!(ChatterboxSampling { temperature: wrong, ..usual }.checked().is_err(), "{wrong}");
            assert!(ChatterboxSampling { top_p: wrong, ..usual }.checked().is_err(), "{wrong}");
            assert!(ChatterboxSampling { repetition_penalty: wrong, ..usual }.checked().is_err(), "{wrong}");
        }
        assert!(ChatterboxSampling { top_k: 0, ..usual }.checked().is_err());
    }

    #[test]
    fn one_sound_to_choose_from_is_the_likeliest() {
        let one = ChatterboxSampling { top_k: 1, ..ChatterboxSampling::default() };
        assert_eq!(candidates(&[1.0, 3.0, 2.0], &[1], &one), [(1, 1.0)]);
    }

    #[test]
    fn one_sure_token_is_kept() {
        let mut logits = [0.0; 2000];
        logits[7] = 100.0;
        assert_eq!(usual(&logits, &[]), [(7, 1.0)]);
        assert_eq!(usual(&[3.0], &[0]), [(0, 1.0)]);
    }

    #[test]
    fn the_penalty_comes_last() {
        // Token 1 stays among the best 95%, whatever the penalty makes of it.
        let of = |earlier: &[u32]| usual(&[2.0, 2.0, -9.0], earlier);
        assert_eq!(of(&[]), [(0, 0.5), (1, 0.5)]);
        let share = 1.0 / (1.0 + (2.5f32 - 2.5 / 1.2).exp());
        assert!((of(&[1, 1])[1].1 - share).abs() < 1e-6);
        let of = usual(&[-1.0, -1.0], &[0]);
        assert!((of[0].1 - 1.0 / (1.0 + 0.25f32.exp())).abs() < 1e-6, "{of:?}");
    }

    #[test]
    fn draws_follow_the_probabilities() {
        let logits: Vec<f32> = [0.4f32, 0.1, 0.19, 0.06, 0.25].iter().map(|p| p.ln() * 0.8).collect();
        let (expected, mut random, mut counts) = (usual(&logits, &[]), Random::new(1, 0), [0; 5]);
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
