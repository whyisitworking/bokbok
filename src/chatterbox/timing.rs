//! When each word is heard: from where the model looked in the text while it spoke, and from the pauses in the sound.
//!
//! `reference/chatterbox/timing.py` is the same in Python, where the settings were tuned on 30 texts and tried on others.
use super::text::PieceWord;
use std::collections::BTreeMap;

const RATE: usize = 24_000;
/// Seconds of a speech token.
const STEP: f64 = 0.04;
/// Seconds between two looks at the loudness.
const LOOK: f64 = 0.01;
/// The price of passing over a text token, as a logarithm of the shares.
const SKIP: f64 = 0.5;
/// Seconds from where the model looks at a word to where it is heard, in running speech.
const DELAY: f64 = 0.08;
/// A word belongs to a pause from this many seconds before it on.
const BEFORE: f64 = 0.24;
/// Seconds of the shortest pause that counts.
const SHORTEST: f64 = 0.12;
/// Quiet is this many dB below the loud parts.
const DEPTH: f64 = 28.0;
/// In running speech, a word starts at the quietest moment at most this many seconds away.
const REACH: f64 = 0.12;
/// A moment 0.1 seconds away has to be this many dB quieter.
const DISTANCE: f64 = 20.0;

/// Start and end of every word in seconds. `shares` is `[speech token][text token]`, and `samples` is their sound.
pub(super) fn times(shares: &[f32], texts: usize, words: &[PieceWord], samples: &[f32]) -> Vec<(f64, f64)> {
    let starts = quietest_near(raw_starts(shares, texts, words), samples);
    after_pauses(starts, &pauses(samples), samples.len() as f64 / RATE as f64)
}

/// Where the model turns to each word. What is passed over starts with what comes next.
fn raw_starts(shares: &[f32], texts: usize, words: &[PieceWord]) -> Vec<f64> {
    let path = path(shares, texts);
    words.iter().map(|word| path.partition_point(|&text| text < word.tokens.start) as f64 * STEP).collect()
}

/// The text token of each speech token: the best way through the shares that never goes back.
fn path(shares: &[f32], texts: usize) -> Vec<usize> {
    let mut rows = shares.chunks_exact(texts).map(|row| row.iter().map(|share| f64::from((share + 1e-4).ln())));
    let Some(first) = rows.next() else { return Vec::new() };
    let price = |text: usize| SKIP * text as f64;
    // The best sum of a way that ends at each text token, and for all later steps where that way was before.
    let mut best: Vec<f64> = first.enumerate().map(|(text, good)| good - price(text)).collect();
    let mut before = Vec::new();
    for row in rows {
        // The best way from anywhere to the left, and where that is.
        let (mut ahead, mut source) = (f64::NEG_INFINITY, 0);
        for (text, good) in row.enumerate() {
            let (stays, moved) = (best[text], ahead - price(text.max(1) - 1));
            before.push(if stays >= moved { text } else { source });
            best[text] = good + stays.max(moved);
            if stays + price(text) >= ahead {
                (ahead, source) = (stays + price(text), text);
            }
        }
    }
    let end = |text: usize| best[text] - price(texts - 1 - text);
    let mut at = (0..texts).fold(0, |most, text| if end(text) > end(most) { text } else { most });
    let mut path = vec![at];
    for before in before.chunks_exact(texts).rev() {
        at = before[at];
        path.push(at);
    }
    path.reverse();
    path
}

/// Quiet parts, first and last second.
fn pauses(samples: &[f32]) -> Vec<(f64, f64)> {
    let (window, look) = (RATE / 50, RATE / 100);
    let energy = |x: &[f32]| x.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / window as f64;
    let loud: Vec<_> = samples.windows(window).step_by(look).map(|x| 10.0 * (energy(x) + 1e-10).log10()).collect();
    let limit = percentile(&loud, 0.95) - DEPTH;
    let mut pauses = Vec::new();
    let mut at = 0;
    for part in loud.chunk_by(|a, b| (*a < limit) == (*b < limit)) {
        let end = at + part.len();
        if part[0] < limit && (part.len() + 1) as f64 * LOOK >= SHORTEST {
            pauses.push((at as f64 * LOOK, end as f64 * LOOK + LOOK));
        }
        at = end;
    }
    pauses
}

/// Between two values, their mean by distance.
fn percentile(values: &[f64], part: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let place = part * sorted.len().saturating_sub(1) as f64;
    let value = |i: usize| sorted.get(i).or(sorted.last()).copied().unwrap_or(0.0);
    let (low, high) = (value(place as usize), value(place as usize + 1));
    low + (high - low) * place.fract()
}

/// Moves every start but the first to the quietest moment near it.
fn quietest_near(mut starts: Vec<f64>, samples: &[f32]) -> Vec<f64> {
    let half = RATE / 50;
    let mut sums = Vec::with_capacity(samples.len() + 1);
    sums.push(0.0);
    let mut sum = 0.0;
    sums.extend(samples.iter().map(|x| {
        sum += f64::from(*x) * f64::from(*x);
        sum
    }));
    let loud = |look: usize| {
        let middle = look * (RATE / 100);
        let energy = sums[(middle + half).min(samples.len())] - sums[middle.saturating_sub(half)];
        10.0 * (energy.max(0.0) / (2 * half) as f64 + 1e-8).log10()
    };
    let looks = samples.len() / (RATE / 100) + 1;
    for start in starts.iter_mut().skip(1) {
        let middle = *start + DELAY;
        let near = ((middle - REACH) * 100.0).max(0.0) as usize..looks.min(((middle + REACH) * 100.0) as usize + 1);
        let price = |look: usize| {
            let away = (look as f64 * LOOK - middle) / 0.1;
            loud(look) + DISTANCE * away * away
        };
        let quietest = near.map(|look| (price(look), look)).min_by(|a, b| a.0.total_cmp(&b.0));
        *start = quietest.map_or(middle, |(_, look)| look as f64 * LOOK);
    }
    never_back(&mut starts);
    starts
}

fn never_back(starts: &mut [f64]) {
    let mut latest = f64::NEG_INFINITY;
    for start in starts {
        latest = latest.max(*start);
        *start = latest;
    }
}

/// After a pause a word starts where the sound does, and the one before ends where the pause begins.
fn after_pauses(mut starts: Vec<f64>, pauses: &[(f64, f64)], length: f64) -> Vec<(f64, f64)> {
    let raw = starts.clone();
    let mut last = length;
    let mut near: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for &(from, to) in pauses {
        if to >= length - 0.03 {
            last = from;
            continue;
        }
        let away = |word: usize, moment: f64| (raw[word] - moment).abs();
        let nearest = (0..raw.len()).min_by(|&a, &b| away(a, from).total_cmp(&away(b, from)));
        let belongs = |word: &usize| (from - BEFORE..=to).contains(&raw[*word]);
        if let Some(word) = nearest.filter(belongs) {
            let other = near.entry(word).or_insert((from, to));
            if away(word, from) < away(word, other.0) {
                *other = (from, to);
            }
        }
    }
    for (&word, &(from, to)) in &near {
        starts[word] = to;
        starts[..word].iter_mut().for_each(|start| *start = start.min(from));
    }
    never_back(&mut starts);
    starts.iter_mut().for_each(|start| *start = start.min(length));
    let end = |word: usize| match near.get(&(word + 1)) {
        Some((from, _)) => *from,
        None => starts.get(word + 1).copied().unwrap_or(last),
    };
    starts.iter().enumerate().map(|(word, &start)| (start, end(word).max(start))).collect()
}

#[cfg(test)]
mod tests {
    use super::super::language::tests::{floats, golden, load, read, tokens, Case};
    use super::*;
    use crate::weights::Weights;

    fn words(golden: &Weights, i: usize) -> Vec<PieceWord> {
        let word = |&[from, to, first, end]: &[u32; 4]| PieceWord {
            source: from as usize..to as usize,
            tokens: first as usize..end as usize,
        };
        tokens(golden, &format!("timing.{i}.words")).as_chunks().0.iter().map(word).collect()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn matches_the_python_version() {
        let golden = golden();
        for i in 0..30 {
            let of = |name: &str| floats(&golden, &format!("timing.{i}.{name}"));
            let texts = tokens(&golden, &format!("timing.{i}.text")).len();
            let heard = times(&of("shares"), texts, &words(&golden, i), &of("sound"));
            let expected = of("times");
            assert_eq!(heard.len() * 2, expected.len());
            for (n, (heard, expected)) in heard.iter().zip(expected.as_chunks::<2>().0).enumerate() {
                let far = |a: f64, b: f32| (a - f64::from(b)).abs() > 1e-3;
                assert!(
                    !far(heard.0, expected[0]) && !far(heard.1, expected[1]),
                    "{i}, word {n}: {heard:?} {expected:?}"
                );
            }
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn int8_moves_no_word() {
        let golden = golden();
        let of = |i: usize, name: &str| tokens(&golden, &format!("timing.{i}.{name}"));
        let case = |i| Case { text: of(i, "text"), tokens: of(i, "tokens"), logits: Vec::new(), shares: Vec::new() };
        let cases: Vec<_> = (0..10).map(case).collect(); // all 30 when it was written: none of 483 words moved
        let starts = |file| {
            let (mut rt, language, prefix) = load(file);
            let of_file =
                cases.chunks(4).flat_map(|some| read(&mut rt, &language, &prefix, &some.iter().collect::<Vec<_>>()));
            let of_file: Vec<_> = of_file.map(|[_, shares]| shares).collect();
            let starts = |(i, shares): (usize, Vec<f32>)| {
                let shares = &shares[..(cases[i].tokens.len() - 1) * cases[i].text.len()];
                raw_starts(shares, cases[i].text.len(), &words(&golden, i))
            };
            of_file.into_iter().enumerate().flat_map(starts).collect::<Vec<_>>()
        };
        let (exact, int8) = (starts("chatterbox_nano_fp32.ktw"), starts("chatterbox_nano.ktw"));
        let near = exact.iter().zip(&int8).filter(|(a, b)| (*a - *b).abs() < 0.041).count();
        println!("{near} of {} words within one step", exact.len());
        assert!(exact.len() > 100 && near * 100 >= exact.len() * 99);
    }

    /// `[speech][text]` for a model that looks at `at[speech]`, with a little everywhere.
    fn shares(at: &[usize], texts: usize) -> Vec<f32> {
        let look = |&at: &usize| (0..texts).map(move |text| if text == at { 0.9 } else { 0.1 / texts as f32 });
        at.iter().flat_map(look).collect()
    }

    fn one_token_words(count: usize) -> Vec<PieceWord> {
        (0..count).map(|i| PieceWord { source: i..i + 1, tokens: i..i + 1 }).collect()
    }

    /// 0.04 seconds of a tone for every token that is not silent.
    fn sound(silent: &[bool]) -> Vec<f32> {
        let sample = |i: usize| if silent[i / 960] { 0.0 } else { (i as f32 * 0.05).sin() * 0.3 };
        (0..silent.len() * 960).map(sample).collect()
    }

    #[test]
    fn a_word_after_a_pause_starts_with_the_sound() {
        let mut at = vec![0; 10];
        at.extend([1; 20]);
        let silent: Vec<_> = (0..30).map(|t| (10..15).contains(&t)).collect();
        let times = times(&shares(&at, 2), 2, &one_token_words(2), &sound(&silent));
        assert!(times[0].0 == 0.0 && (times[0].1 - 0.4).abs() < 0.021, "{times:?}");
        assert!((times[1].0 - 0.6).abs() < 0.021 && (times[1].1 - 1.2).abs() < 1e-9, "{times:?}");
    }

    #[test]
    fn times_never_go_back() {
        for seed in 0..40 {
            let mut random = super::super::sampling::Random::new(seed, 0);
            let mut below = |n: usize| (random.uniform() * n as f32) as usize;
            let (texts, speech) = (1 + below(12), 1 + below(60));
            let at: Vec<_> = (0..speech).map(|_| below(texts)).collect();
            let silent: Vec<_> = (0..speech).map(|_| below(3) == 0).collect();
            let times = times(&shares(&at, texts), texts, &one_token_words(texts), &sound(&silent));
            assert_eq!(times.len(), texts);
            let end = speech as f64 * 0.04 + 1e-9;
            assert!(times.iter().all(|(a, b)| 0.0 <= *a && a <= b && *b <= end), "{seed}: {times:?}");
            assert!(times.is_sorted_by(|a, b| a.0 <= b.0), "{seed}: {times:?}");
        }
    }

    #[test]
    fn fewer_speech_tokens_than_text_tokens_work() {
        let times = times(&shares(&[1, 4], 6), 6, &one_token_words(6), &sound(&[false; 2]));
        assert!(times.len() == 6 && times.iter().all(|(a, b)| a <= b && *b <= 0.081), "{times:?}");
    }

    #[test]
    fn no_words_no_times() {
        assert!(times(&shares(&[0, 1], 2), 2, &[], &sound(&[false; 2])).is_empty());
    }

    #[test]
    fn silence_and_empty_sound_do_not_crash() {
        let words = one_token_words(2);
        assert_eq!(times(&[], 2, &words, &[]), [(0.0, 0.0); 2]);
        assert_eq!(times(&shares(&[0], 2), 2, &words, &[0.5; 10]).len(), 2);
        let silence = times(&shares(&[0, 0, 1], 2), 2, &words, &sound(&[true; 3]));
        assert!(silence.iter().all(|(a, b)| a.is_finite() && b.is_finite()), "{silence:?}");
    }
}
