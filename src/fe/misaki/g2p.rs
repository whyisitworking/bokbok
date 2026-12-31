//! misaki's `G2P`: from text to one phoneme string.
//!
//! A word is looked up as a whole first, then in ever smaller pieces if it has several [parts](super::word::Part).
//! Words are handled from the last to the first, because the sound of "the" and "to" depends on what follows.
use super::fallback::{Fallback, FallbackWord};
use super::hints::Hint;
use super::lexicon::{is_infinitive_to, Lexicon, Runs};
use super::phonology::{is_consonant, is_pause, is_vowel, respell_taps, Emphasis, PRIMARY};
use super::split::Splitter;
use super::word::{written, Context, Part};
use crate::error::Result;
use crate::fe::unicode;
use crate::weights::Weights;
use std::collections::BTreeSet;
use std::ops::Range;

/// Characters that may be silent inside a word.
fn is_joiner(c: char) -> bool {
    "',-._‘’/".contains(c)
}

/// The phonemes of a word or a punctuation mark, as misaki has them in one piece.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpokenToken {
    pub phonemes: String,
    /// Whether a space follows.
    pub space_after: bool,
}

/// The result of [`G2p::pronounce`].
#[derive(Clone, Debug, Default)]
pub struct Pronunciation {
    /// The phonemes of the whole text, with spaces and punctuation.
    pub phonemes: String,
    /// The same in misaki's pieces.
    pub tokens: Vec<SpokenToken>,
    /// The text up to every space, with its share of the phonemes.
    pub words: Vec<(String, String)>,
    /// Words that were not in the lexicon, from the last to the first.
    pub fallback: Vec<FallbackWord>,
    /// Text that nothing could pronounce: characters, and whole words of nothing else.
    pub skipped: Vec<String>,
}

/// The grapheme-to-phoneme converter.
pub struct G2p {
    splitter: Splitter,
    lexicon: Lexicon,
    fallback: Fallback,
}

impl G2p {
    /// Loads everything from the front end's data file.
    pub fn load(weights: &Weights) -> Result<Self> {
        Ok(G2p {
            splitter: Splitter::load(weights)?,
            lexicon: Lexicon::load(weights)?,
            fallback: Fallback::load(weights)?,
        })
    }

    /// Whether to read digits within unknown words, such as "10km", as whole numbers.
    pub fn say_whole_numbers(&mut self, whole: bool) {
        self.fallback.say_whole_numbers(whole);
    }

    /// Pronounces `text`, which should not begin with a space, with the hints for its characters.
    pub fn pronounce(&mut self, text: &[char], hints: &[(Range<usize>, Hint)]) -> Pronunciation {
        let mut words = self.splitter.words(text, hints);
        let mut speaker =
            Speaker { lexicon: &self.lexicon, fallback: &mut self.fallback, result: Pronunciation::default() };
        let mut context = Context::default();
        for word in words.iter_mut().rev() {
            context = match &mut word[..] {
                [part] => speaker.say_word(part, context),
                parts => speaker.say_parts(parts, context),
            };
        }
        let mut result = speaker.result;
        let mut is_word_open = false;
        for word in &words {
            let phonemes = respell_taps(&joined_phonemes(word));
            for (i, (text, sounds)) in between_spaces(word, &phonemes).into_iter().enumerate() {
                match result.words.last_mut().filter(|_| is_word_open && i == 0) {
                    Some(open) => {
                        open.0 += &text;
                        open.1 += &sounds;
                    }
                    None => result.words.push((text, sounds)),
                }
            }
            result.phonemes += &phonemes;
            is_word_open = !word.last().is_some_and(|part| part.space_after);
            if !is_word_open {
                result.phonemes.push(' ');
            }
            result.tokens.push(SpokenToken { phonemes, space_after: !is_word_open });
        }
        result
    }
}

/// Cuts a word where it has a line break or a tab, which to misaki are parts like any other. Gives each piece its share
/// of the word's phonemes; either can be empty.
fn between_spaces(word: &[Part], phonemes: &str) -> Vec<(String, String)> {
    let is_break = |part: &Part| part.text.chars().all(unicode::is_space);
    let runs: Vec<&[Part]> = word.split(is_break).collect();
    if runs.len() == 1 {
        return vec![(written(word), phonemes.to_string())];
    }
    let count = |phonemes: &str| phonemes.chars().filter(|&c| c != ' ').count();
    let share = |run: &&[Part]| run.iter().filter_map(|part| part.phonemes.as_deref()).map(count).sum();
    let mut shares: Vec<usize> = runs.iter().map(share).collect();
    // The fallback pronounces all of a word at once and leaves that with the first part. It puts spaces between what it
    // read separately.
    if word.iter().skip(1).all(|part| part.phonemes.as_deref().is_none_or(str::is_empty)) {
        shares.fill(0);
        let has_letters = |run: &[Part]| run.iter().any(|part| part.text.chars().any(unicode::is_alnum));
        let mut spoken = (0..runs.len()).filter(|&i| has_letters(runs[i]));
        let mut run = spoken.next().unwrap_or(0);
        for sounds in phonemes.split(' ').filter(|sounds| !sounds.is_empty()) {
            shares[run] += count(sounds);
            run = spoken.next().unwrap_or(run);
        }
    }
    let mut sounds = phonemes.chars().filter(|&c| c != ' ');
    runs.iter().zip(shares).map(|(run, share)| (written(run), sounds.by_ref().take(share).collect())).collect()
}

/// Pronounces the words of one text.
struct Speaker<'g> {
    lexicon: &'g Lexicon,
    fallback: &'g mut Fallback,
    /// What the fallback did so far.
    result: Pronunciation,
}

impl Speaker<'_> {
    fn say_word(&mut self, word: &mut Part, context: Context) -> Context {
        if word.phonemes.is_none() {
            word.phonemes = self.lexicon.pronounce(word, &context).or_else(|| self.ask_fallback(&word.text));
        }
        context_before(word, word.phonemes.as_deref(), context)
    }

    /// Pronounces a word of several parts: finds the longest run up to the end that the lexicon knows, then
    /// goes on with what is left before it. If some part is unknown, the whole word goes to the fallback.
    fn say_parts(&mut self, parts: &mut [Part], mut context: Context) -> Context {
        let (mut start, mut end) = (0, parts.len());
        let runs = Runs::new(parts);
        while start < end {
            let run = &mut parts[start..end];
            let is_worth_it = runs.may_be_known(start, end) && !run.iter().any(Part::is_settled);
            let merged = if is_worth_it { Part::merged(run) } else { None };
            let known = merged.and_then(|merged| Some((self.lexicon.pronounce(&merged, &context)?, merged)));
            if let Some((phonemes, merged)) = known {
                context = context_before(&merged, Some(&phonemes), context);
                say_together(run, Some(phonemes));
                (start, end) = (0, start);
            } else if start + 1 < end {
                start += 1;
            } else {
                end -= 1;
                start = 0;
                let part = &mut parts[end];
                if part.phonemes.is_some() {
                    continue;
                }
                if !part.text.chars().all(is_joiner) {
                    let phonemes = self.ask_fallback(&written(parts));
                    say_together(parts, phonemes);
                    return context;
                }
                part.phonemes = Some(String::new());
            }
        }
        balance_stress(parts);
        context
    }

    fn ask_fallback(&mut self, word: &str) -> Option<String> {
        let answer = self.fallback.pronounce(word);
        self.result.skipped.extend(answer.skipped);
        let phonemes = answer.word.as_ref().map(|word| word.phonemes.clone());
        self.result.fallback.extend(answer.word);
        phonemes
    }
}

/// Gives the phonemes of a run of parts to the first one; the others are silent.
fn say_together(parts: &mut [Part], phonemes: Option<String>) {
    if let Some((first, others)) = parts.split_first_mut() {
        first.phonemes = phonemes;
        others.iter_mut().for_each(|part| part.phonemes = Some(String::new()));
    }
}

/// The context for the word before `word` (`token_context`).
fn context_before(word: &Part, phonemes: Option<&str>, context: Context) -> Context {
    let first_sound = phonemes.unwrap_or_default().chars().find_map(|c| {
        if is_pause(c) {
            Some(None)
        } else if is_vowel(c) || is_consonant(c) {
            Some(Some(is_vowel(c)))
        } else {
            None
        }
    });
    Context {
        vowel_follows: first_sound.unwrap_or(context.vowel_follows),
        to_follows: is_infinitive_to(&word.text, word.tag),
    }
}

/// Whether the parts of a word are heard as separate words: it has a space or a slash inside, or mixes
/// letters, digits and other characters.
fn is_spoken_apart(text: &str) -> bool {
    if text.contains([' ', '/']) {
        return true;
    }
    let kinds: BTreeSet<u8> = text
        .chars()
        .filter(|&c| !is_joiner(c))
        .map(|c| match c {
            _ if unicode::is_alpha(c) => 0,
            '0'..='9' => 1,
            _ => 2,
        })
        .collect();
    kinds.len() > 1
}

/// `resolve_tokens`: settles silent parts, and keeps a compound from having too many primary stresses.
fn balance_stress(parts: &mut [Part]) {
    let is_apart = is_spoken_apart(&written(parts));
    let last = parts.len().saturating_sub(1);
    for (i, part) in parts.iter_mut().enumerate() {
        if part.phonemes.is_some() {
            part.space_before_phonemes = is_apart && i > 0;
        } else if i == last && part.text.chars().all(is_pause) && part.text.chars().count() == 1 {
            part.phonemes = Some(part.text.clone());
        } else if part.text.chars().all(is_joiner) {
            part.phonemes = Some(String::new());
        }
    }
    if is_apart {
        return;
    }
    // (has primary stress, weight, index) of the parts that are heard
    let mut heard: Vec<(bool, usize, usize)> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if let Some(phonemes) = part.phonemes.as_deref().filter(|phonemes| !phonemes.is_empty()) {
            heard.push((phonemes.contains(PRIMARY), stress_weight(phonemes), i));
        }
    }
    // a single letter keeps its stress: "T-shirt"
    if let [(.., first), (.., second)] = heard[..] {
        if parts[first].text.chars().count() == 1 {
            reduce_stress(&mut parts[second]);
            return;
        }
    }
    let stressed = heard.iter().filter(|part| part.0).count();
    if heard.len() < 2 || stressed <= heard.len().div_ceil(2) {
        return;
    }
    heard.sort_unstable();
    heard.iter().take(heard.len() / 2).for_each(|&(.., i)| reduce_stress(&mut parts[i]));
}

fn reduce_stress(part: &mut Part) {
    part.phonemes = part.phonemes.as_deref().map(|phonemes| Emphasis::Reduced.apply(phonemes));
}

/// How much there is to hear in a part; diphthongs and affricates count twice.
fn stress_weight(phonemes: &str) -> usize {
    phonemes.chars().map(|c| if "AIOQWYʤʧ".contains(c) { 2 } else { 1 }).sum()
}

/// The phonemes of all parts of a word.
fn joined_phonemes(word: &[Part]) -> String {
    let mut joined = String::new();
    for part in word {
        let phonemes = part.phonemes.as_deref().unwrap_or_default();
        let ends_open = joined.chars().next_back().is_some_and(|c| !unicode::is_space(c));
        if part.space_before_phonemes && ends_open && !phonemes.is_empty() {
            joined.push(' ');
        }
        joined += phonemes;
    }
    joined
}

#[cfg(test)]
mod tests {
    use super::super::word::Tag;
    use super::*;

    #[test]
    fn mixed_words_are_spoken_apart() {
        assert!(is_spoken_apart("and/or") && is_spoken_apart("B2B") && is_spoken_apart("C#"));
        assert!(!is_spoken_apart("mother-in-law") && !is_spoken_apart("2-3"));
    }

    #[test]
    fn context_skips_marks_and_stops_at_pauses() {
        let word = Part::new("to".to_string(), Tag::TO, true);
        let context = context_before(&word, Some("ˈæpəl"), Context::default());
        assert_eq!((context.vowel_follows, context.to_follows), (Some(true), true));
        assert_eq!(context_before(&word, Some(","), context).vowel_follows, None);
        assert_eq!(context_before(&word, Some(""), context).vowel_follows, Some(true));
    }
}
