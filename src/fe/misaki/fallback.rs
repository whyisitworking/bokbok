//! What pronounces the words misaki's lexicon does not know: CMUdict for the whole word, else for its
//! hyphenated parts, else the [`Bart`] model. Digits are read one by one, or as whole numbers for Kokoro.
use super::phonology::{respell_taps, with_s};
use crate::error::Result;
use crate::fe::bart::Bart;
use crate::fe::data::{text, StrTable};
use crate::fe::num2words::{cardinal, digit_name};
use crate::fe::unicode;
use crate::weights::Weights;
use std::collections::HashMap;
use std::fmt;

/// Where the pronunciation of a word outside the lexicon came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The CMU pronouncing dictionary.
    CmuDict,
    /// The BART model, which guesses from the spelling.
    Bart,
    /// The dictionary for some parts of the word, the model for others.
    Both,
}

impl Source {
    /// The source of a word whose parts have the sources `self` and `other`.
    fn and(self, other: Source) -> Source {
        if self == other {
            self
        } else {
            Source::Both
        }
    }
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Source::CmuDict => "CMUdict",
            Source::Bart => "BART",
            Source::Both => "BART+CMUdict",
        })
    }
}

/// A word that is not in the lexicon, and how it was pronounced instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FallbackWord {
    /// The word as written.
    pub word: String,
    /// Its pronunciation.
    pub phonemes: String,
    /// Where that came from.
    pub source: Source,
}

/// The result of [`Fallback::pronounce`].
#[derive(Debug, Default)]
pub struct Answer {
    /// The word with its pronunciation, unless nothing in it can be said.
    pub word: Option<FallbackWord>,
    /// What could not be said: single characters, or the whole word after them.
    pub skipped: Vec<String>,
}

/// Pronounces unknown words.
pub struct Fallback {
    cmu_dict: StrTable,
    bart: Bart,
    /// What the model said before; it is slow compared with everything else.
    memo: HashMap<String, String>,
    /// Whether "10km" is "ten km" and not "one zero km".
    says_whole_numbers: bool,
}

/// The pronunciation of a word or a piece of one.
struct Spoken {
    phonemes: String,
    source: Source,
}

impl Spoken {
    fn followed_by(self, next: Spoken) -> Spoken {
        Spoken { phonemes: format!("{} {}", self.phonemes, next.phonemes), source: self.source.and(next.source) }
    }
}

/// A stretch of a word that is handled in one way.
#[derive(Debug, PartialEq, Eq)]
enum Stretch<'a> {
    Digits(&'a [char]),
    /// Characters the model can read
    Letters(&'a [char]),
    Other(char),
}

/// Cuts a word into its stretches. A character that is both a digit and readable counts as a digit unless it
/// follows letters.
fn stretches<'w>(word: &'w [char], graphemes: &[char]) -> Vec<Stretch<'w>> {
    fn split_run(s: &[char], accept: impl Fn(char) -> bool) -> (&[char], &[char]) {
        s.split_at(s.iter().position(|&c| !accept(c)).unwrap_or(s.len()))
    }
    let mut stretches = Vec::new();
    let mut rest = word;
    while let Some((&first, after_first)) = rest.split_first() {
        let (stretch, after) = if unicode::is_decimal(first) {
            let (digits, after) = split_run(rest, unicode::is_decimal);
            (Stretch::Digits(digits), after)
        } else if graphemes.contains(&first) {
            let (letters, after) = split_run(rest, |c| graphemes.contains(&c));
            (Stretch::Letters(letters), after)
        } else {
            (Stretch::Other(first), after_first)
        };
        stretches.push(stretch);
        rest = after;
    }
    stretches
}

/// Writes out the numbers in a word: "1.5kg" becomes " one point five kg". Digits after a zero are left, as in codes.
fn write_out_numbers(word: &[char]) -> Vec<char> {
    let digits = |s: &[char]| s.iter().take_while(|&&c| unicode::is_decimal(c)).count();
    let mut out = Vec::with_capacity(word.len());
    let mut rest = word;
    while let Some(&first) = rest.first() {
        let mut len = digits(rest);
        if len == 0 {
            out.push(first);
            rest = &rest[1..];
            continue;
        }
        // thousands, as in "1,000"
        while rest.get(len) == Some(&',') && digits(&rest[len + 1..]) == 3 {
            len += 4;
        }
        let whole = unicode::ascii_digits(rest[..len].iter().copied().filter(|&c| c != ','));
        let whole = whole.filter(|whole| whole == "0" || !whole.starts_with('0'));
        let mut fraction = match &rest[len..] {
            ['.', after @ ..] => &after[..digits(after)],
            _ => &[],
        };
        // "1.2.3" is a version, and not a number
        let after = &rest[len..][if fraction.is_empty() { 0 } else { 1 + fraction.len() }..];
        let follows_point = out.last() == Some(&'.');
        if follows_point || matches!(after, ['.', c, ..] if unicode::is_decimal(*c)) {
            fraction = &[];
        }
        match whole.and_then(|whole| cardinal(&whole)) {
            Some(name) => {
                let mut words = vec![name.replace(" and ", " ").replace(',', "")];
                if !fraction.is_empty() {
                    words.push("point".to_string());
                    let names = fraction.iter().filter_map(|&digit| digit_name(digit));
                    words.extend(names.map(str::to_string));
                    len += 1 + fraction.len();
                }
                out.extend(format!(" {} ", words.join(" ")).chars());
            }
            None => out.extend(&rest[..len]),
        }
        rest = &rest[len..];
    }
    out
}

/// The plain Latin spelling of letters that do not decompose into a letter and an accent.
fn transliterate(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for c in word.chars() {
        match c {
            'ø' => out.push('o'),
            'Ø' => out.push('O'),
            'ß' => out.push_str("ss"),
            'æ' => out.push_str("ae"),
            'Æ' => out.push_str("AE"),
            'œ' => out.push_str("oe"),
            'Œ' => out.push_str("OE"),
            'ł' => out.push('l'),
            'Ł' => out.push('L'),
            'đ' => out.push('d'),
            'Đ' => out.push('D'),
            '’' => out.push('\''),
            _ => out.push(c),
        }
    }
    out
}

impl Fallback {
    /// Loads CMUdict and the model from the front end's data file.
    pub fn load(weights: &Weights) -> Result<Self> {
        Ok(Fallback {
            cmu_dict: StrTable::open(weights, "lex.cmu")?,
            bart: Bart::load(weights)?,
            memo: HashMap::new(),
            says_whole_numbers: false,
        })
    }

    /// Whether to read digits within words as whole numbers.
    pub fn say_whole_numbers(&mut self, whole: bool) {
        self.says_whole_numbers = whole;
    }

    /// Pronounces a word.
    pub fn pronounce(&mut self, word: &str) -> Answer {
        let mut latin: Vec<char> = transliterate(word).chars().collect();
        // Before "2½" becomes "21⁄2", and "10²" "102".
        if self.says_whole_numbers {
            latin = write_out_numbers(&latin);
        }
        let mut unaccented = unicode::nfkd(latin);
        unaccented.retain(|&c| unicode::combining_class(c) == 0);
        let mut spoken: Vec<Spoken> = Vec::new();
        let mut skipped = Vec::new();
        for stretch in stretches(&unaccented, self.bart.graphemes()) {
            match stretch {
                Stretch::Digits(digits) => {
                    let names = digits.iter().filter_map(|&digit| digit_name(digit));
                    spoken.extend(names.map(|name| self.say(name)));
                }
                Stretch::Letters(letters) => {
                    let letters: String = letters.iter().collect();
                    let word = letters.trim_matches(['\'', '-', '.']);
                    if !word.is_empty() {
                        spoken.push(self.say(word));
                    }
                }
                Stretch::Other(c) if unicode::is_space(c) => {}
                Stretch::Other(c) => skipped.push(c.to_string()),
            }
        }
        // the model can be silent, which still makes it a source
        let source = spoken.iter().map(|spoken| spoken.source).reduce(Source::and);
        let phonemes: Vec<String> =
            spoken.into_iter().map(|spoken| spoken.phonemes).filter(|phonemes| !phonemes.is_empty()).collect();
        let Some(source) = source.filter(|_| !phonemes.is_empty()) else {
            skipped.push(word.to_string());
            return Answer { word: None, skipped };
        };
        Answer { word: Some(FallbackWord { word: word.to_string(), phonemes: phonemes.join(" "), source }), skipped }
    }

    /// Says a word that has only characters the model can read.
    fn say(&mut self, word: &str) -> Spoken {
        match self.look_up(word) {
            Some(phonemes) if !phonemes.is_empty() => return Spoken { phonemes, source: Source::CmuDict },
            None if word.contains('-') => {
                let parts = word.split('-').filter(|part| !part.is_empty());
                if let Some(spoken) = parts.map(|part| self.say(part)).reduce(Spoken::followed_by) {
                    return spoken;
                }
            }
            _ => {}
        }
        Spoken { phonemes: self.ask_model(word), source: Source::Bart }
    }

    /// Looks a word up in CMUdict, a possessive also by its stem.
    fn look_up(&self, word: &str) -> Option<String> {
        let word = unicode::lower(word);
        if let Some(phonemes) = self.cmu_dict.get(&word) {
            return Some(text(phonemes));
        }
        with_s(&text(self.cmu_dict.get(word.strip_suffix("'s")?)?))
    }

    fn ask_model(&mut self, word: &str) -> String {
        /// Keeps the memo from growing forever in an app that runs for long.
        const MAX_WORDS: usize = 20_000;
        if let Some(phonemes) = self.memo.get(word) {
            return phonemes.clone();
        }
        let phonemes = respell_taps(&self.bart.pronounce(word));
        if self.memo.len() >= MAX_WORDS {
            self.memo.clear();
        }
        self.memo.insert(word.to_string(), phonemes.clone());
        phonemes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_cut_by_what_can_read_them() {
        let word = ['a', 'b', '1', '2', '€', 'b'];
        let expected = [
            Stretch::Letters(&['a', 'b']),
            Stretch::Digits(&['1', '2']),
            Stretch::Other('€'),
            Stretch::Letters(&['b']),
        ];
        assert_eq!(stretches(&word, &['a', 'b']), expected);
    }

    #[test]
    fn numbers_in_words_are_written_out() {
        for (word, expected) in [
            ("10km", "ten km"),
            ("25°C", "twenty-five °C"),
            ("1.5kg", "one point five kg"),
            ("0.05mg", "zero point zero five mg"),
            ("1,000km", "one thousand km"),
            ("2,500.5km", "two thousand five hundred point five km"),
            ("1,23x", "one , twenty-three x"),
            ("10:30", "ten : thirty"),
            ("10:05", "ten :05"),
            ("x007", "x007"),
            ("v1.2.3b", "v one . two . three b"),
            ("5.", "five ."),
            ("٢٥km", "twenty-five km"),
            ("km", "km"),
        ] {
            let written: String = write_out_numbers(&word.chars().collect::<Vec<_>>()).iter().collect();
            assert_eq!(written.split_whitespace().collect::<Vec<_>>().join(" "), expected, "{word}");
        }
        let long: Vec<char> = "9".repeat(400).chars().collect();
        assert_eq!(write_out_numbers(&long), long);
    }

    #[test]
    fn whole_numbers_are_said_only_if_asked_for() {
        let Some(weights) = crate::fe::test_data() else { return };
        let mut fallback = Fallback::load(&weights).unwrap();
        let mut say = |word: &str, whole| {
            fallback.say_whole_numbers(whole);
            fallback.pronounce(word).word.unwrap().phonemes
        };
        assert_eq!(say("10km", false), "wˈʌn zˈɪɹO kˈAm");
        assert_eq!(say("10km", true), "tˈɛn kˈAm");
        for word in ["km", "2½kg", "1½lb", "2²km", "3①km", "½km"] {
            assert_eq!(say(word, true), say(word, false), "{word}");
        }
        assert_eq!(say("10²km", true), "tˈɛn tˈu kˈAm");
    }
}
