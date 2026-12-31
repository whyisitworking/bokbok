//! How misaki reads numbers (`get_number`): amounts, years, ordinals, digit by digit, or as a whole.
use super::lexicon::{Lexicon, Usage};
use super::phonology::{with_ed, with_ing, with_s, Emphasis};
use super::word::Currency;
use crate::fe::num2words;

/// The ending of a number such as "1980s" or "3rd".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Suffix {
    S,
    Ed,
    Ing,
    Ordinal,
}

/// Splits a word into a number (ASCII digits, commas and points, and a sign if `may_have_sign`) and its
/// ending. `None` if the word is something else.
fn split_number(word: &str, may_have_sign: bool) -> Option<(&str, Option<Suffix>)> {
    const SUFFIXES: [(&str, Suffix); 9] = [
        ("ing", Suffix::Ing),
        ("'d", Suffix::Ed),
        ("ed", Suffix::Ed),
        ("'s", Suffix::S),
        ("st", Suffix::Ordinal),
        ("nd", Suffix::Ordinal),
        ("rd", Suffix::Ordinal),
        ("th", Suffix::Ordinal),
        ("s", Suffix::S),
    ];
    let (number, suffix) = SUFFIXES
        .iter()
        .find_map(|&(ending, suffix)| Some((word.strip_suffix(ending)?, Some(suffix))))
        .unwrap_or((word, None));
    let unsigned = number.strip_prefix('-').filter(|_| may_have_sign).unwrap_or(number);
    let is_number = unsigned.bytes().any(|b| b.is_ascii_digit())
        && unsigned.bytes().all(|b| b.is_ascii_digit() || b == b',' || b == b'.');
    is_number.then_some((number, suffix))
}

fn is_all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Whether a number can be an amount of money: at most two digits after a single point.
fn is_amount(number: &str) -> bool {
    match number.split_once('.') {
        None => true,
        Some((_, cents)) => !cents.contains('.') && cents.len() < 3,
    }
}

fn is_zero(digits: &str) -> bool {
    digits.bytes().all(|b| b == b'0')
}

fn is_one(digits: &str) -> bool {
    digits.trim_start_matches('0') == "1"
}

/// The words of a number being read, as phonemes. Every step gives up with `None`.
struct NumberWords<'l> {
    lexicon: &'l Lexicon,
    words: Vec<String>,
}

impl NumberWords<'_> {
    fn say(&mut self, word: &str) -> Option<()> {
        self.say_as(word, Usage::default())
    }

    fn say_unstressed(&mut self, word: &str) -> Option<()> {
        self.say_as(word, Usage::stressed(Emphasis::None))
    }

    fn say_as(&mut self, word: &str, usage: Usage) -> Option<()> {
        self.words.push(self.lexicon.lookup(word, usage)?);
        Some(())
    }

    /// Says the words of a spelled-out number, without its "and"s.
    fn say_words(&mut self, words: &str) -> Option<()> {
        for word in words.split(|c: char| !c.is_ascii_lowercase()).filter(|&word| !word.is_empty() && word != "and") {
            match word {
                "point" => self.say_unstressed(word)?,
                _ => self.say(word)?,
            }
        }
        Some(())
    }

    fn say_cardinal(&mut self, digits: &str) -> Option<()> {
        self.say_words(&num2words::cardinal(digits)?)
    }

    fn say_each_digit(&mut self, digits: &str) -> Option<()> {
        (0..digits.len()).try_for_each(|i| self.say_cardinal(&digits[i..=i]))
    }

    /// A number that continues a word, as in "A380": "three eighty".
    fn say_continued(&mut self, digits: &str) -> Option<()> {
        if digits.starts_with('0') || digits.len() > 3 {
            return self.say_each_digit(digits);
        }
        match digits.split_at_checked(1) {
            Some((hundreds, rest)) if rest.len() == 2 && rest != "00" => {
                self.say_cardinal(hundreds)?;
                match rest.strip_prefix('0') {
                    Some(ones) => {
                        self.say_unstressed("O")?;
                        self.say_cardinal(ones)
                    }
                    None => self.say_cardinal(rest),
                }
            }
            _ => self.say_cardinal(digits),
        }
    }

    /// Numbers with several points, such as versions.
    fn say_dotted(&mut self, number: &str) -> Option<()> {
        for part in number.split('.').filter(|part| !part.is_empty()) {
            if part.starts_with('0') || (part.len() != 2 && !is_zero(&part[1..])) {
                self.say_each_digit(part)?;
            } else {
                self.say_cardinal(part)?;
            }
        }
        Some(())
    }

    /// "three dollars and fifty cents"
    fn say_amount(&mut self, number: &str, currency: Currency) -> Option<()> {
        let (whole, cents) = number.split_once('.').unwrap_or((number, ""));
        let mut parts = vec![(whole, currency.unit()), (cents, currency.subunit())];
        if is_zero(cents) {
            parts.truncate(1);
        } else if is_zero(whole) {
            parts.remove(0);
        }
        for (i, (digits, unit)) in parts.into_iter().enumerate() {
            if i > 0 {
                self.say("and")?;
            }
            self.say_cardinal(if digits.is_empty() { "0" } else { digits })?;
            if is_one(digits) || unit == "pence" {
                self.say(unit)?;
            } else {
                self.words.push(self.lexicon.plural(unit)?);
            }
        }
        Some(())
    }

    /// Any other number, given without commas.
    fn say_plain(&mut self, number: &str) -> Option<()> {
        match number.strip_prefix('.') {
            Some(fraction) => {
                self.say_words("point")?;
                self.say_each_digit(fraction)
            }
            None if number.contains('.') => self.say_words(&num2words::cardinal_float(number)?),
            None => self.say_cardinal(number),
        }
    }
}

impl Lexicon {
    /// Pronounces a word that is a number, if it is one.
    pub(super) fn number(&self, word: &str, currency: Option<Currency>, is_head: bool) -> Option<String> {
        let (number, suffix) = split_number(word, is_head)?;
        let is_ordinal = suffix == Some(Suffix::Ordinal);
        let mut reading = NumberWords { lexicon: self, words: Vec::new() };
        let unsigned = number.strip_prefix('-').unwrap_or(number);
        let is_negative = unsigned.len() != number.len();
        if is_negative {
            reading.say("minus")?;
        }
        let without_commas = unsigned.replace(',', "");
        let points = unsigned.matches('.').count();
        if is_all_digits(unsigned) && is_ordinal {
            reading.say_words(&num2words::ordinal(unsigned)?)?;
        } else if is_all_digits(unsigned) && unsigned.len() == 4 && currency.is_none() && !is_negative {
            reading.say_words(&num2words::year(unsigned)?)?;
        } else if !is_head && points == 0 {
            reading.say_continued(&without_commas)?;
        } else if !is_head || points > 1 {
            reading.say_dotted(&without_commas)?;
        } else if let Some(currency) = currency.filter(|_| is_amount(unsigned)) {
            reading.say_amount(&without_commas, currency)?;
        } else if is_ordinal && points == 0 {
            reading.say_words(&num2words::ordinal(&without_commas)?)?;
        } else {
            reading.say_plain(&without_commas)?;
        }
        if reading.words.is_empty() {
            return None;
        }
        let phonemes = reading.words.join(" ");
        match suffix {
            Some(Suffix::S) => with_s(&phonemes),
            Some(Suffix::Ed) => with_ed(&phonemes),
            Some(Suffix::Ing) => with_ing(&phonemes),
            Some(Suffix::Ordinal) | None => Some(phonemes),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fe::test_data;

    #[test]
    fn numbers_are_read_by_what_they_are() {
        let Some(weights) = test_data() else { return };
        let lexicon = Lexicon::load(&weights).unwrap();
        // what the number should sound like: the words, each as the lexicon has it
        let words = |words: &str| {
            let word = |word| match word {
                "point" | "O" => lexicon.lookup(word, Usage::stressed(Emphasis::None)).unwrap(),
                "dollars" | "cents" => lexicon.plural(word.trim_end_matches('s')).unwrap(),
                _ => lexicon.lookup(word, Usage::default()).unwrap(),
            };
            words.split(' ').map(word).collect::<Vec<_>>().join(" ")
        };
        let dollars = Some(Currency::Dollar);
        for (number, currency, is_head, expected) in [
            ("1984", None, true, "nineteen eighty four"),
            ("1984", dollars, true, "one thousand nine hundred eighty four dollars"),
            ("1,250", None, true, "one thousand two hundred fifty"),
            ("21st", None, true, "twenty first"),
            ("-5", None, true, "minus five"),
            ("3.14", None, true, "three point one four"),
            (".50", None, true, "point five zero"),
            ("2.50", dollars, true, "two dollars and fifty cents"),
            ("1.01", dollars, true, "one dollar and one cent"),
            ("0.75", dollars, true, "seventy five cents"),
            // later parts of a word, as in "A380"
            ("380", None, false, "three eighty"),
            ("305", None, false, "three O five"),
            ("007", None, false, "zero zero seven"),
            ("2.0.11", None, false, "two zero eleven"),
        ] {
            assert_eq!(lexicon.number(number, currency, is_head), Some(words(expected)), "{number}");
        }
        assert_eq!(lexicon.number("1980s", None, true), with_s(&words("nineteen eighty")));
        assert_eq!(lexicon.number("x2", None, true), None);
        assert_eq!(lexicon.number(&"9".repeat(307), None, true), None);
    }

    #[test]
    fn numbers_and_endings_are_told_apart() {
        assert_eq!(split_number("1980s", true), Some(("1980", Some(Suffix::S))));
        assert_eq!(split_number("-1,000.5", true), Some(("-1,000.5", None)));
        assert_eq!(split_number("-5", false), None);
        assert_eq!(split_number("21st", true), Some(("21", Some(Suffix::Ordinal))));
        assert_eq!(split_number("x2", true), None);
        assert_eq!(split_number(",", true), None);
    }

    #[test]
    fn amounts_have_at_most_two_decimals() {
        assert!(is_amount("1,250.75") && is_amount("5.") && is_amount("5"));
        assert!(!is_amount("1.255") && !is_amount("1.2.3"));
    }
}
