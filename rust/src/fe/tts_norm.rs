//! Expands English text to its spoken form before the G2P: dates, times, money, units, abbreviations,
//! symbols and numbers become words ("$2.50" -> "two dollars and fifty cents").
//!
//! The rules run one after another over the whole text, and their order matters: dates must be gone before
//! fractions are read, for example. Where the Python itself would raise (an ordinal with 307 digits), the
//! text is left as it is.
//!
//! Derived from KittenTTS tts_norm.py (Copyright KittenML, Apache-2.0). Changed: ported to Rust.
//! See THIRD_PARTY_NOTICES.md.
use super::corrections;
use super::num2words;
use super::regex::{Captures, Regex, Template};
use super::unicode;
use crate::error::Result;

pub(super) const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

/// Units after a number. The pattern tries longer ones first.
const UNITS: [(&str, &str); 30] = [
    ("km", "kilometres"),
    ("mi", "miles"),
    ("cm", "centimetres"),
    ("mm", "millimetres"),
    ("kg", "kilograms"),
    ("lb", "pounds"),
    ("lbs", "pounds"),
    ("oz", "ounces"),
    ("ml", "millilitres"),
    ("l", "litres"),
    ("ft", "feet"),
    ("in", "inches"),
    ("hr", "hours"),
    ("hrs", "hours"),
    ("min", "minutes"),
    ("mins", "minutes"),
    ("sec", "seconds"),
    ("secs", "seconds"),
    ("ms", "milliseconds"),
    ("gb", "gigabytes"),
    ("mb", "megabytes"),
    ("kb", "kilobytes"),
    ("tb", "terabytes"),
    ("hz", "hertz"),
    ("khz", "kilohertz"),
    ("mhz", "megahertz"),
    ("ghz", "gigahertz"),
    ("kw", "kilowatts"),
    ("mph", "miles per hour"),
    ("kph", "kilometres per hour"),
];

/// Abbreviated days and months, which count only as written here and with a point.
const DAYS_AND_MONTHS: [(&str, &str); 23] = [
    ("Mon", "Monday"),
    ("Tue", "Tuesday"),
    ("Tues", "Tuesday"),
    ("Wed", "Wednesday"),
    ("Weds", "Wednesday"),
    ("Thu", "Thursday"),
    ("Thur", "Thursday"),
    ("Thurs", "Thursday"),
    ("Fri", "Friday"),
    ("Sat", "Saturday"),
    ("Sun", "Sunday"),
    ("Jan", "January"),
    ("Feb", "February"),
    ("Mar", "March"),
    ("Apr", "April"),
    ("Jun", "June"),
    ("Jul", "July"),
    ("Aug", "August"),
    ("Sep", "September"),
    ("Sept", "September"),
    ("Oct", "October"),
    ("Nov", "November"),
    ("Dec", "December"),
];

/// Other abbreviations with a point, in any case.
const ABBREVIATIONS: [(&str, &str); 35] = [
    ("mr", "Mister"),
    ("mrs", "Missus"),
    ("ms", "Miss"),
    ("dr", "Doctor"),
    ("prof", "Professor"),
    ("rev", "Reverend"),
    ("hon", "Honourable"),
    ("ext", "extension"),
    ("approx", "approximately"),
    ("vs", "versus"),
    ("est", "estimated"),
    ("dept", "department"),
    ("univ", "university"),
    ("fig", "figure"),
    ("eq", "equation"),
    ("ref", "reference"),
    ("vol", "volume"),
    ("incl", "including"),
    ("excl", "excluding"),
    ("min", "minimum"),
    ("max", "maximum"),
    ("avg", "average"),
    ("mt", "mount"),
    ("ft", "fort"),
    ("appt", "appointment"),
    ("pp", "pages"),
    ("jr", "Junior"),
    ("sr", "Senior"),
    ("inc", "Incorporated"),
    ("ltd", "Limited"),
    ("corp", "Corporation"),
    ("mins", "minutes"),
    ("hrs", "hours"),
    ("wks", "weeks"),
    ("yrs", "years"),
];

const ROMAN_NUMERALS: [&str; 12] = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"];

fn symbol_words(symbol: char) -> Option<&'static str> {
    Some(match symbol {
        '%' => " percent ",
        '&' => " and ",
        '@' => " at ",
        '+' => " plus ",
        '=' => " equals ",
        '×' => " times ",
        '÷' => " divided by ",
        '<' => " less than ",
        '>' => " greater than ",
        '~' => " about ",
        '°' => " degrees ",
        '€' => " euros ",
        '£' => " pounds ",
        '¥' => " yen ",
        '©' => " copyright ",
        '™' => " trademark ",
        '§' => " section ",
        _ => return None,
    })
}

/// Straight quotes and simple dashes for the typographic ones.
fn plain_punctuation(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{2018}' | '\u{2019}' => "'",
        '\u{201C}' | '\u{201D}' => "\"",
        '\u{2014}' => " - ",
        '\u{2013}' => "-",
        '\u{2026}' => "...",
        _ => return None,
    })
}

/// Replaces single characters by strings.
fn replace_chars(text: &mut Vec<char>, replacement: impl Fn(char) -> Option<&'static str>) {
    if !text.iter().any(|&c| replacement(c).is_some()) {
        return;
    }
    let mut out = Vec::with_capacity(text.len() + 16);
    for &c in text.iter() {
        match replacement(c) {
            Some(replacement) => out.extend(replacement.chars()),
            None => out.push(c),
        }
    }
    *text = out;
}

// ---- numbers --------------------------------------------------------------------------------------

/// A non-negative integer of any length: ASCII digits without leading zeros.
pub(super) struct Integer(String);

impl Integer {
    /// `int(digits)` for decimal digits of any script; anything else is `None`.
    pub(super) fn parse(digits: &[char]) -> Option<Self> {
        let digit = |&c| {
            let value = unicode::digit_value(c).filter(|_| unicode::is_decimal(c))?;
            char::from_digit(value, 10)
        };
        let ascii: String = digits.iter().map(digit).collect::<Option<_>>()?;
        match (ascii.is_empty(), ascii.trim_start_matches('0')) {
            (true, _) => None,
            (false, "") => Some(Integer("0".to_string())),
            (false, significant) => Some(Integer(significant.to_string())),
        }
    }

    /// The number in a group of a match.
    pub(super) fn of_group(captures: &Captures, group: usize) -> Option<Self> {
        Self::parse(captures.get(group)?)
    }

    /// The value, or the largest `u64` if it is greater.
    pub(super) fn value(&self) -> u64 {
        self.0.parse().unwrap_or(u64::MAX)
    }

    /// "twelve"; numbers too large to name stay digits.
    pub(super) fn cardinal(&self) -> String {
        num2words::cardinal(&self.0).unwrap_or_else(|| self.0.clone())
    }

    /// "twelfth"
    pub(super) fn ordinal(&self) -> Option<String> {
        num2words::ordinal(&self.0)
    }

    /// "nineteen eighty-four", if the number looks like a year; else its cardinal.
    pub(super) fn year(&self) -> String {
        let year = (1100..=2099).contains(&self.value()).then(|| num2words::year(&self.0)).flatten();
        year.unwrap_or_else(|| self.cardinal())
    }
}

impl From<u64> for Integer {
    fn from(value: u64) -> Self {
        Integer(value.to_string())
    }
}

pub(super) fn cardinal(value: u64) -> String {
    Integer::from(value).cardinal()
}

/// The names of single digits, with spaces between them.
pub(super) fn digit_names(digits: &[char]) -> Option<String> {
    let name = |digit| Some(Integer::parse(std::slice::from_ref(digit))?.cardinal());
    Some(digits.iter().map(name).collect::<Option<Vec<_>>>()?.join(" "))
}

/// Reads a number with commas and possibly a point: "one thousand point five".
pub(super) fn decimal(number: &[char]) -> Option<String> {
    let number: Vec<char> = number.iter().copied().filter(|&c| c != ',').collect();
    if !number.iter().any(|&c| unicode::is_digit(c)) {
        return Some(number.into_iter().collect());
    }
    let Some(point) = number.iter().position(|&c| c == '.') else {
        return Some(Integer::parse(&number)?.cardinal());
    };
    let whole = if point == 0 { Integer::from(0) } else { Integer::parse(&number[..point])? };
    Some(format!("{} point {}", whole.cardinal(), digit_names(&number[point + 1..])?))
}

fn magnitude(letter: char) -> &'static str {
    match letter.to_ascii_lowercase() {
        'k' => "thousand",
        'm' => "million",
        'b' => "billion",
        't' => "trillion",
        _ => "",
    }
}

/// The number and `noun`, with an s unless there is exactly one.
fn counted(number: &Integer, noun: &str) -> String {
    let ending = if number.0 == "1" { "" } else { "s" };
    format!("{} {noun}{ending}", number.cardinal())
}

// ---- rules with a function ------------------------------------------------------------------------

/// Turns a match into words, or gives up and leaves the text as it is.
type Expansion = fn(&Captures) -> Option<String>;

/// "2024-03-05" -> "March fifth, twenty twenty-four"
fn iso_date(date: &Captures) -> Option<String> {
    let [year, month, day] = [1, 2, 3].map(|group| Integer::of_group(date, group));
    spoken_date(month?.value(), &day?, &year?)
}

/// "3/5/24" -> "March fifth, twenty twenty-four"
fn slash_date(date: &Captures) -> Option<String> {
    let [month, day, year] = [1, 2, 3].map(|group| Integer::of_group(date, group));
    let year = match year?.value() {
        year @ 0..=49 => year + 2000,
        year @ 50..=99 => year + 1900,
        year => year,
    };
    spoken_date(month?.value(), &day?, &year.into())
}

fn spoken_date(month: u64, day: &Integer, year: &Integer) -> Option<String> {
    let month = MONTHS.get(usize::try_from(month).ok()?.checked_sub(1)?)?;
    if !(1..=31).contains(&day.value()) {
        return None;
    }
    Some(format!("{month} {}, {}", day.ordinal()?, year.year()))
}

/// "March 5, 2024" -> "March fifth, twenty twenty-four"
fn written_date(date: &Captures) -> Option<String> {
    let (day, year) = (Integer::of_group(date, 2)?, Integer::of_group(date, 3)?);
    Some(format!("{} {}, {}", date.string(1), day.ordinal()?, year.year()))
}

/// "3:05 pm" -> "three oh five PM"
fn clock_time(time: &Captures) -> Option<String> {
    let (hour, minute) = (Integer::of_group(time, 1)?.value(), Integer::of_group(time, 2)?.value());
    if hour > 23 || minute > 59 {
        return None;
    }
    let (hour, half) = match time.get(3) {
        Some(half) => (hour, half_of_day(half)),
        None if hour == 0 => (12, " AM"),
        None => (hour, ""),
    };
    // with AM or PM, afternoon hours are read on the twelve-hour clock
    let hour = cardinal(if hour > 12 && !half.is_empty() { hour - 12 } else { hour });
    let spoken = match minute {
        0 if half.is_empty() => format!("{hour} o'clock"),
        0 => format!("{hour}{half}"),
        1..=9 => format!("{hour} oh {}{half}", cardinal(minute)),
        _ => format!("{hour} {}{half}", cardinal(minute)),
    };
    Some(with_final_point(time, spoken))
}

/// "3 p.m." -> "three PM"
fn bare_hour(time: &Captures) -> Option<String> {
    let hour = Integer::of_group(time, 1)?.value();
    let half = half_of_day(time.get(2)?);
    (1..=12).contains(&hour).then(|| with_final_point(time, format!("{}{half}", cardinal(hour))))
}

fn half_of_day(letters: &[char]) -> &'static str {
    match letters.first() {
        Some('a' | 'A') => " AM",
        _ => " PM",
    }
}

/// Keeps the point of an abbreviation such as "p.m." if it also ends the sentence.
fn with_final_point(captures: &Captures, spoken: String) -> String {
    let rest = captures.rest();
    let ends_sentence = match unicode::trim(rest).first() {
        None => true,
        Some(&next) => rest.first().is_some_and(|&c| unicode::is_space(c)) && unicode::is_upper(next),
    };
    let has_point = captures.get(0).is_some_and(|text| text.ends_with(&['.']));
    if has_point && ends_sentence {
        spoken + "."
    } else {
        spoken
    }
}

/// "555-123-4567" -> "five five five, one two three, four five six seven"
fn phone_number(number: &Captures) -> Option<String> {
    let digits: Vec<char> = number.get(0)?.iter().copied().filter(|&c| unicode::is_decimal(c)).collect();
    if !(7..=11).contains(&digits.len()) {
        return None;
    }
    let (country, local) = match &digits[..] {
        ['1', local @ ..] if local.len() == 10 => (Some("one".to_string()), local),
        _ => (None, &digits[..]),
    };
    let (area, rest) = local.split_at(3);
    let (exchange, line) = rest.split_at(3);
    let mut groups = Vec::from_iter(country);
    for group in [area, exchange, line] {
        groups.push(digit_names(group)?);
    }
    Some(groups.join(", "))
}

/// "$2.50" -> "two dollars and fifty cents", "$1.5M" -> "one point five million dollars"
fn money(amount: &Captures) -> Option<String> {
    let number: Vec<char> = amount.get(1)?.iter().copied().filter(|&c| c != ',').collect();
    let (whole, fraction) = match number.iter().position(|&c| c == '.') {
        Some(point) => (&number[..point], Some(&number[point + 1..])),
        None => (&number[..], None),
    };
    if let Some(&[letter]) = amount.get(2) {
        let number = match fraction {
            Some(fraction) => large_amount(whole, fraction)?,
            None => Integer::parse(whole)?.cardinal(),
        };
        return Some(format!("{number} {} dollars", magnitude(letter)));
    }
    let dollars = counted(&Integer::parse(whole)?, "dollar");
    let Some(fraction) = fraction else { return Some(dollars) };
    let cents: Vec<char> = fraction.iter().copied().chain(['0', '0']).take(2).collect();
    let cents = Integer::parse(&cents)?;
    Some(if cents.0 == "0" { dollars } else { format!("{dollars} and {}", counted(&cents, "cent")) })
}

/// The number before "million" and the like. The Python goes through a float here, so "2.0" is "two", and
/// whole parts beyond 2^53 are rounded.
fn large_amount(whole: &[char], fraction: &[char]) -> Option<String> {
    let ascii = |digits: &[char]| -> Option<String> {
        digits.iter().map(|&c| char::from_digit(unicode::digit_value(c)?, 10)).collect()
    };
    let value = num2words::parse_decimal(&format!("{}.{}", ascii(whole)?, ascii(fraction)?))?;
    if !value.is_finite() {
        return None;
    }
    let rounded = Integer(format!("{:.0}", value.trunc())).cardinal();
    Some(if value.fract() == 0.0 { rounded } else { format!("{rounded} point {}", digit_names(fraction)?) })
}

/// "1.2.3" -> "one point two point three"
fn version(version: &Captures) -> Option<String> {
    let part = |group| Some(Integer::of_group(version, group)?.cardinal());
    Some(format!("{} point {} point {}", part(1)?, part(2)?, part(3)?))
}

/// "3/4" -> "three quarters"
fn fraction(fraction: &Captures) -> Option<String> {
    let (top, bottom) = (Integer::of_group(fraction, 1)?.value(), Integer::of_group(fraction, 2)?.value());
    let name = match (top, bottom) {
        (1, 2) => "a half",
        (1, 3) => "a third",
        (2, 3) => "two thirds",
        (1, 4) => "a quarter",
        (3, 4) => "three quarters",
        (1, 8) => "an eighth",
        (_, 0) => return None,
        _ => {
            let ending = if top == 1 { "" } else { "s" };
            return Some(format!("{} {}{ending}", cardinal(top), Integer::from(bottom).ordinal()?));
        }
    };
    Some(name.to_string())
}

/// "5M" -> "five million"
fn large_number(number: &Captures) -> Option<String> {
    Some(format!("{} {}", decimal(number.get(1)?)?, magnitude(*number.get(2)?.first()?)))
}

/// "5 km" -> "five kilometres"
fn quantity(quantity: &Captures) -> Option<String> {
    let abbreviation = unicode::lower(&quantity.string(2));
    let unit = UNITS.iter().find(|unit| unit.0 == abbreviation).map_or("", |unit| unit.1);
    let number = quantity.string(1).replace(',', "");
    let unit = if number == "1" || number == "1.0" { unit.trim_end_matches('s') } else { unit };
    Some(format!("{} {unit}", decimal(quantity.get(1)?)?))
}

/// "-5°C" -> "minus five degrees Celsius"
fn temperature(temperature: &Captures) -> Option<String> {
    let (sign, number) = match temperature.get(1)? {
        ['-' | '\u{2212}', number @ ..] => ("minus ", number),
        number => ("", number),
    };
    let scale = if temperature.get(2)? == ['C'] { "Celsius" } else { "Fahrenheit" };
    Some(format!("{sign}{} degrees {scale}", decimal(number)?))
}

/// "Chapter IV" -> "Chapter four"
fn roman_numeral(numeral: &Captures) -> Option<String> {
    let letters = unicode::lower(&numeral.string(2));
    let value = (1..).zip(ROMAN_NUMERALS).find(|&(_, numeral)| numeral == letters)?.0;
    Some(format!("{} {}", numeral.string(1), cardinal(value)))
}

/// "21st" -> "twenty-first"
fn ordinal(number: &Captures) -> Option<String> {
    Integer::of_group(number, 1)?.ordinal()
}

/// "5-10" -> "five to ten"
fn range(range: &Captures) -> Option<String> {
    Some(format!("{} to {}", Integer::of_group(range, 1)?.cardinal(), Integer::of_group(range, 2)?.cardinal()))
}

/// Any number that is left; four digits can be a year.
fn number(number: &Captures) -> Option<String> {
    let digits = number.get(0)?;
    match Integer::parse(digits) {
        Some(year) if digits.len() == 4 => Some(year.year()),
        _ => decimal(digits),
    }
}

// ---- the normalizer -------------------------------------------------------------------------------

/// The longest run of characters without whitespace, links apart.
///
/// The time misaki takes for a word grows with about the cube of its length: 1200 characters of "ab-ab-..." take
/// seconds. Real words stay far below this limit. The Python has none, so results differ only for longer runs.
const MAX_RUN: usize = 80;

/// Puts a space into every run of more than [`MAX_RUN`] characters without whitespace.
fn break_long_runs(text: &[char]) -> Vec<char> {
    let mut out = Vec::with_capacity(text.len() + text.len() / MAX_RUN);
    let mut run = 0;
    for &c in text {
        if unicode::is_space(c) {
            run = 0;
        } else if run == MAX_RUN {
            out.push(' ');
            run = 1;
        } else {
            run += 1;
        }
        out.push(c);
    }
    out
}

/// One step of the normalization.
pub(super) enum Rule {
    Replace(Regex, Template),
    Expand(Regex, Expansion),
    /// Names the symbols of [`symbol_words`]
    Symbols,
    BreakLongRuns,
}

impl Rule {
    pub(super) fn replace(pattern: &str, template: &str) -> Result<Self> {
        Self::replace_with(Regex::new(pattern)?, template)
    }

    pub(super) fn replace_ignoring_case(pattern: &str, template: &str) -> Result<Self> {
        Self::replace_with(Regex::ignoring_case(pattern)?, template)
    }

    pub(super) fn replace_with(regex: Regex, template: &str) -> Result<Self> {
        let template = Template::new(&regex, template)?;
        Ok(Rule::Replace(regex, template))
    }

    pub(super) fn expand(pattern: &str, expansion: Expansion) -> Result<Self> {
        Ok(Rule::Expand(Regex::new(pattern)?, expansion))
    }

    pub(super) fn expand_ignoring_case(pattern: &str, expansion: Expansion) -> Result<Self> {
        Ok(Rule::Expand(Regex::ignoring_case(pattern)?, expansion))
    }

    fn apply(&self, text: &mut Vec<char>) {
        let changed = match self {
            Rule::Replace(regex, template) => regex.replace(text, template, None),
            Rule::Expand(regex, expansion) => {
                regex.replace_with(text, None, |m| Some(expansion(m)?.chars().collect::<Vec<_>>()))
            }
            Rule::Symbols => {
                replace_chars(text, symbol_words);
                None
            }
            Rule::BreakLongRuns => Some(break_long_runs(text)),
        };
        if let Some(changed) = changed {
            *text = changed;
        }
    }
}

/// The text normalizer.
pub struct TtsNorm {
    /// Corrections that must see the text before its compatibility characters are expanded
    first: Vec<Rule>,
    rules: Vec<Rule>,
}

impl TtsNorm {
    /// The rules of the original together with our [`corrections`].
    pub fn new() -> Result<Self> {
        Self::with_corrections(corrections::before_compatibility_forms()?, corrections::rules()?)
    }

    /// Only the rules of the original, with its mistakes.
    pub fn original() -> Result<Self> {
        Self::with_corrections(Vec::new(), Vec::new())
    }

    fn with_corrections(first: Vec<Rule>, corrections: Vec<Rule>) -> Result<Self> {
        let written_date_pattern = format!(r"\b({})\s+(\d{{1,2}}),?\s+(\d{{4}})\b", MONTHS.join("|"));
        let mut units = UNITS.map(|unit| unit.0);
        units.sort_by_key(|unit| std::cmp::Reverse(unit.len()));
        let quantity_pattern = format!(r"\b(\d[\d,]*(?:\.\d+)?)\s?({})\b", units.join("|"));
        let numbered =
            "chapter|section|part|volume|book|act|phase|appendix|world war|type|class|figure|table|step|stage";
        let roman_numeral_pattern = format!(r"\b({numbered})\s+([IVX]{{1,4}})\b");

        let mut rules = vec![
            Rule::replace(r"https?://\S+|www\.\S+", " link ")?,
            Rule::replace(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", " email address ")?,
            // Now that links are gone, which can be long, and compatibility characters are expanded, which makes
            // text longer.
            Rule::BreakLongRuns,
        ];
        rules.extend(corrections);
        rules.extend([
            Rule::replace_ignoring_case(r"\be\.\s?g\.", "for example,")?,
            Rule::replace_ignoring_case(r"\bi\.\s?e\.", "that is,")?,
            Rule::replace_ignoring_case(r"\betc\.", "etcetera")?,
            Rule::replace_ignoring_case(r"\bvs\.?\b", "versus")?,
            Rule::expand(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", iso_date)?,
            Rule::expand(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", slash_date)?,
            Rule::expand_ignoring_case(&written_date_pattern, written_date)?,
            Rule::expand_ignoring_case(r"\b(\d{1,2}):(\d{2})(?:\s*([ap]\.?m\.?))?", clock_time)?,
            Rule::expand_ignoring_case(r"\b(\d{1,2})\s*([ap])\.?m\.?(?![a-z])", bare_hour)?,
            Rule::expand(r"\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]?\d{0,4}\b", phone_number)?,
            Rule::expand(r"\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?([KkMmBbTt])\b)?", money)?,
            Rule::expand(r"\b(\d+)\.(\d+)\.(\d+)\b", version)?,
            Rule::expand(r"\b(\d{1,3})/(\d{1,3})\b", fraction)?,
            Rule::expand(r"\b(\d[\d,]*(?:\.\d+)?)\s*([KMBT])\b", large_number)?,
            Rule::expand_ignoring_case(&quantity_pattern, quantity)?,
            Rule::expand(r"([-−]?[\d.]+)\s?°\s?([CF])\b", temperature)?,
            // "St." is a saint before a name, and a street elsewhere
            Rule::replace(r"\bSt\.\s+(?=[A-Z])", "Saint ")?,
            Rule::replace(r"\bSt\.(?=\s*$)", "Street.")?,
            Rule::replace(r#"\bSt\.(?=\s*["'\)])"#, "Street.")?,
            Rule::replace(r"\bSt\.(?!\s+[A-Z])", "Street")?,
            Rule::replace(r"\bAve\.", "Avenue")?,
            Rule::replace(r"\bRd\.", "Road")?,
            Rule::replace(r"\bBlvd\.", "Boulevard")?,
            Rule::replace(r"\bNo\.\s*(?=\d)", "number ")?,
            Rule::replace(r"\bNos\.\s*(?=\d)", "numbers ")?,
        ]);
        for (abbreviation, name) in DAYS_AND_MONTHS {
            rules.push(Rule::replace(&format!(r"\b{abbreviation}\."), name)?);
        }
        for (abbreviation, name) in ABBREVIATIONS {
            rules.push(Rule::replace_ignoring_case(&format!(r"\b{abbreviation}\."), name)?);
        }
        rules.extend([
            Rule::expand_ignoring_case(&roman_numeral_pattern, roman_numeral)?,
            Rule::expand_ignoring_case(r"\b(\d+)(?:st|nd|rd|th)\b", ordinal)?,
            Rule::expand(r"\b(\d+)\s?[-–—]\s?(\d+)\b", range)?,
            Rule::Symbols,
            Rule::replace(r"(?<![\w.])[-−](\d)", r"minus \1")?,
            Rule::expand(r"\b\d[\d,]*(?:\.\d+)?\b", number)?,
            Rule::replace(":", ",")?,
            Rule::replace(r"[_*`^|\\/\[\]{}<>]", " ")?,
            // Looks back so as to try each run of spaces once, not from every space in it.
            Rule::replace(r"(?<!\s)\s+([.,!?;])", r"\1")?,
            Rule::replace(r#"([.,!?;])(?=[^\s"',.!?;])"#, r"\1 ")?,
            Rule::replace(r"\s{2,}", " ")?,
            // Again, since the rules for punctuation take spaces away.
            Rule::BreakLongRuns,
        ]);
        Ok(TtsNorm { first, rules })
    }

    /// Expands `text`.
    pub fn normalize(&self, text: &[char]) -> Vec<char> {
        let mut text = text.to_vec();
        if !text.iter().all(char::is_ascii) {
            for rule in &self.first {
                rule.apply(&mut text);
            }
            text = unicode::nfkc(text.iter().copied());
        }
        replace_chars(&mut text, plain_punctuation);
        for rule in &self.rules {
            rule.apply(&mut text);
        }
        unicode::trim(&text).to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normalize(text: &str) -> String {
        let text: Vec<char> = text.chars().collect();
        TtsNorm::new().unwrap().normalize(&text).into_iter().collect()
    }

    #[test]
    fn rules_work_together() {
        assert_eq!(
            normalize("Dr. Smith paid $2.50 at 3:05 pm."),
            "Doctor Smith paid two dollars and fifty cents at three oh five PM."
        );
    }

    #[test]
    fn a_point_can_end_the_time_and_the_sentence() {
        assert_eq!(normalize("Come at 5 p.m. We eat."), "Come at five PM. We eat.");
        assert_eq!(normalize("At 5 p.m. we eat."), "At five PM we eat.");
    }

    /// The rule for them looks back, unlike in Python, but only for speed: 5,000 spaces took it 0.1 s.
    #[test]
    fn spaces_before_punctuation_go() {
        assert_eq!(normalize("Hello \n , there  . Is it \t ?! Yes , ,no"), "Hello, there. Is it?! Yes,, no");
        assert_eq!(normalize(&format!("Hello{}there{}.", " ".repeat(5_000), " ".repeat(4_000))), "Hello there.");
    }

    #[test]
    fn digits_of_other_scripts_are_read() {
        assert_eq!(normalize("$٣.٥ m"), "three point five million dollars");
    }

    #[test]
    fn numbers_without_a_name_stay() {
        assert_eq!(Integer("9".repeat(307)).ordinal(), None);
    }

    #[test]
    fn long_links_are_links() {
        let link = format!("https://example.com/{}?utm_source=newsletter", "long-headline-".repeat(20));
        assert_eq!(normalize(&format!("Read {link} now.")), "Read link now.");
    }

    #[test]
    fn long_runs_are_broken_even_if_they_only_grow_long_here() {
        let longest = |text: &str| normalize(text).split(' ').map(|word| word.chars().count()).max();
        assert_eq!(longest(&"x".repeat(2 * MAX_RUN + 1)), Some(MAX_RUN));
        assert_eq!(longest(&"x".repeat(MAX_RUN)), Some(MAX_RUN));
        // One character that means "p.m."
        assert!(longest(&"\u{33D8}".repeat(MAX_RUN)) <= Some(MAX_RUN));
        // Columns of SQL. The space before a comma goes, and before a quote none comes back.
        assert!(longest(&"\n,'name'".repeat(MAX_RUN)) <= Some(MAX_RUN));
    }
}
