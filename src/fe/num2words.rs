//! English number names, matching what the reference front end got from num2words 0.5.14 (`lang="en"`).
//!
//! Written from scratch and checked against that package's output as a black box
//! (`reference/tests/check_num2words.py`); no num2words code was used.
//!
//! The functions for numbers take an optional sign and ASCII digits, and returns `None` exactly where the Python call
//! raises (numbers from 10^306 on, negative ordinals, ...) or where the input is not such a number.

use super::unicode;

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

/// The largest number with a name is 10^306 - 1.
const MAX_DIGITS: usize = 306;

/// From here on (2^53) not every integer is a double.
const FIRST_INEXACT: f64 = 9_007_199_254_740_992.0;

// ---- names of groups of three digits --------------------------------------------------------------

/// The name of 1000^`power`; empty for power 0.
fn scale_name(power: usize) -> String {
    const SMALL: [&str; 11] = [
        "",
        "thousand",
        "million",
        "billion",
        "trillion",
        "quadrillion",
        "quintillion",
        "sextillion",
        "septillion",
        "octillion",
        "nonillion",
    ];
    const UNIT_PREFIXES: [&str; 10] = ["", "un", "duo", "tre", "quattuor", "quin", "sex", "sept", "octo", "novem"];
    const TEN_PREFIXES: [&str; 10] =
        ["", "dec", "vigint", "trigint", "quadragint", "quinquagint", "sexagint", "septuagint", "octogint", "nonagint"];
    if let Some(name) = SMALL.get(power) {
        return (*name).to_string();
    }
    let latin = power - 1;
    match TEN_PREFIXES.get(latin / 10) {
        Some(tens) => format!("{}{tens}illion", UNIT_PREFIXES[latin % 10]),
        None => "centillion".to_string(),
    }
}

/// The name of a number below 1000. (The double-precision path below can also ask for exactly 1000.)
fn group_name(n: usize) -> String {
    let (hundreds, rest) = (n / 100, n % 100);
    let rest_name = match (rest / 10, rest % 10) {
        (0 | 1, _) => ONES[rest].to_string(),
        (tens, 0) => TENS[tens].to_string(),
        (tens, ones) => format!("{}-{}", TENS[tens], ONES[ones]),
    };
    match (hundreds, rest) {
        (0, _) => rest_name,
        (10, 0) => "one thousand".to_string(),
        (_, 0) => format!("{} hundred", ONES[hundreds]),
        _ => format!("{} hundred and {rest_name}", ONES[hundreds]),
    }
}

/// Joins `(power of 1000, group value)` pairs, most significant first: "one million, two thousand and six".
fn join_groups(groups: impl IntoIterator<Item = (usize, usize)>) -> String {
    let mut words = String::new();
    for (power, value) in groups.into_iter().filter(|&(_, value)| value != 0) {
        if !words.is_empty() {
            words += if power == 0 && value < 100 { " and " } else { ", " };
        }
        words += &group_name(value);
        if power > 0 {
            words.push(' ');
            words += &scale_name(power);
        }
    }
    if words.is_empty() {
        words += ONES[0];
    }
    words
}

fn spell(digits: &str) -> String {
    let groups = digits.as_bytes().rchunks(3).enumerate().map(|(power, group)| {
        let value = group.iter().fold(0, |value, digit| value * 10 + usize::from(digit - b'0'));
        (power, value)
    });
    join_groups(groups.collect::<Vec<_>>().into_iter().rev())
}

/// The name of a single digit of any script.
pub fn digit_name(digit: char) -> Option<&'static str> {
    ONES.get(unicode::digit_value(digit)? as usize).copied()
}

// ---- integers -------------------------------------------------------------------------------------

/// A parsed integer: the digits have no leading zeros, and zero is not negative.
struct Signed<'a> {
    is_negative: bool,
    digits: &'a str,
}

/// "7" for "007", and "0" for "000".
pub fn without_leading_zeros(digits: &str) -> &str {
    match digits.trim_start_matches('0') {
        "" if !digits.is_empty() => "0",
        significant => significant,
    }
}

fn split_sign(s: &str) -> (bool, &str) {
    match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    }
}

impl<'a> Signed<'a> {
    /// `int(s)`, limited to numbers that have a name.
    fn parse(s: &'a str) -> Option<Self> {
        let (is_negative, digits) = split_sign(s);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let significant = without_leading_zeros(digits);
        (significant.len() <= MAX_DIGITS)
            .then_some(Signed { is_negative: is_negative && significant != "0", digits: significant })
    }
}

/// `num2words(int(s))`
pub fn cardinal(s: &str) -> Option<String> {
    let n = Signed::parse(s)?;
    let words = spell(n.digits);
    Some(if n.is_negative { format!("minus {words}") } else { words })
}

/// `num2words(int(s), to="ordinal")`
pub fn ordinal(s: &str) -> Option<String> {
    let n = Signed::parse(s).filter(|n| !n.is_negative)?;
    let cardinal = spell(n.digits);
    let last_word = cardinal.rfind([' ', '-']).map_or(0, |separator| separator + 1);
    let (stem, last) = cardinal.split_at(last_word);
    Some(match last {
        "one" => format!("{stem}first"),
        "two" => format!("{stem}second"),
        "three" => format!("{stem}third"),
        "five" => format!("{stem}fifth"),
        "eight" => format!("{stem}eighth"),
        "nine" => format!("{stem}ninth"),
        "twelve" => format!("{stem}twelfth"),
        _ => match last.strip_suffix('y') {
            Some(tens) => format!("{stem}{tens}ieth"),
            None => format!("{stem}{last}th"),
        },
    })
}

/// `num2words(int(s), to="year")`
pub fn year(s: &str) -> Option<String> {
    let n = Signed::parse(s)?;
    let halves = (n.digits.len() <= 4).then(|| n.digits.parse::<usize>().ok()).flatten().map(|v| (v / 100, v % 100));
    let words = match halves {
        None | Some((0, _)) => spell(n.digits),
        Some((century, rest)) if century % 10 == 0 && rest < 10 => spell(n.digits),
        Some((century, 0)) => format!("{} hundred", group_name(century)),
        Some((century, rest @ 1..=9)) => format!("{} oh-{}", group_name(century), group_name(rest)),
        Some((century, rest)) => format!("{} {}", group_name(century), group_name(rest)),
    };
    Some(if n.is_negative { format!("{words} BC") } else { words })
}

// ---- floats ---------------------------------------------------------------------------------------

/// `float(s)` for ASCII digits with at most one point and no sign or exponent.
pub fn parse_decimal(s: &str) -> Option<f64> {
    let is_plain = s.bytes().all(|b| b.is_ascii_digit() || b == b'.');
    // Rust's parser is correctly rounded, like Python's, and rejects "", "." and a second point
    if is_plain {
        s.parse().ok()
    } else {
        None
    }
}

/// `10.0 ** exponent`, correctly rounded; `None` where it overflows.
fn power_of_ten(exponent: usize) -> Option<f64> {
    format!("1e{exponent}").parse().ok().filter(|p: &f64| p.is_finite())
}

/// The number of digits after the point in Python's `repr(x)`, written without an exponent.
fn repr_fraction_len(x: f64) -> usize {
    // Rust's `{:e}` prints the shortest digits that round-trip, as `repr` does
    let shortest = format!("{x:e}");
    let (mantissa, exponent) = shortest.split_once('e').unwrap_or((&shortest, "0"));
    let mantissa_digits = mantissa.split_once('.').map_or(0, |(_, fraction)| fraction.len());
    let exponent = exponent.parse::<isize>().unwrap_or(0);
    mantissa_digits.saturating_add_signed(-exponent)
}

/// Names an integer-valued double from 2^53 on.
///
/// The reference splits groups off in double arithmetic, dividing by the double nearest to each 1000^i.
/// So past about 16 significant digits the lower groups are not those of the exact value, and a group can
/// come out as 1000 ("one thousand octovigintillion").
fn spell_inexact(mut value: f64) -> Option<String> {
    let mut groups = Vec::new();
    while value >= 1000.0 {
        let digits = format!("{value:.0}").len();
        let power = ((digits - 1) / 3).min(101);
        let scale = power_of_ten(3 * power)?;
        // Python's divmod for floats
        let rest = value % scale;
        let quotient = (value - rest) / scale;
        let floor = quotient.floor();
        groups.push((power, if quotient - floor > 0.5 { floor + 1.0 } else { floor } as usize));
        value = rest;
    }
    groups.push((0, value as usize));
    Some(join_groups(groups))
}

/// `num2words(float(s))` for digits with at most one point.
///
/// Reproduces the reference's quirks: the value goes through a double, so "1.50" reads as 1.5 and "2.0" as
/// an integer; the sign belongs to the integer part and is lost when that is zero; and the fraction is
/// `(x - int(x)) * 10**p` truncated (rounded up only within 0.01 of the next integer), where `p` is the
/// number of digits after the point in `repr(x)`.
pub fn cardinal_float(s: &str) -> Option<String> {
    let (is_negative, magnitude) = split_sign(s);
    let x = parse_decimal(magnitude).filter(|x| x.is_finite())?;
    let whole = x.trunc();
    let digits = format!("{whole:.0}");
    if digits.len() > MAX_DIGITS {
        return None;
    }
    let mut words = if whole >= FIRST_INEXACT { spell_inexact(whole)? } else { spell(&digits) };
    if is_negative && whole != 0.0 {
        words.insert_str(0, "minus ");
    }
    if whole == x {
        return Some(words);
    }
    let len = repr_fraction_len(x);
    let scaled = (x - whole) * power_of_ten(len)?;
    let truncated = scaled.floor();
    let fraction = if scaled - truncated >= 0.99 { truncated + 1.0 } else { truncated };
    words += " point";
    for digit in format!("{fraction:0len$.0}").bytes() {
        words.push(' ');
        words += ONES[usize::from(digit - b'0')];
    }
    Some(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_have_a_name_of_each_kind() {
        assert_eq!(cardinal("1042").as_deref(), Some("one thousand and forty-two"));
        assert_eq!(cardinal("-7").as_deref(), Some("minus seven"));
        assert_eq!(ordinal("21").as_deref(), Some("twenty-first"));
        assert_eq!(ordinal("-1"), None);
        assert_eq!(year("1905").as_deref(), Some("nineteen oh-five"));
        assert_eq!(year("2005").as_deref(), Some("two thousand and five"));
        assert_eq!(year("-44").as_deref(), Some("forty-four BC"));
        assert_eq!(cardinal_float("3.14").as_deref(), Some("three point one four"));
        assert_eq!(cardinal_float("-0.5").as_deref(), Some("zero point five"));
        assert_eq!(cardinal_float("2.0").as_deref(), Some("two"));
    }

    #[test]
    fn scales_reach_a_centillion() {
        assert_eq!(cardinal(&format!("1{}", "0".repeat(303))).as_deref(), Some("one centillion"));
        assert_eq!(cardinal(&format!("1{}", "0".repeat(63))).as_deref(), Some("one vigintillion"));
        assert_eq!(cardinal(&format!("1{}", "0".repeat(306))), None);
    }

    #[test]
    fn leading_zeros_do_not_count() {
        assert_eq!(cardinal(&format!("{}7", "0".repeat(400))).as_deref(), Some("seven"));
        assert_eq!(cardinal("-000").as_deref(), Some("zero"));
    }

    #[test]
    fn repr_length_ignores_the_exponent() {
        assert_eq!(repr_fraction_len(0.1), 1);
        assert_eq!(repr_fraction_len(123.456), 3);
        assert_eq!(repr_fraction_len(1.5e-7), 8);
        assert_eq!(repr_fraction_len(5e300), 0);
    }

    #[test]
    fn malformed_numbers_have_no_name() {
        for s in ["", "+", "-", "1a", "--1", "1 "] {
            assert_eq!((cardinal(s), ordinal(s), year(s)), (None, None, None), "{s:?}");
        }
        for s in ["", ".", "1.2.3", "1e5", "inf", "+"] {
            assert_eq!(cardinal_float(s), None, "{s:?}");
        }
    }
}
