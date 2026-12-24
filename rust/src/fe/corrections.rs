//! Readings that the original gets wrong: "$3.5 million" was "three dollars and fifty cents million" and "1939-1945" a
//! phone number.
//!
//! These rules are not part of the port. They rewrite only what the rules of `tts_norm` would misread, mostly into
//! something those read correctly, and leave everything else to them.
use super::num2words;
use super::regex::Captures;
use super::tts_norm::{cardinal, decimal, digit_names, Integer, Rule, MONTHS};
use super::unicode;
use crate::error::Result;

/// A number, with commas and a fraction or without. A comma after it is not part of it.
const NUMBER: &str = r"\d(?:[\d,]*\d)?(?:\.\d+)?";

const CURRENCY: &str = "[$£€¥₹]";

/// Units after a number, as they are written: singular and plural. These come on top of those of `tts_norm`.
const UNITS: [(&str, &str, &str); 50] = [
    ("mg", "milligram", "milligrams"),
    ("mcg", "microgram", "micrograms"),
    ("μg", "microgram", "micrograms"),
    ("g", "gram", "grams"),
    ("m", "metre", "metres"),
    ("nm", "nanometre", "nanometres"),
    ("μm", "micrometre", "micrometres"),
    ("yd", "yard", "yards"),
    ("cl", "centilitre", "centilitres"),
    ("tsp", "teaspoon", "teaspoons"),
    ("tbsp", "tablespoon", "tablespoons"),
    ("s", "second", "seconds"),
    ("h", "hour", "hours"),
    ("km/h", "kilometre per hour", "kilometres per hour"),
    ("kmh", "kilometre per hour", "kilometres per hour"),
    ("m/s", "metre per second", "metres per second"),
    ("mi/h", "mile per hour", "miles per hour"),
    ("sq ft", "square foot", "square feet"),
    ("sq m", "square metre", "square metres"),
    ("mm2", "square millimetre", "square millimetres"),
    ("cm2", "square centimetre", "square centimetres"),
    ("m2", "square metre", "square metres"),
    ("km2", "square kilometre", "square kilometres"),
    ("ft2", "square foot", "square feet"),
    ("cm3", "cubic centimetre", "cubic centimetres"),
    ("m3", "cubic metre", "cubic metres"),
    ("ft3", "cubic foot", "cubic feet"),
    ("kbps", "kilobit per second", "kilobits per second"),
    ("Kbps", "kilobit per second", "kilobits per second"),
    ("Mbps", "megabit per second", "megabits per second"),
    ("Gbps", "gigabit per second", "gigabits per second"),
    ("KB/s", "kilobyte per second", "kilobytes per second"),
    ("MB/s", "megabyte per second", "megabytes per second"),
    ("GB/s", "gigabyte per second", "gigabytes per second"),
    ("fps", "frame per second", "frames per second"),
    ("bpm", "beat per minute", "beats per minute"),
    ("kcal", "kilocalorie", "kilocalories"),
    ("cal", "calorie", "calories"),
    ("W", "watt", "watts"),
    ("Wh", "watt hour", "watt hours"),
    ("kWh", "kilowatt hour", "kilowatt hours"),
    ("MW", "megawatt", "megawatts"),
    ("V", "volt", "volts"),
    ("mV", "millivolt", "millivolts"),
    ("mA", "milliamp", "milliamps"),
    ("mAh", "milliamp hour", "milliamp hours"),
    ("dB", "decibel", "decibels"),
    ("MP", "megapixel", "megapixels"),
    ("px", "pixel", "pixels"),
    ("Pa", "pascal", "pascals"),
];

/// The units that `tts_norm` knows and that can follow a fraction: "3/4 oz".
const FRACTION_UNITS: [(&str, &str, &str); 12] = [
    ("km", "kilometre", "kilometres"),
    ("mi", "mile", "miles"),
    ("cm", "centimetre", "centimetres"),
    ("mm", "millimetre", "millimetres"),
    ("kg", "kilogram", "kilograms"),
    ("lb", "pound", "pounds"),
    ("oz", "ounce", "ounces"),
    ("ml", "millilitre", "millilitres"),
    ("l", "litre", "litres"),
    ("ft", "foot", "feet"),
    ("in", "inch", "inches"),
    ("hr", "hour", "hours"),
];

/// Titles before a name, with a point.
const TITLES: [(&str, &str); 9] = [
    ("Sgt", "Sergeant"),
    ("Capt", "Captain"),
    ("Lt", "Lieutenant"),
    ("Col", "Colonel"),
    ("Gen", "General"),
    ("Cmdr", "Commander"),
    ("Gov", "Governor"),
    ("Sen", "Senator"),
    ("Pres", "President"),
];

const MONTH_ABBREVIATIONS: &str = "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec";
const DAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

/// Names of rulers, whose Roman numerals are ordinals.
const RULERS: &str =
    "Alexander|Benedict|Catherine|Charles|Christian|Edward|Elizabeth|Francis|Frederick|George|Gregory|\
    Gustav|Haakon|Harald|Henry|Ivan|James|Louis|Mary|Napoleon|Nicholas|Olav|Paul|Peter|Philip|Pius|Ramesses|Richard|\
    Robert|Rudolf|Urban|Victor|Wilhelm|William";

/// Rules for characters that Unicode's compatibility forms would garble: "1½" becomes "11⁄2", and "10²" "102".
pub(super) fn before_compatibility_forms() -> Result<Vec<Rule>> {
    Ok(vec![
        Rule::expand(r"(\d?)\s?([½⅓⅔¼¾⅛⅜⅝⅞⅕⅖⅗⅘⅙⅚])", vulgar_fraction)?,
        Rule::expand(r"(?<=\d)[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3}(?!\w)", power)?,
        Rule::replace(r"(?<=\b[abcnrxyz])²", " squared")?,
        Rule::replace(r"(?<=\b[abcnrxyz])³", " cubed")?,
        Rule::replace(r"(?<=\bmc)²", " squared")?,
        Rule::replace(r"([Cc]opyright)\s?(?:©|\([cC]\))", r"\1")?,
        Rule::replace("[™®℠]", "")?,
    ])
}

/// All other rules, for text without links and typographic punctuation.
pub(super) fn rules() -> Result<Vec<Rule>> {
    let mut rules = vec![
        // Lines: a blank one, or a list, ends what was before.
        Rule::replace(r#"(?<=[\w)"'])[ \t]{0,3}\r?\n(?=[ \t]{0,3}\r?\n)"#, ".\n")?,
        Rule::replace(r#"(?<=[\w)"'])[ \t]{0,3}\r?\n(?=[ \t]{0,8}(?:[-*•]|\d{1,3}[.)])[ \t])"#, ".\n")?,
        Rule::replace(r"(?<!\S)[:;]-?[)(DP](?!\S)", "")?,
        // Symbols
        Rule::replace(r"\bC#", "C sharp")?,
        Rule::replace(r"(?<!\w)#(?=\d)", "number ")?,
        Rule::replace("≥|>=", " greater than or equal to ")?,
        Rule::replace("≤|<=", " less than or equal to ")?,
        Rule::replace("≠|!=", " not equal to ")?,
        Rule::replace("±", " plus or minus ")?,
        Rule::replace("≈", " about ")?,
        Rule::replace("→|->|=>", " to ")?,
        Rule::replace(r"(?<=\d)(?:\*| \* )(?=\d)", " times ")?,
        Rule::replace(r"(?<=\d) [-−] (?=\d[\d.,]{0,20} ?=)", " minus ")?,
        Rule::replace(r"\b([1-9]\d{0,4}(?:\.\d+)?) ?x ?(?=\d)", r"\1 by ")?,
        Rule::replace(r"\bw/o\b", "without")?,
        Rule::replace(r"\bw/ ?(?=\w)", "with ")?,
        Rule::replace(r"\bc/o\b", "care of")?,
        // Dates and times
        Rule::replace(r"\b(\d{4}-\d\d-\d\d)T(\d\d:\d\d)(?::\d\d(?:\.\d+)?)?(?:Z|[-+]\d\d:?\d\d)?\b", r"\1 at \2")?,
        Rule::expand(r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\.?\d)", day_first_date)?,
        Rule::expand(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4}|\d\d)(?![\d/])", day_over_twelve_date)?,
        Rule::expand(&format!(r"\b({MONTH_ABBREVIATIONS})\.? (?=\d{{1,2}}(?:st|nd|rd|th)?\b(?!:))"), month_before)?,
        Rule::expand(&format!(r"(?<=\d )({MONTH_ABBREVIATIONS})\b(?:\.(?=\s+[a-z\d]))?"), month_after)?,
        Rule::expand(&format!(r"\b({MONTH_ABBREVIATIONS})\.? ?- ?({MONTH_ABBREVIATIONS})\b"), months_range)?,
        Rule::expand(r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\.? ?- ?(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b", days_range)?,
        Rule::replace_ignoring_case(r"\b(\d{1,2}(?::\d\d)? ?[ap]\.?m\.?) ?- ?(?=\d)", r"\1 to ")?,
        Rule::replace_ignoring_case(r"\b(\d{1,2}(?::\d\d)?) ?- ?(?=\d{1,2}(?::\d\d)? ?[ap]\.?m\b)", r"\1 to ")?,
        Rule::replace(r"\b(\d{1,2}:\d\d) ?- ?(?=\d{1,2}:\d\d\b)", r"\1 to ")?,
        Rule::replace(r"(?<![\d:])(\d{1,2}):(\d)(?![\d:])", r"\1 to \2")?,
        // Years. The original takes many of these ranges for phone numbers.
        Rule::expand(r"(?<![-/.,\w])([12]\d{3}) ?- ?([12]\d{3})(?![-/]?\w|[.,]\d)", years)?,
        Rule::expand(r"(?<![-/.,\w])(1[1-9]\d\d|20\d\d)-(\d\d)(?![-/]?\w|[.,]\d)", short_years)?,
        // Codes and phone numbers
        Rule::expand(r"(?<![\d.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?!\.?\d)", ip_address)?,
        Rule::replace(r"(?<!\w)\((\d{3})\)[ -]?(\d{3})[-. ](\d{4})\b", r"\1-\2-\3")?,
        Rule::expand(r"(?<!\w)\+(\d{1,3}(?:[ .()-]{0,2}\d{1,5}){2,6})(?![\d,]*\d)", international_number)?,
        Rule::expand(r"(?<![-+.,$£€¥₹\w])([6-9]\d{4}) ?(\d{5})(?![\d,.]*\d)", two_groups)?,
        Rule::expand_ignoring_case(
            r"\b((?:code|pin|otp|zip|passcode|password)(?: (?:code|number))?(?: is)?:? )(\d{4,8}|\d{3}[ -]\d{3})(?![\d,.:/-]*\d)",
            code,
        )?,
        Rule::expand_ignoring_case(r"\b((?:call|dial)(?:ed|ing|s)? )(911|112|999)(?![\d,.:/-]*\d)", code)?,
        Rule::expand(r"(?<![-+.,:/$£€¥₹\w])()(0\d{2,}|\d{13,})(?![-,.:/]?\w)", code)?,
        // Numbers
        Rule::replace(r"(?<![\w.])\.(?=\d)", "0.")?,
        Rule::replace(r"\b([Vv]ersion )v(?=\d)", r"\1")?,
        Rule::replace(r"\bv(?=\d+\.\d)", "version ")?,
        Rule::replace(r"(?<![\d/])24/7(?![\d/])", "twenty-four seven")?,
        Rule::replace(r"(?<![\d/])9/11(?![\d/])", "nine eleven")?,
        Rule::replace(r"(?<![\d/])50[/-]50(?![\d/])", "fifty fifty")?,
        Rule::expand(r"(?<![\d./,])(\d+(?:\.\d+)?)/(\d+)(?![\d/]|\.\d)(\s(?:stars?|points?)\b)?", score)?,
        Rule::replace(r"(?<![\d./,])(\d{1,3}) (?=[1-9]/[2-9]\b(?!/))", r"\1 and ")?,
    ];

    // Money. A range is "20 to $30", so that the currency comes last.
    let currency_ahead = format!(r"(?={CURRENCY}\d)");
    let scale = "thousand|million|billion|trillion|lakh|crore|mn|bn|[KkMmBbTt]";
    rules.extend([
        Rule::replace(r"\bRs\.? ?(?=\d)", "₹")?,
        Rule::replace(&format!(r"(?<=[A-Za-z]){currency_ahead}"), " ")?,
        Rule::replace(&format!(r"(?<![\w.])[-−]{currency_ahead}"), "minus ")?,
        Rule::expand(&format!(r"({CURRENCY})({NUMBER}) ?- ?({CURRENCY})?(?={NUMBER})"), money_range)?,
        Rule::replace(&format!(r"(?<=\w) ?- ?{currency_ahead}"), " to ")?,
        Rule::expand(&format!(r"({CURRENCY}) ?({NUMBER})(?: ?({scale})\b)?"), money)?,
        Rule::expand(&format!(r"\b({NUMBER}) ?(¢)"), cents)?,
        Rule::replace(
            r"(?<=\w)/(?=(?:second|minute|hour|day|night|week|month|year|person|kg|lb|litre|gallon)\b)",
            " per ",
        )?,
    ]);

    // Units, the longer ones first
    let alternatives = |units: &[(&str, &str, &str)]| {
        let mut names: Vec<&str> = units.iter().map(|unit| unit.0).collect();
        names.sort_by_key(|name| std::cmp::Reverse(name.len()));
        names.join("|")
    };
    let (new, known) = (alternatives(&UNITS), alternatives(&FRACTION_UNITS));
    rules.extend([
        Rule::expand(r#"(?<![\w'.])([1-9])' ?(\d{1,2})"(?!\w)"#, feet_and_inches)?,
        Rule::replace(r"\b(\d{1,3}) ?h ?(\d{1,2}) ?m(?:ins?)?\b", r"\1 h \2 min")?,
        Rule::replace(r#"(?<=\d)"(?= (?:screen|display|monitor|TV|laptop|tablet)\b)"#, " inch")?,
        Rule::replace(
            &format!(r"(?<![-\w.,/])({NUMBER}) ?- ?(?={NUMBER} ?(?:°|(?:{new}|{known}|lbs|mph|GB|MB|TB)(?![\w/])))"),
            r"\1 to ",
        )?,
        Rule::expand(&format!(r"(?<![-\w.,/])({NUMBER})-({NUMBER})(?![-\w/]|[.,]\d)"), decimal_range)?,
        Rule::expand(&format!(r"(?<=\d) and ([1-9]/[2-9]) ?({new}|{known})(?![\w/])"), mixed_number)?,
        Rule::expand(&format!(r"(?<![\d./,])([1-9])/([2-9]|1\d) ?({new}|{known})(?![\w/])"), part_of_unit)?,
        Rule::expand(&format!(r"(?<![\w.,/])({NUMBER})( ?)({new})(?![\w/])"), quantity)?,
        // "5 min. left": the point belongs to the unit
        Rule::replace(r"(?<=\d) ?(mins?|secs?|hrs?|ft|in|lbs?|oz|cm|mm|km|kg|ml)\.(?= [a-z])", r" \1")?,
    ]);

    // Abbreviations and names
    for (title, name) in TITLES {
        rules.push(Rule::replace(&format!(r"\b{title}\.(?= [A-Z])"), name)?);
    }
    rules.extend([
        Rule::replace(r"\bPh\. ?D\b\.?(?=\s*\S)|\bPh\. ?D\b|\bPhD\b", "P H D")?,
        Rule::replace(r"\bPhDs\b", "P H Ds")?,
        Rule::replace(r"\b([A-Z])\.([A-Z])\.(?:([A-Z])\.)?(?=\s*[^\s.])", r"\1\2\3")?,
        Rule::replace(r"\b([A-Z])\.([A-Z])\.(?:([A-Z])\.)?(?=\s*$)", r"\1\2\3.")?,
        Rule::replace(r"\b(vs|Vs)\.(?=\s)", "versus")?,
        Rule::replace(r"\b([Ee]tc)\.(?=\s*$|\s+[A-Z])", r"\1etera.")?,
        Rule::replace(r"(?:^|(?<=[a-z,] ))St (?=[A-Z][a-z])", "Saint ")?,
        Rule::replace(r"\bWWII\b", "World War Two")?,
        Rule::replace(r"\bWWI\b", "World War One")?,
        Rule::expand(&format!(r"\b({RULERS}) ([IVX]{{1,6}})\b"), ruler)?,
        Rule::expand(r"\b([A-Z][a-z]+) (II|III|VII|VIII|XII|XIII)\b", numbered_name)?,
        Rule::expand(
            r"\b((?:[Ff]lat|[Rr]oom|[Aa]pt\.?|[Aa]partment|[Uu]nit|[Gg]ate|[Ss]eat|[Ss]uite|[Bb]lock) )(\d{1,4})([BKMT])\b",
            numbered_door,
        )?,
        Rule::expand(
            r"\b()(\d{1,4})(B)(?= [A-Z][a-z]+ (?:St|Street|Rd|Road|Ave|Avenue|Lane|Drive|Blvd)\b)",
            numbered_door,
        )?,
        Rule::expand(
            r"(?<=\w)\.(com|org|net|edu|gov|dev|app|io|ai|md|txt|pdf|py|js|ts|json|html|css|rs|kt|swift|cpp|png|jpg|jpeg|gif|csv|xml|yaml|toml|zip|exe|docx?|xlsx?|pptx?|mp[34]|wav)\b(?!\()",
            name_ending,
        )?,
    ]);
    Ok(rules)
}

fn text(captures: &Captures, group: usize) -> String {
    captures.get(group).map(|text| text.iter().collect()).unwrap_or_default()
}

/// "1½" -> "1 and a half"
fn vulgar_fraction(fraction: &Captures) -> Option<String> {
    let name = match fraction.get(2)?.first()? {
        '½' => "a half",
        '⅓' => "a third",
        '⅔' => "two thirds",
        '¼' => "a quarter",
        '¾' => "three quarters",
        '⅛' => "an eighth",
        '⅜' => "three eighths",
        '⅝' => "five eighths",
        '⅞' => "seven eighths",
        '⅕' => "a fifth",
        '⅖' => "two fifths",
        '⅗' => "three fifths",
        '⅘' => "four fifths",
        '⅙' => "a sixth",
        '⅚' => "five sixths",
        _ => return None,
    };
    let whole = text(fraction, 1);
    Some(if whole.is_empty() { format!(" {name}") } else { format!("{whole} and {name}") })
}

/// "10²" -> "10 squared"
fn power(power: &Captures) -> Option<String> {
    const DIGITS: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹";
    let digits: Option<Vec<usize>> =
        power.get(0)?.iter().map(|&digit| DIGITS.chars().position(|known| known == digit)).collect();
    Some(match digits?[..] {
        [2] => " squared".to_string(),
        [3] => " cubed".to_string(),
        ref digits => format!(" to the power of {}", digits.iter().map(usize::to_string).collect::<String>()),
    })
}

fn date(day: u64, month: u64, year: &str) -> Option<String> {
    let name = MONTHS.get(usize::try_from(month).ok()?.checked_sub(1)?)?;
    (1..=31).contains(&day).then(|| format!("{name} {day}, {year}"))
}

/// "24.12.2026" -> "December 24, 2026"
fn day_first_date(captures: &Captures) -> Option<String> {
    let [day, month] = [1, 2].map(|group| Integer::of_group(captures, group).map(|number| number.value()));
    date(day?, month?, &text(captures, 3))
}

/// "24/12/2026", which can only have the day first
fn day_over_twelve_date(captures: &Captures) -> Option<String> {
    let year = Integer::of_group(captures, 3)?.value();
    let year = match year {
        0..=49 => year + 2000,
        50..=99 => year + 1900,
        year => year,
    };
    let day = Integer::of_group(captures, 1)?.value();
    (day > 12).then(|| date(day, Integer::of_group(captures, 2)?.value(), &year.to_string())).flatten()
}

fn month_name(captures: &Captures, group: usize) -> Option<&'static str> {
    let abbreviation: String = text(captures, group).chars().take(3).collect();
    MONTHS.into_iter().find(|month| month.starts_with(&abbreviation))
}

fn day_name(captures: &Captures, group: usize) -> Option<&'static str> {
    let abbreviation = text(captures, group);
    DAYS.into_iter().find(|day| day.starts_with(&abbreviation))
}

/// "Dec 24" -> "December 24"
fn month_before(captures: &Captures) -> Option<String> {
    Some(format!("{} ", month_name(captures, 1)?))
}

/// "24 Dec" -> "24 December"
fn month_after(captures: &Captures) -> Option<String> {
    month_name(captures, 1).map(str::to_string)
}

/// "Jan-Mar" -> "January to March"
fn months_range(captures: &Captures) -> Option<String> {
    Some(format!("{} to {}", month_name(captures, 1)?, month_name(captures, 2)?))
}

/// "Mon-Fri" -> "Monday to Friday"
fn days_range(captures: &Captures) -> Option<String> {
    Some(format!("{} to {}", day_name(captures, 1)?, day_name(captures, 2)?))
}

/// "1939-1945" -> "nineteen thirty-nine to nineteen forty-five"
fn years(captures: &Captures) -> Option<String> {
    let (from, to) = (Integer::of_group(captures, 1)?, Integer::of_group(captures, 2)?);
    (from.value() < to.value()).then(|| format!("{} to {}", from.year(), to.year()))
}

/// "1939-45" -> "nineteen thirty-nine to forty-five"
fn short_years(captures: &Captures) -> Option<String> {
    let (from, to) = (Integer::of_group(captures, 1)?, Integer::of_group(captures, 2)?);
    (from.value() % 100 < to.value()).then(|| format!("{} to {}", from.year(), to.cardinal()))
}

/// "192.168.0.1" -> "one nine two dot one six eight dot zero dot one"
fn ip_address(address: &Captures) -> Option<String> {
    let parts: Option<Vec<String>> = (1..=4).map(|group| digit_names(address.get(group)?)).collect();
    Some(parts?.join(" dot "))
}

/// "+91 98765 43210" -> "plus nine one, nine eight seven six five, four three two one zero"
fn international_number(number: &Captures) -> Option<String> {
    let groups: Vec<&[char]> =
        number.get(1)?.split(|&c| !unicode::is_decimal(c)).filter(|group| !group.is_empty()).collect();
    let digits: usize = groups.iter().map(|group| group.len()).sum();
    if !(8..=15).contains(&digits) {
        return None;
    }
    let groups: Option<Vec<String>> = groups.into_iter().map(digit_names).collect();
    Some(format!("plus {}", groups?.join(", ")))
}

/// "98765 43210" -> "nine eight seven six five, four three two one zero"
fn two_groups(number: &Captures) -> Option<String> {
    Some(format!("{}, {}", digit_names(number.get(1)?)?, digit_names(number.get(2)?)?))
}

/// "code 482913" -> "code four eight two nine one three"
fn code(code: &Captures) -> Option<String> {
    let groups: Option<Vec<String>> = code.get(2)?.split(|c| [' ', '-'].contains(c)).map(digit_names).collect();
    Some(format!("{}{}", text(code, 1), groups?.join(", ")))
}

/// "4.5/5", "5/5 stars" and "5/1" are not fractions.
fn score(score: &Captures) -> Option<String> {
    let (reached, best) = (text(score, 1), text(score, 2));
    if best == "1" {
        return Some(format!("{reached} to 1{}", text(score, 3)));
    }
    let is_score = reached.contains('.') || reached == best || score.get(3).is_some();
    is_score.then(|| format!("{reached} out of {best}{}", text(score, 3)))
}

/// "$20-$30" -> "20 to $30", if it is one currency
fn money_range(range: &Captures) -> Option<String> {
    let currency = text(range, 1);
    let is_same = range.get(3).is_none_or(|second| second.iter().collect::<String>() == currency);
    is_same.then(|| format!("{} to {currency}", text(range, 2)))
}

/// "£45.50" -> "forty-five pounds and fifty pence", "$3.5 million" -> "three point five million dollars"
fn money(amount: &Captures) -> Option<String> {
    let currency = *amount.get(1)?.first()?;
    let number: Vec<char> = amount.get(2)?.iter().copied().filter(|&c| c != ',').collect();
    let (one, many, one_part, parts) = match currency {
        '$' => ("dollar", "dollars", "cent", "cents"),
        '£' => ("pound", "pounds", "penny", "pence"),
        '€' => ("euro", "euros", "cent", "cents"),
        '¥' => ("yen", "yen", "sen", "sen"),
        _ => ("rupee", "rupees", "paisa", "paise"),
    };
    if let Some(scale) = amount.get(3) {
        let scale: String = scale.iter().collect();
        let scale = match scale.as_str() {
            "K" | "k" => "thousand",
            "M" | "m" | "mn" => "million",
            "B" | "b" | "bn" => "billion",
            "T" | "t" => "trillion",
            scale => scale,
        };
        return Some(format!("{} {scale} {many}", decimal(&number)?));
    }
    let whole_and_fraction =
        number.iter().position(|&c| c == '.').map(|point| (&number[..point], &number[point + 1..]));
    let (whole, fraction) = whole_and_fraction.unwrap_or((&number, &[]));
    if fraction.len() > 2 {
        return Some(format!("{} {many}", decimal(&number)?));
    }
    let whole = Integer::parse(whole)?;
    let fraction: Vec<char> = fraction.iter().copied().chain(['0', '0']).take(2).collect();
    let fraction = Integer::parse(&fraction)?;
    let named = |number: &Integer, one: &str, many: &str| {
        format!("{} {}", number.cardinal(), if number.value() == 1 { one } else { many })
    };
    Some(match (whole.value(), fraction.value()) {
        (_, 0) => named(&whole, one, many),
        (0, _) => named(&fraction, one_part, parts),
        _ => format!("{} and {}", named(&whole, one, many), named(&fraction, one_part, parts)),
    })
}

/// "99¢" -> "ninety-nine cents"
fn cents(amount: &Captures) -> Option<String> {
    let noun = if text(amount, 1) == "1" { "cent" } else { "cents" };
    Some(format!("{} {noun}", decimal(amount.get(1)?)?))
}

/// "5'11"" -> "five foot eleven"
fn feet_and_inches(height: &Captures) -> Option<String> {
    let (feet, inches) = (Integer::of_group(height, 1)?, Integer::of_group(height, 2)?);
    (inches.value() < 12).then(|| format!("{} foot {}", feet.cardinal(), inches.cardinal()))
}

/// "1.5-2.5" -> "one point five to two point five"
fn decimal_range(range: &Captures) -> Option<String> {
    let has_mark = |group: usize| range.get(group).is_some_and(|number| number.contains(&'.') || number.contains(&','));
    let is_whole = !has_mark(1) && !has_mark(2);
    (!is_whole).then(|| Some(format!("{} to {}", decimal(range.get(1)?)?, decimal(range.get(2)?)?))).flatten()
}

/// The names of a unit: one, and several.
fn unit(name: &str) -> Option<(&'static str, &'static str)> {
    UNITS.iter().chain(&FRACTION_UNITS).find(|unit| unit.0 == name).map(|unit| (unit.1, unit.2))
}

/// "3/4 tsp" -> "3/4 of a teaspoon"
fn part_of_unit(quantity: &Captures) -> Option<String> {
    let (one, _) = unit(&text(quantity, 3))?;
    let article = if one.starts_with(['a', 'i', 'o']) || one.starts_with("hour") { "an" } else { "a" };
    Some(match (text(quantity, 1).as_str(), text(quantity, 2).as_str()) {
        ("1", "2") => format!("half {article} {one}"),
        (top, bottom) => format!("{top}/{bottom} of {article} {one}"),
    })
}

/// "1 and 1/2 tsp" -> "1 and 1/2 teaspoons"
fn mixed_number(quantity: &Captures) -> Option<String> {
    Some(format!(" and {} {}", text(quantity, 1), unit(&text(quantity, 2))?.1))
}

/// "200 mg" -> "two hundred milligrams"
fn quantity(quantity: &Captures) -> Option<String> {
    let (number, name) = (text(quantity, 1), text(quantity, 3));
    let is_attached = quantity.get(2)?.is_empty();
    let is_other = match name.as_str() {
        // "5m" can be millions or minutes, and "30s" an age or a decade
        "m" | "s" => is_attached,
        // "5g" is also a network
        "g" => is_attached && number.len() == 1,
        _ => false,
    };
    let (one, many) = unit(&name)?;
    let noun = if number == "1" { one } else { many };
    (!is_other).then(|| Some(format!("{} {noun}", decimal(quantity.get(1)?)?))).flatten()
}

fn roman(numeral: &str) -> Option<u64> {
    const NUMERALS: [&str; 24] = [
        "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII",
        "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV",
    ];
    (1..).zip(NUMERALS).find(|&(_, known)| known == numeral).map(|(value, _)| value)
}

/// "Henry VIII" -> "Henry the eighth"
fn ruler(name: &Captures) -> Option<String> {
    // "I" is more often the pronoun
    let value = roman(&text(name, 2)).filter(|&value| value > 1)?;
    Some(format!("{} the {}", text(name, 1), num2words::ordinal(&value.to_string())?))
}

/// "Rocky II" -> "Rocky two"
fn numbered_name(name: &Captures) -> Option<String> {
    Some(format!("{} {}", text(name, 1), cardinal(roman(&text(name, 2))?)))
}

/// "221B Baker Street" is not 221 billion.
fn numbered_door(door: &Captures) -> Option<String> {
    Some(format!("{}{} {}", text(door, 1), Integer::of_group(door, 2)?.cardinal(), text(door, 3)))
}

/// "README.md" -> "README dot MD"
fn name_ending(ending: &Captures) -> Option<String> {
    let ending = text(ending, 1);
    let is_word = ["com", "org", "net", "dev", "app", "zip", "swift", "toml", "wav", "py"].contains(&ending.as_str());
    Some(format!(" dot {}", if is_word { ending } else { ending.to_uppercase() }))
}

#[cfg(test)]
mod tests {
    use super::super::tts_norm::TtsNorm;

    #[track_caller]
    fn check(texts: &[(&str, &str)]) {
        let norm = TtsNorm::new().unwrap();
        for (text, expected) in texts {
            let text: Vec<char> = text.chars().collect();
            assert_eq!(norm.normalize(&text).into_iter().collect::<String>(), *expected);
        }
    }

    #[test]
    fn money() {
        check(&[
            (
                "They raised $3.5 million, then $2bn.",
                "They raised three point five million dollars, then two billion dollars.",
            ),
            ("£45.50, €30 and ¥1000", "forty-five pounds and fifty pence, thirty euros and one thousand yen"),
            ("£1.01 or $0.50", "one pound and one penny or fifty cents"),
            (
                "₹499, Rs. 1,50,000 or ₹5 lakh",
                "four hundred and ninety-nine rupees, one hundred and fifty thousand rupees or five lakh rupees",
            ),
            ("It's 99¢.", "It's ninety-nine cents."),
            ("$20-$30, $20-30 or -$5", "twenty to thirty dollars, twenty to thirty dollars or minus five dollars"),
            ("US$5/month", "US five dollars per month"),
        ]);
    }

    #[test]
    fn dates_and_times() {
        check(&[
            ("On Dec 24, 2026 at 7:05 pm.", "On December twenty-fourth, twenty twenty-six at seven oh five PM."),
            (
                "Due 24.12.2026 or 24/12/2026.",
                "Due December twenty-fourth, twenty twenty-six or December twenty-fourth, twenty twenty-six.",
            ),
            ("By 2026-12-24T18:30:00Z.", "By December twenty-fourth, twenty twenty-six at eighteen thirty."),
            (
                "From 1939-1945, 1939–45",
                "From nineteen thirty-nine to nineteen forty-five, nineteen thirty-nine to forty-five",
            ),
            ("Open 9am-5pm, Mon-Fri.", "Open nine AM to five PM, Monday to Friday."),
            ("9-5 pm, 9:00-17:00, 16:9", "nine to five PM, nine o'clock to seventeen o'clock, sixteen to nine"),
        ]);
    }

    #[test]
    fn numbers_and_codes() {
        check(&[
            ("1½ cups, 1 1/2 tsp, 3/4 oz, .5 mm", "one and a half cups, one and a half teaspoons, three quarters of an ounce, zero point five millimetres"),
            ("24/7, 9/11, 4.5/5 and 5/5 stars", "twenty-four seven, nine eleven, four point five out of five and five out of five stars"),
            ("He scored 9/10.", "He scored nine tenths."),
            ("10 - 3 = 7, 5 * 3, 6x4, 10²", "ten minus three equals seven, five times three, six by four, ten squared"),
            ("20-25°C and 1.5-2.5 kg", "twenty to twenty-five degrees Celsius and one point five to two point five kilograms"),
            ("192.168.0.1", "one nine two dot one six eight dot zero dot one"),
            ("Version v2.0.1", "Version two point zero point one"),
            ("+91 98765 43210", "plus nine one, nine eight seven six five, four three two one zero"),
            ("Call (555) 123-4567.", "Call five five five, one two three, four five six seven."),
            ("Your code is 482913. Dial 911.", "Your code is four eight two nine one three. Dial nine one one."),
        ]);
    }

    #[test]
    fn units() {
        check(&[
            ("Take 200 mg twice.", "Take two hundred milligrams twice."),
            (
                "1 g, 20 m², 100 km/h, 30 s",
                "one gram, twenty square metres, one hundred kilometres per hour, thirty seconds",
            ),
            ("3h 15m, 1h5min", "three hours fifteen minutes, one hour five minutes"),
            ("5g and 30s and 5m stay", "5g and 30s and 5m stay"),
            ("5 min. left. She is 5'11\".", "five minutes left. She is five foot eleven."),
        ]);
    }

    #[test]
    fn abbreviations_and_names() {
        check(&[
            ("Prof. Lee, Ph.D., met Sgt. Jones.", "Professor Lee, P H D, met Sergeant Jones."),
            ("J.K. Rowling is from the U.K.", "JK Rowling is from the UK."),
            ("Henry VIII, World War II, WWII", "Henry the eighth, World War two, World War Two"),
            ("Henry I think, the IV drip", "Henry I think, the IV drip"),
            (
                "At 221B Baker St., flat 4B: 7B people",
                "At two hundred and twenty-one B Baker Street, flat four B, seven billion people",
            ),
            ("README.md, example.com. Copyright © Bokbok™.", "README dot MD, example dot com. Copyright Bokbok."),
            ("Apple Inc. vs. Google, etc.", "Apple Incorporated versus Google, etcetera."),
        ]);
    }

    #[test]
    fn lines_without_a_point_end() {
        check(&[("Shopping\n\n- Milk\n- Eggs", "Shopping. - Milk.\n- Eggs"), ("one\nsentence", "one\nsentence")]);
    }

    #[test]
    fn links_stay_links() {
        check(&[("See https://a.com/1939-1945?x=.5 now", "See link now")]);
    }

    #[test]
    fn long_repetitive_text_takes_no_time() {
        let norm = TtsNorm::new().unwrap();
        let start = std::time::Instant::now();
        for part in [
            "1", "1,", "1-", "1.", "1 ", "1/", "$1", " ", "\n", "\n ", "a.", "A.", "+1 ", "1:", "1x", "Jan-", "½", "5'",
        ] {
            let text: Vec<char> = part.repeat(10_000 / part.chars().count()).chars().collect();
            norm.normalize(&text);
        }
        let limit = if cfg!(debug_assertions) { 60 } else { 6 };
        assert!(start.elapsed().as_secs() < limit, "{:?}", start.elapsed());
    }
}
