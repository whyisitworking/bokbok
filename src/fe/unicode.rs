//! Unicode helpers that reproduce CPython 3.11's `str` methods, `unicodedata.normalize` and the character
//! classes of its `re` module exactly.
//!
//! The tables (Unicode 14) were read off the Python that produced the reference output. The standard
//! library's `char` methods are deliberately not used for anything beyond ASCII: they follow a newer
//! Unicode version.
//!
//! Tables derived from the Unicode Character Database via CPython (Unicode License v3; PSF).
//! See THIRD_PARTY_NOTICES.md.
use super::unicode_tables::*;

// ---- lookups --------------------------------------------------------------------------------------

/// The value of the range that contains `code`, or 0.
const fn range_value(ranges: &[(u32, u32, u32)], code: u32) -> u32 {
    let (mut low, mut high) = (0, ranges.len());
    while low < high {
        let mid = (low + high) / 2;
        if ranges[mid].1 < code {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    if low < ranges.len() && ranges[low].0 <= code {
        ranges[low].2
    } else {
        0
    }
}

static ASCII_PROPERTIES: [u32; 128] = {
    let mut table = [0; 128];
    let mut code = 0;
    while code < 128 {
        table[code] = range_value(&PROPERTY_RANGES, code as u32);
        code += 1;
    }
    table
};

#[inline]
fn has_property(c: char, mask: u32) -> bool {
    let properties = match ASCII_PROPERTIES.get(c as usize) {
        Some(&properties) => properties,
        None => range_value(&PROPERTY_RANGES, c as u32),
    };
    properties & mask != 0
}

fn mapped_char(table: &[(char, char)], c: char) -> char {
    table.binary_search_by_key(&c, |&(from, _)| from).map_or(c, |i| table[i].1)
}

/// The replacement of `c` in one of the string-valued mapping tables.
fn mapped_str(table: &[(char, u16, u16)], c: char) -> Option<&'static [char]> {
    let i = table.binary_search_by_key(&c, |&(from, _, _)| from).ok()?;
    let (_, offset, len) = table[i];
    POOL.get(usize::from(offset)..)?.get(..usize::from(len))
}

fn push_mapped(out: &mut impl Extend<char>, table: &[(char, u16, u16)], c: char) {
    match mapped_str(table, c) {
        Some(mapped) => out.extend(mapped.iter().copied()),
        None => out.extend([c]),
    }
}

// ---- character classes ----------------------------------------------------------------------------

macro_rules! character_classes {
    ($($(#[$doc:meta])* $name:ident = $mask:expr;)*) => {
        $($(#[$doc])* #[inline] pub fn $name(c: char) -> bool { has_property(c, $mask) })*
    };
}

character_classes! {
    /// `str.isalpha`
    is_alpha = IS_ALPHA;
    /// `str.isdigit` (includes superscripts, for example)
    is_digit = IS_DIGIT;
    /// `str.isdecimal`, which is also `\d` in `re`
    is_decimal = IS_DECIMAL;
    /// `str.isalnum`
    is_alnum = IS_ALPHA | IS_DIGIT | IS_DECIMAL | IS_NUMERIC;
    /// `str.isspace`, which is also `\s` in `re`
    is_space = IS_SPACE;
    /// `str.isupper`
    is_upper = IS_UPPER;
    /// `str.islower`
    is_lower = IS_LOWER;
    /// General category Lt
    is_title = IS_TITLE;
    /// `\p{Lu}` in the `regex` module
    is_uppercase_letter = IS_P_LU;
    /// `\p{Ll}` in the `regex` module
    is_lowercase_letter = IS_P_LL;
    /// `\p{L}` in the `regex` module
    is_letter = IS_P_L;
    /// `\d` in the `regex` module
    is_regex_digit = IS_RX_D;
    /// Whether `re`'s IGNORECASE has any effect on the character
    is_re_cased = IS_SRE_CASED;
}

/// `\w` in `re`: `str.isalnum` or an underscore.
#[inline]
pub fn is_word(c: char) -> bool {
    c == '_' || is_alnum(c)
}

/// Whether `s` is non-empty and every character satisfies `class`, as Python's `str.is...` methods.
pub fn all(s: &str, class: impl Fn(char) -> bool) -> bool {
    !s.is_empty() && s.chars().all(class)
}

/// The lower case that `re` compares under IGNORECASE (one character to one character).
#[inline]
pub fn re_lower(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        mapped_char(&SRE_LOWER, c)
    }
}

/// The counterpart of [`re_lower`].
pub fn re_upper(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_uppercase()
    } else {
        mapped_char(&SRE_UPPER, c)
    }
}

/// `unicodedata.combining`: the canonical combining class.
pub fn combining_class(c: char) -> u32 {
    if c < '\u{300}' {
        0
    } else {
        range_value(&COMBINING_RANGES, c as u32)
    }
}

/// The integer value of a digit in any script (including superscripts), if `c` is one.
pub fn digit_value(c: char) -> Option<u32> {
    c.to_digit(10).or_else(|| {
        let i = DIGIT_VALUES.binary_search_by_key(&c, |&(digit, _)| digit).ok()?;
        Some(DIGIT_VALUES[i].1)
    })
}

// ---- case -----------------------------------------------------------------------------------------

/// CPython's `handle_capital_sigma`: a capital sigma lowers to the final form when the nearest character
/// before it that is not case-ignorable is cased and the nearest one after it is not.
fn is_final_sigma(before: &str, after: &str) -> bool {
    fn reaches_cased(mut chars: impl Iterator<Item = char>) -> bool {
        chars.find(|&c| !has_property(c, IS_CASE_IGN)).is_some_and(|c| has_property(c, IS_CASED))
    }
    reaches_cased(before.chars().rev()) && !reaches_cased(after.chars())
}

fn push_lower(out: &mut String, s: &str, at: usize, c: char) {
    match c {
        _ if c.is_ascii() => out.push(c.to_ascii_lowercase()),
        'Σ' if is_final_sigma(&s[..at], &s[at + c.len_utf8()..]) => out.push('ς'),
        'Σ' => out.push('σ'),
        _ => push_mapped(out, &LOWER, c),
    }
}

/// `str.lower`, with full mappings and the final-sigma rule.
pub fn lower(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(s.len());
    s.char_indices().for_each(|(at, c)| push_lower(&mut out, s, at, c));
    out
}

/// `str.upper`, with full mappings (`ß` becomes `SS`).
pub fn upper(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_uppercase();
    }
    let mut out = String::with_capacity(s.len());
    s.chars().for_each(|c| push_mapped(&mut out, &UPPER, c));
    out
}

/// `str.capitalize`: the first character in title case, the rest in lower case.
pub fn capitalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (at, c) in s.char_indices() {
        match at {
            0 => push_mapped(&mut out, &TITLE, c),
            _ => push_lower(&mut out, s, at, c),
        }
    }
    out
}

/// Whether `lower(s) == s`, without allocating for ASCII.
pub fn is_unchanged_by_lower(s: &str) -> bool {
    if s.is_ascii() {
        !s.bytes().any(|b| b.is_ascii_uppercase())
    } else {
        lower(s) == s
    }
}

/// Whether `upper(s) == s`, without allocating for ASCII.
pub fn is_unchanged_by_upper(s: &str) -> bool {
    if s.is_ascii() {
        !s.bytes().any(|b| b.is_ascii_lowercase())
    } else {
        upper(s) == s
    }
}

// ---- normalization --------------------------------------------------------------------------------

/// Hangul syllables are composed and decomposed arithmetically (Unicode standard, section 3.12).
mod hangul {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const L_COUNT: u32 = 19;
    const V_COUNT: u32 = 21;
    const T_COUNT: u32 = 28;
    const S_COUNT: u32 = L_COUNT * V_COUNT * T_COUNT;

    fn index(c: char, base: u32, count: u32) -> Option<u32> {
        (c as u32).checked_sub(base).filter(|&i| i < count)
    }

    pub fn decompose(c: char) -> Option<impl Iterator<Item = char>> {
        let syllable = index(c, S_BASE, S_COUNT)?;
        let lead = L_BASE + syllable / (V_COUNT * T_COUNT);
        let vowel = V_BASE + syllable % (V_COUNT * T_COUNT) / T_COUNT;
        let tail = Some(syllable % T_COUNT).filter(|&t| t != 0).map(|t| T_BASE + t);
        Some([Some(lead), Some(vowel), tail].into_iter().flatten().filter_map(char::from_u32))
    }

    pub fn compose(first: char, second: char) -> Option<char> {
        if let (Some(lead), Some(vowel)) = (index(first, L_BASE, L_COUNT), index(second, V_BASE, V_COUNT)) {
            return char::from_u32(S_BASE + (lead * V_COUNT + vowel) * T_COUNT);
        }
        let syllable = index(first, S_BASE, S_COUNT)?;
        let tail = index(second, T_BASE, T_COUNT)?;
        if syllable % T_COUNT == 0 && tail != 0 {
            char::from_u32(first as u32 + tail)
        } else {
            None
        }
    }
}

fn decompose(s: impl IntoIterator<Item = char>, table: &[(char, u16, u16)]) -> Vec<char> {
    let mut out = Vec::new();
    for c in s {
        match hangul::decompose(c) {
            Some(parts) => out.extend(parts),
            None => push_mapped(&mut out, table, c),
        }
    }
    // canonical ordering: each run of combining marks is sorted (stably) by combining class
    for run in out.chunk_by_mut(|&a, &b| combining_class(a) != 0 && combining_class(b) != 0) {
        run.sort_by_key(|&c| combining_class(c));
    }
    out
}

fn compose_pair(first: char, second: char) -> Option<char> {
    hangul::compose(first, second).or_else(|| {
        let i = COMPOSITIONS.binary_search_by_key(&(first, second), |&(a, b, _)| (a, b)).ok()?;
        Some(COMPOSITIONS[i].2)
    })
}

/// Canonical composition (UAX #15) of a decomposed string.
fn compose(decomposed: Vec<char>) -> Vec<char> {
    let mut out: Vec<char> = Vec::with_capacity(decomposed.len());
    let mut starter: Option<usize> = None;
    // combining class of the last character kept after the starter (0: none in between)
    let mut last_class = 0;
    for c in decomposed {
        let class = combining_class(c);
        if let Some(at) = starter.filter(|_| last_class < class || last_class == 0) {
            if let Some(composed) = compose_pair(out[at], c) {
                out[at] = composed;
                continue;
            }
        }
        if class == 0 {
            starter = Some(out.len());
        }
        last_class = class;
        out.push(c);
    }
    out
}

/// `unicodedata.normalize("NFD", s)`
pub fn nfd(s: impl IntoIterator<Item = char>) -> Vec<char> {
    decompose(s, &NFD)
}

/// `unicodedata.normalize("NFKD", s)`
pub fn nfkd(s: impl IntoIterator<Item = char>) -> Vec<char> {
    decompose(s, &NFKD)
}

/// `unicodedata.normalize("NFKC", s)`
pub fn nfkc(s: impl IntoIterator<Item = char>) -> Vec<char> {
    compose(decompose(s, &NFKD))
}

// ---- UTF-8 ----------------------------------------------------------------------------------------

/// Decodes UTF-8, replacing invalid input: every byte that does not start a valid sequence becomes one
/// U+FFFD. (`String::from_utf8_lossy` would replace a truncated sequence as a whole.)
pub fn decode_utf8(mut bytes: &[u8]) -> Vec<char> {
    let mut out = Vec::with_capacity(bytes.len());
    loop {
        let error = match std::str::from_utf8(bytes) {
            Ok(valid) => {
                out.extend(valid.chars());
                return out;
            }
            Err(error) => error,
        };
        let (valid, rest) = bytes.split_at(error.valid_up_to());
        out.extend(std::str::from_utf8(valid).unwrap_or_default().chars());
        out.push(char::REPLACEMENT_CHARACTER);
        bytes = rest.get(1..).unwrap_or_default();
    }
}

// ---- trimming -------------------------------------------------------------------------------------

/// `s.lstrip()`
pub fn trim_start(s: &[char]) -> &[char] {
    let start = s.iter().position(|&c| !is_space(c)).unwrap_or(s.len());
    &s[start..]
}

/// `s.strip()`
pub fn trim(s: &[char]) -> &[char] {
    let s = trim_start(s);
    let end = s.iter().rposition(|&c| !is_space(c)).map_or(0, |last| last + 1);
    &s[..end]
}

/// `s.strip()` for a string
pub fn trim_str(s: &str) -> &str {
    s.trim_matches(is_space)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_is_final_only_at_the_end_of_a_word() {
        assert_eq!(lower("ΟΔΟΣ ΣΟΦΟΣ."), "οδος σοφος.");
        assert_eq!(capitalize("ΣΑΣ"), "Σας");
    }

    #[test]
    fn full_case_mappings_can_grow() {
        assert_eq!(upper("straße"), "STRASSE");
        assert_eq!(lower("İ"), "i\u{307}");
    }

    #[test]
    fn composition_is_blocked_by_an_equal_class() {
        // the second acute has the class of the first, so only the first composes
        assert_eq!(nfkc("a\u{301}\u{301}".chars()), ['á', '\u{301}']);
        assert_eq!(nfkc("\u{1112}\u{1161}\u{11AB}".chars()), ['한']);
        assert_eq!(nfd("한".chars()), ['\u{1112}', '\u{1161}', '\u{11AB}']);
    }

    #[test]
    fn each_invalid_byte_is_replaced() {
        // a truncated three-byte sequence is two bad bytes
        assert_eq!(decode_utf8(b"a\xE2\x82z"), ['a', '\u{FFFD}', '\u{FFFD}', 'z']);
        // surrogates and overlong forms are invalid too
        assert_eq!(decode_utf8(b"\xED\xA0\x80"), ['\u{FFFD}'; 3]);
        assert_eq!(decode_utf8(b"\xC0\xAF"), ['\u{FFFD}'; 2]);
        assert_eq!(decode_utf8("é漢😀".as_bytes()), ['é', '漢', '😀']);
    }

    #[test]
    fn trimming_uses_python_whitespace() {
        // U+001C..U+001F are whitespace to Python but not to Rust
        assert_eq!(trim(&['\u{1C}', 'a', '\u{A0}']), ['a']);
        assert!(trim(&[' ', '\n']).is_empty());
    }
}
