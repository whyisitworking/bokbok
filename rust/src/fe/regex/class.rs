//! Character classes: categories such as `\w`, sorted code point ranges, and compiled `[...]` sets.
use super::Options;
use crate::fe::unicode;

/// An inclusive range of code points.
pub type CodeRange = (u32, u32);

/// A named class of characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    /// `\d` in `re`
    Digit,
    /// `\d` in the `regex` module
    RegexDigit,
    /// `\s`
    Space,
    /// `\w`
    Word,
    /// `\p{L}`
    Letter,
    /// `\p{Lu}`
    UppercaseLetter,
    /// `\p{Ll}`
    LowercaseLetter,
}

impl Category {
    pub fn contains(self, c: char) -> bool {
        match self {
            Category::Digit => unicode::is_decimal(c),
            Category::RegexDigit => unicode::is_regex_digit(c),
            Category::Space => unicode::is_space(c),
            Category::Word => unicode::is_word(c),
            Category::Letter => unicode::is_letter(c),
            Category::UppercaseLetter => unicode::is_uppercase_letter(c),
            Category::LowercaseLetter => unicode::is_lowercase_letter(c),
        }
    }
}

/// One item of a `[...]` set in the parse tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassItem {
    Literal(u32),
    Range(u32, u32),
    Category { category: Category, negated: bool },
}

/// Characters that match each other under IGNORECASE although their simple lower cases differ
/// (`re/_casefix.py`).
const CASE_VARIANTS: [&[char]; 24] = [
    &['i', 'ı'],
    &['s', 'ſ'],
    &['\u{B5}', '\u{3BC}'],
    &['\u{345}', '\u{3B9}', '\u{1FBE}'],
    &['\u{390}', '\u{1FD3}'],
    &['\u{3B0}', '\u{1FE3}'],
    &['\u{3B2}', '\u{3D0}'],
    &['\u{3B5}', '\u{3F5}'],
    &['\u{3B8}', '\u{3D1}'],
    &['\u{3BA}', '\u{3F0}'],
    &['\u{3C0}', '\u{3D6}'],
    &['\u{3C1}', '\u{3F1}'],
    &['\u{3C2}', '\u{3C3}'],
    &['\u{3C6}', '\u{3D5}'],
    &['\u{432}', '\u{1C80}'],
    &['\u{434}', '\u{1C81}'],
    &['\u{43E}', '\u{1C82}'],
    &['\u{441}', '\u{1C83}'],
    &['\u{442}', '\u{1C84}', '\u{1C85}'],
    &['\u{44A}', '\u{1C86}'],
    &['\u{463}', '\u{1C87}'],
    &['\u{1C88}', '\u{A64B}'],
    &['\u{1E61}', '\u{1E9B}'],
    &['\u{FB05}', '\u{FB06}'],
];

/// All characters equivalent to the lower-case code point `lower`, itself included.
pub fn case_variants(lower: u32) -> Vec<u32> {
    let variants = char::from_u32(lower).and_then(|c| CASE_VARIANTS.iter().find(|group| group.contains(&c)));
    match variants {
        Some(group) => group.iter().map(|&c| c as u32).collect(),
        None => vec![lower],
    }
}

/// [`unicode::re_lower`] for code points; surrogates have no case.
pub fn lower_code(code: u32) -> u32 {
    char::from_u32(code).map_or(code, |c| unicode::re_lower(c) as u32)
}

/// [`unicode::is_re_cased`] for code points.
pub fn is_cased_code(code: u32) -> bool {
    char::from_u32(code).is_some_and(unicode::is_re_cased)
}

/// Sorts ranges and merges those that touch, as [`ranges_contain`] requires.
pub fn merge_ranges(ranges: &mut Vec<CodeRange>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, kept| {
        let touches = next.0 <= kept.1.saturating_add(1);
        if touches {
            kept.1 = kept.1.max(next.1);
        }
        touches
    });
}

/// Whether sorted, disjoint `ranges` contain `code`.
pub fn ranges_contain(ranges: &[CodeRange], code: u32) -> bool {
    let i = ranges.partition_point(|&(_, last)| last < code);
    ranges.get(i).is_some_and(|&(first, _)| first <= code)
}

/// A bitmap over the ASCII characters.
#[derive(Clone, Copy, Debug, Default)]
pub struct AsciiSet([u64; 2]);

impl AsciiSet {
    pub fn from_fn(contains: impl Fn(char) -> bool) -> Self {
        let mut bits = [0; 2];
        for c in (0..128u8).filter(|&c| contains(char::from(c))) {
            bits[usize::from(c >> 6)] |= 1 << (c & 63);
        }
        AsciiSet(bits)
    }

    /// Whether the set contains `c`, or `None` if `c` is not ASCII.
    #[inline]
    pub fn get(&self, c: char) -> Option<bool> {
        let word = self.0.get(c as usize >> 6)?;
        Some(word >> (c as u32 & 63) & 1 != 0)
    }
}

/// A compiled `[...]` set.
#[derive(Debug)]
pub struct CharClass {
    negated: bool,
    ranges: Vec<CodeRange>,
    categories: Vec<(Category, bool)>,
    /// Ranges under IGNORECASE that reach beyond the Basic Multilingual Plane, where sre does not expand
    /// the case variants but also tests the upper case of the character.
    folded_ranges: Vec<CodeRange>,
    ascii: AsciiSet,
}

impl CharClass {
    /// Compiles a set. The flag says whether the class must be tested on the lower case of the character
    /// (sre's `IN_UNI_IGNORE`), which is so under IGNORECASE if any member has case.
    pub fn compile(negated: bool, items: &[ClassItem], options: Options) -> (Self, bool) {
        let mut class = CharClass::empty(negated);
        let mut has_cased = false;
        for &item in items {
            match item {
                ClassItem::Category { category, negated } => class.categories.push((category, negated)),
                ClassItem::Literal(code) if options.ignore_case => {
                    has_cased |= class.add_literal_folded(code);
                }
                ClassItem::Range(first, last) if options.ignore_case => {
                    has_cased |= class.add_range_folded(first, last);
                }
                ClassItem::Literal(code) => class.ranges.push((code, code)),
                ClassItem::Range(first, last) => class.ranges.push((first, last)),
            }
        }
        class.finish();
        (class, options.ignore_case && has_cased)
    }

    /// The class of the given code points.
    pub fn of_codes(negated: bool, codes: &[u32]) -> Self {
        let mut class = CharClass::empty(negated);
        class.ranges.extend(codes.iter().map(|&code| (code, code)));
        class.finish();
        class
    }

    fn empty(negated: bool) -> Self {
        CharClass {
            negated,
            ranges: Vec::new(),
            categories: Vec::new(),
            folded_ranges: Vec::new(),
            ascii: AsciiSet::default(),
        }
    }

    fn finish(&mut self) {
        merge_ranges(&mut self.ranges);
        self.ascii = AsciiSet::from_fn(|c| self.contains_slow(c));
    }

    fn add_variants(&mut self, lower: u32) {
        self.ranges.extend(case_variants(lower).into_iter().map(|code| (code, code)));
    }

    /// Adds a literal under IGNORECASE; returns whether it has case.
    fn add_literal_folded(&mut self, code: u32) -> bool {
        let lower = lower_code(code);
        if lower <= 0xFFFF {
            self.add_variants(lower);
            is_cased_code(code)
        } else {
            self.ranges.push((code, code));
            true
        }
    }

    /// Adds a range under IGNORECASE; returns whether any member has case.
    fn add_range_folded(&mut self, first: u32, last: u32) -> bool {
        for code in first..=last {
            let lower = lower_code(code);
            if lower > 0xFFFF {
                self.folded_ranges.push((first, last));
                return true;
            }
            self.add_variants(lower);
        }
        (first..=last).any(is_cased_code)
    }

    #[inline]
    pub fn contains(&self, c: char) -> bool {
        self.ascii.get(c).unwrap_or_else(|| self.contains_slow(c))
    }

    fn contains_slow(&self, c: char) -> bool {
        let is_member = ranges_contain(&self.ranges, c as u32)
            || self.categories.iter().any(|&(category, negated)| category.contains(c) != negated)
            || self.folded_ranges.iter().any(|&(first, last)| {
                let range = first..=last;
                range.contains(&(c as u32)) || range.contains(&(unicode::re_upper(c) as u32))
            });
        is_member != self.negated
    }

    /// The members as ranges, if the class is nothing more than that.
    pub fn as_ranges(&self) -> Option<&[CodeRange]> {
        let is_plain = !self.negated && self.categories.is_empty() && self.folded_ranges.is_empty();
        is_plain.then_some(&self.ranges)
    }
}
