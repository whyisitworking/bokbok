//! misaki's `Lexicon`: two pronunciation dictionaries, special cases, and stripping of regular endings.
use super::phonology::{with_ed, with_ing, with_s, Emphasis, PRIMARY, SECONDARY};
use super::word::{Context, Currency, Part, Tag};
use crate::check;
use crate::error::Result;
use crate::fe::data::StrTable;
use crate::fe::unicode::{self, is_unchanged_by_lower, is_unchanged_by_upper, lower, upper};
use crate::weights::Weights;
use std::borrow::Cow;

/// The pronunciation lexicon.
pub struct Lexicon {
    /// Checked entries.
    gold: Dictionary,
    /// Entries of lesser quality, used after `gold`.
    silver: Dictionary,
}

/// A dictionary of the data file.
///
/// An entry is `"\0" phonemes`, or, if the pronunciation depends on the part of speech, a marker byte and
/// `tag "\x1f" phonemes` for each tag, separated by `"\x1d"`. The phonemes can be `"\x1e"`: none.
struct Dictionary(StrTable);

enum Entry<'a> {
    Plain(&'a str),
    ByTag(&'a str),
}

impl<'a> Entry<'a> {
    fn parse(entry: &'a [u8]) -> Option<Self> {
        let (marker, rest) = std::str::from_utf8(entry).ok()?.split_at_checked(1)?;
        Some(if marker == "\0" { Entry::Plain(rest) } else { Entry::ByTag(rest) })
    }

    /// Whether an entry has the right structure. The text itself is left to [`parse`](Self::parse), because
    /// this runs over the whole dictionary at load time.
    fn is_valid(entry: &[u8]) -> bool {
        match entry {
            [] => false,
            [0, ..] => true,
            [_, list @ ..] => list.split(|&b| b == b'\x1d').all(|item| item.contains(&b'\x1f')),
        }
    }

    /// The phonemes of an entry that does not depend on the tag.
    fn plain(&self) -> Option<&'a str> {
        match self {
            Entry::Plain(phonemes) => Some(phonemes),
            Entry::ByTag(_) => None,
        }
    }

    /// The phonemes listed for a tag: `Some(None)` if the entry says there are none.
    fn for_tag(&self, tag: &str) -> Option<Option<&'a str>> {
        let Entry::ByTag(list) = self else { return None };
        let phonemes = list.split('\x1d').filter_map(|item| item.split_once('\x1f')).find(|item| item.0 == tag)?.1;
        Some((phonemes != "\x1e").then_some(phonemes))
    }

    /// The phonemes to use for a word with this tag in this context.
    fn phonemes(&self, tag: Option<Tag>, context: Option<&Context>) -> Option<&'a str> {
        if let Entry::Plain(phonemes) = self {
            return Some(phonemes);
        }
        let is_last = context.is_some_and(|context| context.vowel_follows.is_none());
        let before_pause = if is_last { self.for_tag("None") } else { None };
        before_pause
            .or_else(|| self.for_tag(tag?.0))
            .or_else(|| self.for_tag(tag?.word_class()))
            .or_else(|| self.for_tag("DEFAULT"))
            .flatten()
    }
}

impl Dictionary {
    fn load(weights: &Weights, name: &str) -> Result<Self> {
        let table = StrTable::open(weights, name)?;
        check!(table.iter().all(|(_, entry)| Entry::is_valid(entry)), "bad entry in {name}");
        Ok(Dictionary(table))
    }

    fn get(&self, word: &str) -> Option<Entry<'_>> {
        Entry::parse(self.0.get(word)?)
    }

    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
}

fn symbol_name(word: &str) -> Option<&'static str> {
    match word {
        "%" => Some("percent"),
        "&" => Some("and"),
        "+" => Some("plus"),
        "@" => Some("at"),
        _ => None,
    }
}

/// Whether `s` has at least `n` characters.
fn has_chars(s: &str, n: usize) -> bool {
    n == 0 || s.chars().nth(n - 1).is_some()
}

/// `s` without its first character.
fn tail(s: &str) -> &str {
    let mut chars = s.chars();
    chars.next();
    chars.as_str()
}

/// An abbreviation such as "U.S.A": letters with points inside, at most two between them.
fn is_dotted_abbreviation(word: &str) -> bool {
    word.trim_matches('.').contains('.')
        && word.chars().all(|c| c == '.' || unicode::is_alpha(c))
        && word.split('.').all(|part| !has_chars(part, 3))
}

/// How a word is used, which decides between its pronunciations. A default usage asks for the lexicon's first choice.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Usage<'a> {
    pub tag: Option<Tag<'a>>,
    pub emphasis: Option<Emphasis>,
    pub context: Option<&'a Context>,
}

impl Usage<'_> {
    /// Asks for nothing but a certain stress.
    pub fn stressed(emphasis: Emphasis) -> Self {
        Usage { emphasis: Some(emphasis), ..Usage::default() }
    }
}

/// The longest runs of parts that the dictionaries might have, in characters, with room for an ending.
const LONGEST_KNOWN: usize = 64;

/// Tells which runs of a word's parts are not worth looking up. The search tries them all, so without this it would take
/// time by the cube of the length of a long link or code.
pub(super) struct Runs {
    /// For the first parts, from none to all, sums of what [`Runs::new`] counts.
    sums: Vec<[usize; 5]>,
}

impl Runs {
    pub fn new(parts: &[Part]) -> Self {
        let mut sums = vec![[0; 5]];
        let mut sum = [0; 5];
        let mut letters = 0; // without a point between them
        for part in parts {
            let word = normalize_word(&part.text);
            let is_only = |is_fine: fn(u8) -> bool| usize::from(!word.bytes().all(is_fine));
            letters = if word.ends_with('.') { 0 } else { letters + word.len() };
            let counts = [
                part.text.chars().count(),
                // what rules out an abbreviation such as "U.S.A."
                is_only(|b| b.is_ascii_alphabetic() || b == b'.'),
                usize::from(letters > 2),
                // what rules out a word in capitals
                is_only(|b| b.is_ascii_uppercase()),
                // what rules out a number
                is_only(|b| b.is_ascii_digit() || b == b',' || b == b'.'),
            ];
            sum = std::array::from_fn(|i| sum[i] + counts[i]);
            sums.push(sum);
        }
        Runs { sums }
    }

    /// False only if [`Lexicon::pronounce`] would give up on these parts together, but for a few oddities such as the letter "ı".
    pub fn may_be_known(&self, start: usize, end: usize) -> bool {
        let has_no = |what: usize, start: usize, end: usize| self.sums[start.max(end)][what] == self.sums[start][what];
        if end - start <= 3 || self.sums[end][0] - self.sums[start][0] <= LONGEST_KNOWN {
            return true;
        }
        // Of the first two letters, some may belong to those before the run.
        (has_no(1, start, end) && has_no(2, start + 2, end))
            // The first part can be a small letter or a minus, and the last three an ending: an apostrophe and an "s", or "ⓘⓝⓖ".
            || has_no(3, start + 1, end - 3)
            || has_no(4, start + 1, end - 3)
    }
}

impl Lexicon {
    /// Loads the dictionaries from the front end's data file.
    pub fn load(weights: &Weights) -> Result<Self> {
        Ok(Lexicon { gold: Dictionary::load(weights, "lex.gold")?, silver: Dictionary::load(weights, "lex.silver")? })
    }

    /// Pronounces a word or part of one (`Lexicon.__call__`), or gives up.
    pub(super) fn pronounce(&self, part: &Part, context: &Context) -> Option<String> {
        let word = normalize_word(part.alias.unwrap_or(&part.text));
        let emphasis = if is_unchanged_by_lower(&word) {
            None
        } else if is_unchanged_by_upper(&word) {
            Some(Emphasis::Primary)
        } else {
            Some(Emphasis::AtLeastSecondary)
        };
        let phonemes = match self.word(&word, part.tag, emphasis, context) {
            Some(phonemes) => self.append_currency(phonemes, part.currency),
            None => self.number(&word, part.currency, part.is_head)?,
        };
        Some(part.stress.map_or_else(|| phonemes.clone(), |stress| stress.apply(&phonemes)))
    }

    fn append_currency(&self, phonemes: String, currency: Option<Currency>) -> String {
        match currency.and_then(|currency| self.plural(currency.unit())) {
            Some(unit) => format!("{phonemes} {unit}"),
            None => phonemes,
        }
    }

    /// The pronunciation of the regular plural of a unit.
    pub(super) fn plural(&self, unit: &str) -> Option<String> {
        self.strip_s(&format!("{unit}s"), Usage::default())
    }

    /// `get_word`
    fn word(&self, word: &str, tag: Tag, emphasis: Option<Emphasis>, context: &Context) -> Option<String> {
        if let Some(phonemes) = self.special_case(word, tag, emphasis, context) {
            return Some(phonemes);
        }
        let usage = Usage { tag: Some(tag), emphasis, context: Some(context) };
        let word = self.uncapitalized(word, tag, context);
        if self.is_known(&word) {
            return self.lookup(&word, usage);
        }
        if let Some(stem) = word.strip_suffix("s'") {
            let singular = format!("{stem}'s");
            if self.is_known(&singular) {
                return self.lookup(&singular, usage);
            }
        }
        if let Some(stem) = word.strip_suffix('\'').filter(|stem| self.is_known(stem)) {
            return self.lookup(stem, usage);
        }
        self.strip_s(&word, usage).or_else(|| self.strip_ed(&word, usage)).or_else(|| {
            let emphasis = emphasis.or(Some(Emphasis::AtLeastSecondary));
            self.strip_ing(&word, Usage { emphasis, ..usage })
        })
    }

    /// The lower case of a capitalized or all-capitals word that is only known that way.
    fn uncapitalized<'w>(&self, word: &'w str, tag: Tag, context: &Context) -> Cow<'w, str> {
        let is_candidate = has_chars(word, 2)
            && word.chars().any(|c| c != '\'')
            && word.chars().all(|c| c == '\'' || unicode::is_alpha(c))
            && !is_unchanged_by_lower(word)
            && (tag != Tag::PROPER_NOUN || has_chars(word, 8))
            && !self.gold.contains(word)
            && !self.silver.contains(word)
            && (is_unchanged_by_upper(word) || is_unchanged_by_lower(tail(word)));
        if is_candidate {
            let lower = lower(word);
            let usage = Usage { tag: Some(tag), emphasis: None, context: Some(context) };
            let is_pronounceable = self.gold.contains(&lower)
                || self.silver.contains(&lower)
                || self.strip_s(&lower, usage).is_some()
                || self.strip_ed(&lower, usage).is_some()
                || self.strip_ing(&lower, usage).is_some();
            if is_pronounceable {
                return Cow::Owned(lower);
            }
        }
        Cow::Borrowed(word)
    }

    /// `get_special_case`: function words whose sound depends on what follows, symbols and abbreviations.
    fn special_case(&self, word: &str, tag: Tag, emphasis: Option<Emphasis>, context: &Context) -> Option<String> {
        let vowel_follows = context.vowel_follows;
        let in_context = Usage { context: Some(context), ..Usage::default() };
        let in_address = Usage { emphasis: Some(Emphasis::Reduced), ..in_context };
        let phonemes = match word {
            "." if tag == Tag::ADDRESS => return self.lookup("dot", in_address),
            "/" if tag == Tag::ADDRESS => return self.lookup("slash", in_address),
            "a" | "A" if tag == Tag::DETERMINER => "ɐ",
            "a" | "A" => "ˈA",
            "am" | "Am" | "AM" if tag.is_noun() => return self.spell_out(word),
            "am" if vowel_follows.is_some()
                && !matches!(emphasis, Some(Emphasis::AtLeastSecondary | Emphasis::Primary)) =>
            {
                "ɐm"
            }
            "am" | "Am" | "AM" => self.gold.get("am")?.plain()?,
            "AN" if tag.is_noun() => return self.spell_out(word),
            "an" | "An" | "AN" => "ɐn",
            "I" if tag == Tag::PRONOUN => "ˌI",
            "by" | "By" | "BY" if tag.word_class() == "ADV" => "bˈI",
            _ if is_infinitive_to(word, tag) => match vowel_follows {
                None => self.gold.get("to")?.plain()?,
                Some(true) => "tʊ",
                Some(false) => "tə",
            },
            // In capitals these two may be something else: "IN" can be Indiana, and "THE" part of a title that the
            // tagger took for a name. No case below applies to them, so they are looked up like any other word.
            "IN" if tag == Tag::PROPER_NOUN => return None,
            "in" | "In" | "IN" if vowel_follows.is_some() && tag == Tag::PREPOSITION => "ɪn",
            "in" | "In" | "IN" => "ˈɪn",
            "THE" if tag != Tag::DETERMINER => return None,
            "the" | "The" | "THE" if vowel_follows == Some(true) => "ði",
            "the" | "The" | "THE" => "ðə",
            "used" | "Used" | "USED" => {
                let is_habitual = context.to_follows && (tag == Tag::PAST_TENSE || tag == Tag::ADJECTIVE);
                self.gold.get("used")?.for_tag(if is_habitual { "VBD" } else { "DEFAULT" })??
            }
            _ if tag == Tag::PREPOSITION && ["vs", "vs."].iter().any(|vs| word.eq_ignore_ascii_case(vs)) => {
                return self.lookup("versus", in_context);
            }
            _ if is_dotted_abbreviation(word) => return self.spell_out(word),
            _ => return self.lookup(symbol_name(word)?, in_context),
        };
        Some(phonemes.to_string())
    }

    /// `get_NNP`: the names of the letters, with primary stress on the last one.
    fn spell_out(&self, word: &str) -> Option<String> {
        let mut names = String::new();
        for c in word.chars().filter(|&c| unicode::is_alpha(c)) {
            names += self.gold.get(&upper(c.encode_utf8(&mut [0; 4])))?.plain()?;
        }
        let mut spelled = Emphasis::Secondary.apply(&names);
        if let Some(last) = spelled.rfind(SECONDARY) {
            spelled.replace_range(last..last + SECONDARY.len_utf8(), "ˈ");
        }
        Some(spelled)
    }

    /// Whether the dictionaries, or spelling out, can pronounce the word as it is.
    fn is_known(&self, word: &str) -> bool {
        if self.gold.contains(word) || symbol_name(word).is_some() || self.silver.contains(word) {
            return true;
        }
        if word.is_empty() || !word.bytes().all(|b| b.is_ascii_alphabetic()) {
            return false;
        }
        word.len() == 1
            || (is_unchanged_by_upper(word) && self.gold.contains(&lower(word)))
            || is_unchanged_by_upper(tail(word))
    }

    /// Looks a word up; words in capitals that the dictionaries do not have are spelled out.
    pub(super) fn lookup(&self, word: &str, usage: Usage) -> Option<String> {
        let is_capitals = is_unchanged_by_upper(word) && !self.gold.contains(word);
        let is_proper_noun = is_capitals && usage.tag == Some(Tag::PROPER_NOUN);
        let word = if is_capitals { Cow::Owned(lower(word)) } else { Cow::Borrowed(word) };
        let gold = self.gold.get(&word);
        let entry = if is_proper_noun { gold } else { gold.or_else(|| self.silver.get(&word)) };
        let phonemes = entry.and_then(|entry| entry.phonemes(usage.tag, usage.context));
        if phonemes.is_none_or(|phonemes| is_proper_noun && !phonemes.contains(PRIMARY)) {
            if let Some(spelled) = self.spell_out(&word) {
                return Some(spelled);
            }
        }
        let phonemes = phonemes?;
        Some(usage.emphasis.map_or_else(|| phonemes.to_string(), |emphasis| emphasis.apply(phonemes)))
    }

    /// `stem_s`: pronounces a word in -s from its stem.
    fn strip_s(&self, word: &str, usage: Usage) -> Option<String> {
        let without_s = word.strip_suffix('s').filter(|_| has_chars(word, 3))?;
        let is_long = has_chars(word, 5);
        let is_known = |stem: &&str| self.is_known(stem);
        let from_s = || Some(without_s).filter(|stem| !stem.ends_with('s')).filter(is_known);
        let from_es = || {
            let stem = without_s
                .strip_suffix('\'')
                .or_else(|| without_s.strip_suffix('e').filter(|stem| is_long && !stem.ends_with('i')));
            stem.filter(is_known)
        };
        let from_ies = || {
            let stem = without_s.strip_suffix("ie").filter(|_| is_long)?;
            Some(format!("{stem}y")).filter(|stem| self.is_known(stem))
        };
        let stem = from_s().or_else(from_es).map(Cow::Borrowed).or_else(|| from_ies().map(Cow::Owned))?;
        with_s(&self.lookup(&stem, usage)?)
    }

    /// `stem_ed`: pronounces a word in -ed from its stem.
    fn strip_ed(&self, word: &str, usage: Usage) -> Option<String> {
        let without_d = word.strip_suffix('d').filter(|_| has_chars(word, 4))?;
        let from_d = Some(without_d).filter(|stem| !stem.ends_with('d') && self.is_known(stem));
        let stem = from_d.or_else(|| {
            let stem = without_d.strip_suffix('e').filter(|stem| !stem.ends_with('e') && has_chars(word, 5));
            stem.filter(|stem| self.is_known(stem))
        })?;
        with_ed(&self.lookup(stem, usage)?)
    }

    /// `stem_ing`: pronounces a word in -ing from its stem.
    fn strip_ing(&self, word: &str, usage: Usage) -> Option<String> {
        let without_ing = word.strip_suffix("ing").filter(|_| has_chars(word, 5))?;
        let is_long = has_chars(word, 6);
        let stem = if is_long && self.is_known(without_ing) {
            Cow::Borrowed(without_ing)
        } else {
            let with_e = format!("{without_ing}e");
            if self.is_known(&with_e) {
                Cow::Owned(with_e)
            } else {
                let stem = undoubled(without_ing).filter(|stem| is_long && self.is_known(stem))?;
                Cow::Borrowed(stem)
            }
        };
        with_ing(&self.lookup(&stem, usage)?)
    }
}

/// Whether the word is "to" (in capitals only if it is tagged as such).
pub(super) fn is_infinitive_to(word: &str, tag: Tag) -> bool {
    matches!(word, "to" | "To") || (word == "TO" && (tag == Tag::TO || tag == Tag::PREPOSITION))
}

/// Undoes the doubling of a final consonant, as in "running" or "picnicking".
fn undoubled(stem: &str) -> Option<&str> {
    let mut last_two = stem.chars().rev();
    let (last, before) = (last_two.next()?, last_two.next()?);
    let is_doubled = (last == before && "bcdgklmnprstvxz".contains(last)) || (before, last) == ('c', 'k');
    is_doubled.then(|| &stem[..stem.len() - last.len_utf8()])
}

/// Straight apostrophes, compatibility characters resolved, and ASCII digits.
fn normalize_word(word: &str) -> Cow<'_, str> {
    if word.is_ascii() {
        return Cow::Borrowed(word);
    }
    let straightened = word.chars().map(|c| if matches!(c, '‘' | '’') { '\'' } else { c });
    let mut normalized = String::with_capacity(word.len());
    for c in unicode::nfkc(straightened) {
        match unicode::digit_value(c).filter(|_| unicode::is_digit(c)) {
            Some(value) => normalized += &value.to_string(),
            None => normalized.push(c),
        }
    }
    Cow::Owned(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fe::test_data;

    #[test]
    fn long_runs_are_skipped_only_if_unknown() {
        let part = |text: &str| Part::new(text.to_string(), Tag::NUMBER, false);
        let word = |text: &str| Runs::new(&text.chars().map(|c| part(&c.to_string())).collect::<Vec<_>>());
        for text in ["a.", "aB.", "1..", "A", "1,"] {
            assert!(word(&text.repeat(70)).may_be_known(0, 70), "{text}");
        }
        for ending in ["'s", "s", "th"] {
            assert!(word(&format!("-{}{ending}", "1".repeat(70))).may_be_known(0, 70), "{ending}");
            assert!(word(&format!("a{}{ending}", "B".repeat(70))).may_be_known(0, 70), "{ending}");
        }
        for text in ["x1", "a-", "aB", "aBc.", "1-", "½"] {
            let word = word(&text.repeat(70));
            assert!(word.may_be_known(3, 60) && !word.may_be_known(3, 70), "{text}");
        }
        let Some(weights) = test_data() else { return };
        for name in ["lex.gold", "lex.silver"] {
            let table = StrTable::open(&weights, name).unwrap();
            let longest = table.iter().map(|(word, _)| word.len()).max().unwrap();
            assert!(longest + 4 <= LONGEST_KNOWN, "{longest}");
        }
    }

    #[test]
    fn function_words_depend_on_what_follows() {
        let Some(weights) = test_data() else { return };
        let lexicon = Lexicon::load(&weights).unwrap();
        let say = |word: &str, tag: Tag, vowel_follows| {
            let context = Context { vowel_follows, to_follows: false };
            lexicon.pronounce(&Part::new(word.to_string(), tag, true), &context)
        };
        assert_eq!(say("the", Tag::DETERMINER, Some(true)).as_deref(), Some("ði"));
        assert_eq!(say("the", Tag::DETERMINER, Some(false)).as_deref(), Some("ðə"));
        assert_eq!(say("in", Tag::PREPOSITION, Some(true)).as_deref(), Some("ɪn"));
        assert_eq!(say("in", Tag::PREPOSITION, None).as_deref(), Some("ˈɪn"));
        assert_eq!(say("zyxgorp", Tag::ADJECTIVE, None), None);
    }

    #[test]
    fn abbreviations_have_short_parts() {
        assert!(is_dotted_abbreviation("U.S.A."));
        assert!(is_dotted_abbreviation("Ph.D"));
        assert!(!is_dotted_abbreviation("example.com"));
        assert!(!is_dotted_abbreviation("etc."));
    }

    #[test]
    fn doubled_consonants_are_undone() {
        assert_eq!(undoubled("runn"), Some("run"));
        assert_eq!(undoubled("picnick"), Some("picnic"));
        assert_eq!(undoubled("see"), None);
    }

    #[test]
    fn words_are_normalized_to_ascii_where_possible() {
        assert_eq!(normalize_word("don’t"), "don't");
        assert_eq!(normalize_word("x²"), "x2");
        assert_eq!(normalize_word("٣"), "3");
    }
}
