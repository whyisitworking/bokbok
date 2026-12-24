//! Stress marks and inflectional endings on phoneme strings.

pub const PRIMARY: char = 'ˈ';
pub const SECONDARY: char = 'ˌ';

/// Vowels, with diphthongs as the capital letters misaki writes them with.
pub fn is_vowel(c: char) -> bool {
    "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ".contains(c)
}

pub fn is_consonant(c: char) -> bool {
    "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ".contains(c)
}

/// Punctuation that makes a pause.
pub fn is_pause(c: char) -> bool {
    ";:,.!?—…".contains(c)
}

/// The sounds after which an American /t/ becomes a flap before a vowel.
fn flaps_following_t(c: char) -> bool {
    "AIOWYiuæɑəɛɪɹʊʌ".contains(c)
}

/// How strongly a word should be stressed, compared with its pronunciation in the lexicon. The numbers are
/// misaki's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emphasis {
    /// -2: no stress at all
    None,
    /// -1: one step less
    Weaker,
    /// -0.5: primary stress becomes secondary
    Reduced,
    /// 0: exactly secondary stress
    Secondary,
    /// 0.5: at least secondary stress
    AtLeastSecondary,
    /// 1: one step more
    Stronger,
    /// 2: primary stress
    Primary,
}

impl Emphasis {
    /// Moves the stress marks of `phonemes` accordingly. Words without a vowel cannot gain stress.
    pub fn apply(self, phonemes: &str) -> String {
        let has_primary = phonemes.contains(PRIMARY);
        let has_stress = has_primary || phonemes.contains(SECONDARY);
        match self {
            Emphasis::None => phonemes.replace([PRIMARY, SECONDARY], ""),
            Emphasis::Weaker if !has_primary => phonemes.replace(SECONDARY, ""),
            Emphasis::Weaker | Emphasis::Reduced | Emphasis::Secondary if has_primary => {
                phonemes.chars().filter(|&c| c != SECONDARY).map(|c| if c == PRIMARY { SECONDARY } else { c }).collect()
            }
            Emphasis::Secondary | Emphasis::AtLeastSecondary | Emphasis::Stronger if !has_stress => {
                stress_first_vowel(phonemes, SECONDARY)
            }
            Emphasis::Primary if !has_stress => stress_first_vowel(phonemes, PRIMARY),
            Emphasis::Stronger | Emphasis::Primary if !has_primary => phonemes.replace(SECONDARY, "ˈ"),
            _ => phonemes.to_string(),
        }
    }
}

fn stress_first_vowel(phonemes: &str, mark: char) -> String {
    let mut stressed = phonemes.to_string();
    if let Some(vowel) = phonemes.find(is_vowel) {
        stressed.insert(vowel, mark);
    }
    stressed
}

/// Adds the ending of plurals, possessives and the third person. `None` for an empty stem, like the other
/// endings.
pub fn with_s(stem: &str) -> Option<String> {
    let ending = match stem.chars().next_back()? {
        'p' | 't' | 'k' | 'f' | 'θ' => "s",
        's' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ' => "ᵻz",
        _ => "z",
    };
    Some(format!("{stem}{ending}"))
}

/// Adds the ending of the past tense.
pub fn with_ed(stem: &str) -> Option<String> {
    Some(match stem.chars().next_back()? {
        'p' | 'k' | 'f' | 'θ' | 'ʃ' | 's' | 'ʧ' => format!("{stem}t"),
        'd' => format!("{stem}ᵻd"),
        't' => match stem.chars().nth_back(1) {
            None => format!("{stem}ɪd"),
            Some(before) if flaps_following_t(before) => format!("{}ɾᵻd", &stem[..stem.len() - 1]),
            Some(_) => format!("{stem}ᵻd"),
        },
        _ => format!("{stem}d"),
    })
}

/// Adds the ending of the present participle.
pub fn with_ing(stem: &str) -> Option<String> {
    let mut sounds = stem.chars().rev();
    let has_flap = sounds.next()? == 't' && sounds.next().is_some_and(flaps_following_t);
    Some(if has_flap { format!("{}ɾɪŋ", &stem[..stem.len() - 1]) } else { format!("{stem}ɪŋ") })
}

/// misaki's spelling of the flap and the glottal stop in finished output.
pub fn respell_taps(phonemes: &str) -> String {
    phonemes.replace('ɾ', "T").replace('ʔ', "t")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emphasis_moves_marks() {
        assert_eq!(Emphasis::Primary.apply("kæt"), "kˈæt");
        assert_eq!(Emphasis::Primary.apply("ˌɪndəpˈɛndənt"), "ˌɪndəpˈɛndənt");
        assert_eq!(Emphasis::Reduced.apply("ˌɪndəpˈɛndənt"), "ɪndəpˌɛndənt");
        assert_eq!(Emphasis::Reduced.apply("kæt"), "kæt");
        assert_eq!(Emphasis::Secondary.apply("kæt"), "kˌæt");
        assert_eq!(Emphasis::None.apply("ˈiɡəl"), "iɡəl");
        assert_eq!(Emphasis::Primary.apply("pst"), "pst");
    }

    #[test]
    fn endings_assimilate_and_flap() {
        assert_eq!(with_s("kˈæt").as_deref(), Some("kˈæts"));
        assert_eq!(with_s("bˈʌs").as_deref(), Some("bˈʌsᵻz"));
        assert_eq!(with_ed("wˈAt").as_deref(), Some("wˈAɾᵻd"));
        assert_eq!(with_ed("ˈækt").as_deref(), Some("ˈæktᵻd"));
        assert_eq!(with_ing("sˈɪt").as_deref(), Some("sˈɪɾɪŋ"));
        assert_eq!(with_ing(""), None);
    }
}
