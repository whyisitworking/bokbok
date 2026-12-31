//! Cuts long text into sections that are read one after another.
use super::frontend::MAX_CHARS;

/// The most characters that are prepared at once, but for a longer word. Few enough that a long text begins almost as
/// soon as a short one, and that whoever stops it is not kept waiting; enough that nearly every section can end with a
/// sentence.
const SECTION: usize = 3_000;

/// As much of a text as to prepare at once, cut where a reader would pause: preferably after a paragraph, else after a
/// sentence, a line, a clause or a word. Numbers and abbreviations stay with their neighbours as long as there is
/// another place, since "5 km" is read differently in two parts. A word, such as a long link, stays whole if the front
/// end takes it at all: half a link is spelled out.
pub fn first_section(text: &str) -> &str {
    let Some((limit, _)) = text.char_indices().nth(SECTION) else { return text };
    let section = &text[..limit];
    let after = |line_break: &str| section.rfind(line_break).map(|at| at + line_break.len());
    let spaces = || section.rmatch_indices(char::is_whitespace).map(|(at, space)| at + space.len());
    // Judges a place by the text before and after the space, or all of the spaces.
    let after_word = |is_end: fn(&str, &str) -> bool| {
        let mut words = spaces().filter(|&at| !text[at..].starts_with(char::is_whitespace));
        words.find(|&at| is_end(section[..at].trim_end(), &text[at..]))
    };
    let end = after("\n\n")
        .max(after("\r\n\r\n"))
        .or_else(|| after_word(ends_sentence))
        .or_else(|| after("\n"))
        .or_else(|| {
            after_word(|before, after| before.ends_with([',', ';', ':']) && after.starts_with(char::is_alphabetic))
        })
        .or_else(|| after_word(|before, after| ends_plainly(before) && after.starts_with(char::is_lowercase)))
        .or_else(|| spaces().next());
    let after_long_word = || {
        let limit = text.char_indices().nth(MAX_CHARS).map_or(text.len(), |(limit, _)| limit);
        text[..limit].find(char::is_whitespace).unwrap_or(limit)
    };
    let end = end.unwrap_or_else(after_long_word);
    &text[..start_of_link(text, end).unwrap_or(end)]
}

/// Where the link begins that `end` is inside of, if any: `[text](target)`, which Kokoro takes for a hint.
fn start_of_link(text: &str, end: usize) -> Option<usize> {
    let link_end = |start: usize| {
        let rest = &text[start..];
        let rest = &rest[..rest.char_indices().nth(MAX_CHARS).map_or(rest.len(), |(limit, _)| limit)];
        let target = rest.find(']')? + 1;
        Some(start + target + rest[target..].strip_prefix('(')?.find(')')? + 2)
    };
    let starts = text[..end].match_indices('[').map(|(start, _)| start);
    starts.filter(|&start| start > 0).find(|&start| link_end(start).is_some_and(|link_end| link_end > end))
}

/// Whether a text surely ends with a sentence, given what follows. After a short word, a full stop may belong to an
/// abbreviation. After a closing quote, the sentence may go on: “Why?” Mary asked.
fn ends_sentence(text: &str, next: &str) -> bool {
    let inner = text.trim_end_matches(['"', '”', '\'', '’', ')', ']']);
    let is_quoted = inner.len() < text.len();
    if is_quoted && (next.starts_with(char::is_lowercase) || !inner.ends_with('.')) {
        return false;
    }
    match inner.strip_suffix('.') {
        Some(before) => before.chars().rev().take(5).filter(|c| c.is_alphabetic()).count() == 5,
        None => inner.ends_with(['!', '?', '…']),
    }
}

/// Whether the last word of a text has nothing but lower-case letters.
fn ends_plainly(text: &str) -> bool {
    text.rsplit(char::is_whitespace).next().is_some_and(|word| !word.is_empty() && word.chars().all(char::is_lowercase))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_text_is_cut_at_the_best_break_and_nothing_is_lost() {
        let words = "word ".repeat(400); // 2,000 characters
        for (text, first) in [
            (format!("{words}\n\n{words}\n{words}"), words.len() + 2),
            (format!("{words}\n{words}"), words.len() + 1),
            (format!("{words}\r\n\r\n{words}\r\n{words}"), words.len() + 4),
            (format!("{words}ended. Dr. X\n{words}"), words.len() + 7),
            (words.repeat(2), 3_000),
            (format!("{}“It ended.” Then {words}", "word ".repeat(300)), 1_516),
            (format!("{}“Ended?” he asked, {words}", "word ".repeat(300)), 1_523),
            (format!("{}It ended. “Stop!” Mary said, {words}", "word ".repeat(300)), 1_510),
            (format!("{words}one, two {}", "555 123 ".repeat(400)), words.len() + 5),
            (format!("{words}one,  two {}", "555  123 ".repeat(400)), words.len() + 6),
            (format!("{words}one  two {}", "555  123 ".repeat(400)), words.len() + 5),
            (format!("{words}one, 2 {}", "555 123 ".repeat(400)), words.len()),
            (format!("{words}and St. Louis {}", "5 km ".repeat(400)), words.len()),
            ("555 ".repeat(1_000), 3_000),
            ("x".repeat(3_001) + " and more", 3_001),
            ("x".repeat(10_001), 10_000),
            ("é".repeat(10_001), 20_000),
        ] {
            assert_eq!(first_section(&text).len(), first);
            let (mut rest, mut sections) = (&text[..], 0);
            while !rest.is_empty() {
                let section = first_section(rest);
                assert!(!section.is_empty() && section.chars().count() <= MAX_CHARS);
                rest = &rest[section.len()..];
                sections += 1;
            }
            assert!(sections >= 2);
        }
        assert_eq!(first_section("short.\n\ntext"), "short.\n\ntext");
        let before = "word ".repeat(598); // 2,990 characters
        assert_eq!(first_section(&format!("{before}[the new york](/nˌu jˈɔɹk/) {words}")), before);
        assert_eq!(first_section(&format!("{before}[the new york] (/nˌu jˈɔɹk/) {words}")).len(), before.len() + 9);
    }
}
