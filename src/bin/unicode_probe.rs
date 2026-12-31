//! Reads NUL-separated UTF-8 strings on stdin and writes, for each, the NUL-separated results of lower,
//! upper, nfkc and nfkd, and a line of flags. Run by `reference/tests/check_unicode.py`.
use bokbok::fe::probe::unicode::{self, all};
use std::io::Write;

mod probe_support;

fn flags(s: &str) -> String {
    let flags = [
        ('a', all(s, unicode::is_alpha)),
        ('d', all(s, unicode::is_digit)),
        ('D', all(s, unicode::is_decimal)),
        ('s', all(s, unicode::is_space)),
        ('n', all(s, unicode::is_alnum)),
        ('U', all(s, unicode::is_upper)),
    ];
    flags.iter().map(|&(letter, is_set)| if is_set { letter } else { '-' }).collect()
}

fn main() -> std::io::Result<()> {
    let mut out = Vec::new();
    for bytes in probe_support::read_nul_separated()? {
        let chars = unicode::decode_utf8(&bytes);
        let s: String = chars.iter().collect();
        let results = [
            unicode::lower(&s),
            unicode::upper(&s),
            unicode::nfkc(chars.iter().copied()).into_iter().collect(),
            unicode::nfkd(chars).into_iter().collect(),
            flags(&s),
        ];
        for result in results {
            out.extend_from_slice(result.as_bytes());
            out.push(0);
        }
    }
    std::io::stdout().write_all(&out)
}
