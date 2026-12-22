//! Reads requests `<kind> <number>` (kind: c = cardinal, o = ordinal, y = year, f = cardinal_float), one per
//! line on stdin, and prints one line each: the words, or `!ERR` where the function returns `None`.
//! Run by `engine/tests/fe/test_num2words.py`.
use kitten_oxide::fe::probe::num2words::{cardinal, cardinal_float, ordinal, year};
use std::io::{BufWriter, Write};

fn main() -> std::io::Result<()> {
    let mut out = BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lines() {
        let line = line?;
        let words = match line.split_at_checked(2) {
            None => "!BAD".to_string(),
            Some((kind, number)) => match kind.as_bytes()[0] {
                b'c' => cardinal(number),
                b'o' => ordinal(number),
                b'y' => year(number),
                b'f' => cardinal_float(number),
                _ => None,
            }
            .unwrap_or_else(|| "!ERR".to_string()),
        };
        writeln!(out, "{words}")?;
    }
    out.flush()
}
