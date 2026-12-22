//! Reads a file of requests and prints one result line for each; `engine/tests/fe/test_regex.py` produces
//! the same lines with Python and compares.
//!
//! Strings are hex-encoded UTF-8 (`-` = empty). Requests:
//!
//! - `P <id> <flags> <pattern>`: compile; prints `P <id> OK <groups>` or `P <id> ERR`
//! - `O <id> <op> <arg> <string> [<replacement>]`: run an operation:
//!   `S` search from arg, `M` match at arg, `F` fullmatch, `I` finditer, `T` sub with a template (arg =
//!   count), `C` sub with the function `<group 0>` (arg = count), `X` split (arg = maxsplit)
//! - `B <id> <op> <iterations> <string>`: time an operation; prints `B <ns per call> ..`
//! - `K <iterations> <flags> <pattern>`: time compilation
use kitten_oxide::error::Result;
use kitten_oxide::fe::probe::regex::{Captures, Dialect, Options, Regex, Template};
use kitten_oxide::fe::probe::unicode::decode_utf8;
use std::collections::HashMap;
use std::fmt::Write;
use std::hint::black_box;
use std::time::Instant;

fn decode_hex(field: &str) -> Vec<char> {
    let bytes: Vec<u8> = field
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .filter_map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok())
        .collect();
    decode_utf8(&bytes)
}

fn encode_hex(text: &[char]) -> String {
    if text.is_empty() {
        return "-".to_string();
    }
    text.iter().collect::<String>().bytes().map(|byte| format!("{byte:02x}")).collect()
}

fn parse_options(field: &str) -> Options {
    let bits: u32 = field.parse().unwrap_or(0);
    Options {
        ignore_case: bits & 1 != 0,
        dot_all: bits & 2 != 0,
        multi_line: bits & 4 != 0,
        dialect: if bits & 8 != 0 { Dialect::Regex } else { Dialect::Re },
    }
}

fn compile(flags: &str, pattern: &str) -> Result<Regex> {
    let pattern: String = decode_hex(pattern).into_iter().collect();
    Regex::with_options(&pattern, parse_options(flags))
}

fn format_spans(regex: &Regex, captures: &Captures) -> String {
    (0..=regex.group_count())
        .map(|group| match captures.group_span(group) {
            Some(span) => format!(" {} {}", span.start, span.end),
            None => " -1 -1".to_string(),
        })
        .collect()
}

fn format_match(regex: &Regex, captures: Option<Captures>) -> String {
    captures.map_or("N".to_string(), |captures| format!("Y{}", format_spans(regex, &captures)))
}

fn run(regex: &Regex, op: &str, arg: usize, text: &[char], replacement: &[char]) -> Result<String> {
    let limit = (arg > 0).then_some(arg);
    Ok(match op {
        "S" => format_match(regex, regex.captures_at(text, arg)),
        "M" => format_match(regex, regex.match_at(text, arg)),
        "F" => format_match(regex, regex.full_match(text)),
        "I" => {
            let matches: Vec<String> = regex.captures_iter(text).map(|m| format_spans(regex, &m)).collect();
            matches.iter().fold(format!("I {}", matches.len()), |line, spans| line + ";" + spans)
        }
        "T" => {
            let template = Template::new(regex, &replacement.iter().collect::<String>())?;
            encode_hex(&regex.replace(text, &template, limit).unwrap_or_else(|| text.to_vec()))
        }
        "C" => {
            let bracketed = |m: &Captures| Some(format!("<{}>", m.string(0)).chars().collect::<Vec<_>>());
            encode_hex(&regex.replace_with(text, limit, bracketed).unwrap_or_else(|| text.to_vec()))
        }
        "X" => {
            let pieces = regex.split(text, limit);
            let encode = |piece: &Option<&[char]>| piece.map_or("~".to_string(), encode_hex);
            pieces.iter().fold(format!("X {}", pieces.len()), |line, piece| line + " " + &encode(piece))
        }
        _ => "?".to_string(),
    })
}

fn time(iterations: &str, mut operation: impl FnMut()) -> String {
    let iterations: u32 = iterations.parse().unwrap_or(1).max(1);
    let start = Instant::now();
    (0..iterations).for_each(|_| operation());
    format!("B {:.1} 0", start.elapsed().as_secs_f64() * 1e9 / f64::from(iterations))
}

fn time_operation(regex: &Regex, op: &str, iterations: &str, text: &[char]) -> Result<String> {
    let template = Template::new(regex, r"[\g<0>]")?;
    Ok(time(iterations, || match op {
        "S" => drop(black_box(regex.captures_at(text, 0))),
        "M" => drop(black_box(regex.match_at(text, 0))),
        "I" => drop(black_box(regex.captures_iter(text).count())),
        "T" => drop(black_box(regex.replace(text, &template, None))),
        "X" => drop(black_box(regex.split(text, None))),
        _ => {}
    }))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("usage: regex_probe REQUESTS")?;
    let mut patterns: HashMap<&str, Regex> = HashMap::new();
    let mut out = String::new();
    let requests = std::fs::read_to_string(path)?;
    for line in requests.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let result = match fields[..] {
            ["P", id, flags, pattern] => match compile(flags, pattern) {
                Ok(regex) => {
                    let line = format!("P {id} OK {}", regex.group_count());
                    patterns.insert(id, regex);
                    line
                }
                Err(error) => {
                    eprintln!("compile {id}: {error}");
                    format!("P {id} ERR")
                }
            },
            ["O", id, op, arg, text, ref replacement @ ..] => match patterns.get(id) {
                Some(regex) => {
                    let replacement = decode_hex(replacement.first().unwrap_or(&"-"));
                    run(regex, op, arg.parse()?, &decode_hex(text), &replacement).unwrap_or_else(|_| "EXC".to_string())
                }
                None => "NOPAT".to_string(),
            },
            ["B", id, op, iterations, text] => match patterns.get(id) {
                Some(regex) => time_operation(regex, op, iterations, &decode_hex(text))?,
                None => "NOPAT".to_string(),
            },
            ["K", iterations, flags, pattern] => time(iterations, || drop(black_box(compile(flags, pattern)))),
            _ => continue,
        };
        writeln!(out, "{result}")?;
    }
    print!("{out}");
    Ok(())
}
