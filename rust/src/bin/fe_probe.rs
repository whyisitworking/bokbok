//! `fe_probe <en_frontend.ktf> [--stages] [--corrected]`: reads NUL-separated texts on stdin and prints one JSON
//! object per line. With `--stages` it holds every stage that `engine/tests/fe/test_frontend.py` compares with the
//! Python reference. It reads like that reference, or like the library with `--corrected`. Timings go to stderr.
use kitten_oxide::error::Result;
use kitten_oxide::fe::probe::unicode::{decode_utf8, trim_start};
use kitten_oxide::fe::probe::{G2p, Tagger, Tokenizer, TtsNorm};
use kitten_oxide::fe::{FallbackWord, FeResult, Frontend};
use kitten_oxide::weights::Weights;
use std::fmt::Write as _;
use std::io::Write as _;
use std::time::{Duration, Instant};

mod probe_support;

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out += "\\\"",
            '\\' => out += "\\\\",
            '\n' => out += "\\n",
            '\r' => out += "\\r",
            '\t' => out += "\\t",
            '\0'..='\x1F' => out += &format!("\\u{:04x}", u32::from(c)),
            _ => out.push(c),
        }
    }
    out + "\""
}

fn json_array(items: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", items.into_iter().collect::<Vec<_>>().join(", "))
}

/// The parts of the pipeline, to look at what happens in between.
struct Stages {
    norm: TtsNorm,
    tokenizer: Tokenizer,
    tagger: Tagger,
    g2p: G2p,
}

impl Stages {
    fn load(path: &str, is_corrected: bool) -> Result<Self> {
        let weights = Weights::open(path)?;
        Ok(Stages {
            norm: if is_corrected { TtsNorm::new()? } else { TtsNorm::original()? },
            tokenizer: Tokenizer::load(&weights)?,
            tagger: Tagger::load(&weights)?,
            g2p: G2p::load(&weights)?,
        })
    }

    /// The JSON fields of the stages, with a trailing comma.
    fn run(&mut self, text: &[char]) -> String {
        let normalized = self.norm.normalize(text);
        let tokens = self.tokenizer.tokenize(trim_start(&normalized));
        let features = self.tagger.features(&tokens);
        let tags = self.tagger.tag(&tokens);
        let rows = tokens.iter().zip(tags).zip(features).map(|((token, tag), features)| {
            let strings = [token.text.as_str(), if token.space_after { " " } else { "" }, tag].map(json_string);
            json_array(strings.into_iter().chain(features.iter().map(|id| format!("\"{id}\""))))
        });
        format!(
            "\"norm\": {}, \"sp\": {}, \"misaki\": {}, ",
            json_string(&normalized.iter().collect::<String>()),
            json_array(rows),
            json_string(&self.g2p.pronounce(&normalized).phonemes)
        )
    }
}

fn result_fields(result: &FeResult) -> String {
    let strings = |list: &[String]| json_array(list.iter().map(|s| json_string(s)));
    let fallback = result.fallback.iter().map(|FallbackWord { word, phonemes, source }| {
        json_array([json_string(word), json_string(phonemes), json_string(&source.to_string())])
    });
    let tokens = result.tokens.iter().map(|chunk| json_array(chunk.iter().map(i32::to_string)));
    format!(
        "\"phonemes\": {}, \"fallback\": {}, \"skipped\": {}, \"dropped\": {}, \"chunks\": {}, \"tokens\": {}",
        json_string(&result.phonemes),
        json_array(fallback),
        strings(&result.skipped),
        strings(&result.dropped),
        strings(&result.chunks),
        json_array(tokens)
    )
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().ok_or("usage: fe_probe file.ktf [--stages] [--corrected] < texts")?;
    let start = Instant::now();
    let mut frontend = Frontend::load(path)?;
    eprintln!("load {:.1} ms", milliseconds(start.elapsed()));
    let has = |option: &str| args[1..].iter().any(|arg| arg == option);
    let is_corrected = has("--corrected");
    if !is_corrected {
        frontend.read_like_the_original()?;
    }
    let mut stages = if has("--stages") { Some(Stages::load(path, is_corrected)?) } else { None };
    let mut out = String::new();
    let mut total = Duration::ZERO;
    for text in probe_support::read_nul_separated()? {
        out.push('{');
        if let Some(stages) = &mut stages {
            out += &stages.run(&decode_utf8(&text));
        }
        let start = Instant::now();
        let result = frontend.run(&text);
        total += start.elapsed();
        out += &match result {
            Ok(result) => result_fields(&result),
            Err(error) => format!("\"error\": {}", json_string(&error.to_string())),
        };
        writeln!(out, "}}")?;
    }
    std::io::stdout().write_all(out.as_bytes())?;
    eprintln!("front end total {:.1} ms", milliseconds(total));
    // Linux and Android: peak resident memory
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        status.lines().filter(|line| line.starts_with("VmHWM")).for_each(|line| eprintln!("{line}"));
    }
    Ok(())
}
