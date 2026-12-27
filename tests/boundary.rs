//! Chatterbox Nano and the other models share the numeric parts of the library, and otherwise do not know each other.
use std::path::{Path, PathBuf};

const MODELS: [&str; 6] = ["model", "fe", "voices", "synthesizer", "tts", "capi"];

/// What `lib.rs` offers of these under a shorter path.
const TYPES: [&str; 14] = [
    "Model",
    "MAX_FRAMES",
    "SAMPLES_PER_FRAME",
    "STYLE_LEN",
    "Audio",
    "Chunk",
    "Precision",
    "Synthesizer",
    "BokbokTts",
    "Builder",
    "Stream",
    "Utterance",
    "Voice",
    "Voices",
];

/// The names that come first in what follows `crate::` or `super::`: one, or those of a group in braces.
fn first_names(rest: &str) -> Vec<&str> {
    let name = |s| str::split(s, |c: char| !c.is_alphanumeric() && c != '_').next().unwrap_or_default();
    let Some(group) = rest.strip_prefix('{') else { return vec![name(rest)] };
    let (mut depth, mut names) = (0, vec![name(group)]);
    for (at, c) in group.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => break,
            '}' => depth -= 1,
            ',' if depth == 0 => names.push(name(&group[at + 1..])),
            _ => {}
        }
    }
    names
}

/// The forbidden names that the code reaches through the root of the crate or a parent module.
fn reached<'a>(code: &str, forbidden: &[&'a str]) -> Vec<&'a str> {
    let code: String =
        code.lines().flat_map(|line| line.split("//").next().unwrap_or_default().split_whitespace()).collect();
    let paths = ["crate::", "super::"].into_iter().flat_map(|root| code.match_indices(root));
    let names: Vec<_> = paths.flat_map(|(at, root)| first_names(&code[at + root.len()..])).collect();
    forbidden.iter().copied().filter(|name| names.contains(name)).collect()
}

fn sources(place: &Path) -> Vec<PathBuf> {
    if place.is_file() {
        return vec![place.to_owned()];
    }
    let entries = std::fs::read_dir(place).unwrap_or_else(|e| panic!("{}: {e}", place.display()));
    let all = entries.flat_map(|entry| sources(&entry.unwrap().path()));
    all.filter(|file| file.extension().is_some_and(|extension| extension == "rs")).collect()
}

#[track_caller]
fn assert_apart(place: &str, forbidden: &[&str]) {
    for file in sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(place)) {
        let found = reached(&std::fs::read_to_string(&file).unwrap(), forbidden);
        assert!(found.is_empty(), "{} uses {found:?}", file.display());
    }
}

#[test]
fn every_way_to_name_a_module_is_found() {
    let ways = [
        "let x = crate::fe::run();",
        "use super::fe;",
        "use super::super::fe::Piece;",
        "use crate::{error::{Error, Result}, fe::Piece};",
        "use crate::{\n    fe, // the front end\n    pool,\n};",
    ];
    ways.iter().for_each(|way| assert_eq!(reached(way, &["fe"]), ["fe"], "{way}"));
    let others = ["// crate::fe", "use crate::fever;", "use crate::{error::{fe, Error}, pool};", "let fe = 1;"];
    others.iter().for_each(|other| assert!(reached(other, &["fe"]).is_empty(), "{other}"));
}

#[test]
fn the_engines_do_not_know_each_other() {
    assert_apart("chatterbox", &[&MODELS[..], &TYPES].concat());
    for place in ["model", "fe", "tts", "accel", "capi", "synthesizer.rs", "voices.rs"] {
        assert_apart(place, &["chatterbox"]);
    }
}

#[test]
fn shared_parts_do_not_know_the_models() {
    for file in ["runtime.rs", "spectral.rs", "speech.rs", "unicode.rs", "kernels"] {
        assert_apart(file, &[&MODELS[..], &TYPES, &["chatterbox"]].concat());
    }
}
