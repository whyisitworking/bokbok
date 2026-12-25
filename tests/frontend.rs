//! The front end on a few hundred of the texts that `reference/tests/test_frontend.py` checks stage by stage, and on
//! inputs and data files it must refuse.
//!
//! The tests need the converted `en_frontend.ktf`, see `testing.rs`.
use bokbok::fe::{Frontend, Source};
use bokbok::Model;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::path::PathBuf;
use testing::models_with;

#[path = "../src/testing.rs"]
mod testing;

/// The texts with their expected output, picked by `reference/make_fixture.py`.
const GOLDENS: &str = include_str!("data/frontend.txt");
/// The same for Kokoro, and some hints.
const KOKORO_GOLDENS: &str = include_str!("data/frontend_kokoro.txt");
/// What apps get from Kokoro where that is not what its package gives. Our own output, and not Python's: see
/// `kokoro_reads_for_apps_as_recorded`.
const KOKORO_APP_RECORD: &str = include_str!("data/frontend_kokoro_app.txt");

fn data_file() -> Option<PathBuf> {
    Some(models_with(&["en_frontend.ktf"])?.join("en_frontend.ktf"))
}

fn frontend() -> Option<Frontend> {
    Some(Frontend::load(data_file()?).unwrap())
}

#[derive(Default)]
struct Golden<'a> {
    text: &'a str,
    chunks: Vec<&'a str>,
    tokens: Vec<Vec<i32>>,
}

fn goldens(file: &str) -> Vec<Golden<'_>> {
    let mut goldens: Vec<Golden> = Vec::new();
    for line in file.lines().filter(|line| !line.is_empty() && !line.starts_with('#')) {
        let (field, value) = line.split_once(": ").unwrap();
        if field == "text" {
            goldens.push(Golden { text: value, ..Golden::default() });
            continue;
        }
        let golden = goldens.last_mut().unwrap();
        match field {
            "phonemes" => golden.chunks.push(value),
            "tokens" => golden.tokens.push(value.split(' ').map(|id| id.parse().unwrap()).collect()),
            _ => panic!("unknown field {field}"),
        }
    }
    goldens
}

#[test]
fn output_is_the_same_as_in_python() {
    let Some(mut frontend) = frontend() else { return };
    for file in [GOLDENS, KOKORO_GOLDENS] {
        let goldens = goldens(file);
        assert!(goldens.len() > 300);
        for golden in goldens {
            let result = frontend.run(golden.text.as_bytes()).unwrap();
            assert_eq!(result.chunks, golden.chunks, "phonemes of {:?}", golden.text);
            assert_eq!(result.tokens, golden.tokens, "tokens of {:?}", golden.text);
        }
        frontend.read_like_kokoro();
    }
}

/// For apps, Kokoro reads in chunks of up to 350 phonemes instead of 510, and "10km" as "ten" instead of "one zero".
/// No Python does that, so there is nothing to compare with: this only finds changes. The file has the texts for which
/// the output is not that of [`KOKORO_GOLDENS`].
///
/// If a change is meant, `BB_RECORD=1 cargo test --release --test frontend` writes the file again.
#[test]
fn kokoro_reads_for_apps_as_recorded() {
    let Some(models) = models_with(&["en_frontend.ktf", "kokoro.ktw"]) else { return };
    let mut frontend = Frontend::load(models.join("en_frontend.ktf")).unwrap();
    frontend.set_model(&Model::load(models.join("kokoro.ktw")).unwrap());

    let package: HashMap<_, _> = goldens(KOKORO_GOLDENS).into_iter().map(|golden| (golden.text, golden)).collect();
    // Some texts are only in the first file, since Python leaves out the end of their long words.
    let texts = goldens(KOKORO_GOLDENS).into_iter().chain(goldens(GOLDENS)).map(|golden| golden.text);
    let mut seen = HashSet::new();
    let mut record = KOKORO_APP_HEADER.to_string();
    for text in texts.filter(|text| seen.insert(*text)) {
        let result = frontend.run(text.as_bytes()).unwrap();
        let is_same = |golden: &Golden| result.chunks == golden.chunks && result.tokens == golden.tokens;
        if package.get(text).is_some_and(is_same) {
            continue;
        }
        writeln!(record, "\ntext: {text}").unwrap();
        for (phonemes, tokens) in result.chunks.iter().zip(&result.tokens) {
            let tokens: Vec<String> = tokens.iter().map(i32::to_string).collect();
            writeln!(record, "phonemes: {phonemes}\ntokens: {}", tokens.join(" ")).unwrap();
        }
    }
    if std::env::var_os("BB_RECORD").is_some() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/frontend_kokoro_app.txt");
        std::fs::write(file, record).unwrap();
        return;
    }
    // Line by line, to show only where the first difference is.
    for (number, (line, recorded)) in (1..).zip(record.lines().zip(KOKORO_APP_RECORD.lines())) {
        assert_eq!(line, recorded, "line {number} of the record");
    }
    assert_eq!(record.len(), KOKORO_APP_RECORD.len());
}

/// Reading like Kokoro's package differs from reading for apps in both of these texts.
#[test]
fn only_the_last_choice_of_a_model_counts() {
    let Some(models) = models_with(&["en_frontend.ktf", "kokoro.ktw"]) else { return };
    let kokoro = Model::load(models.join("kokoro.ktw")).unwrap();
    let texts = ["A 10km run".to_string(), "and a word ".repeat(60)];
    let read = |choose: &dyn Fn(&mut Frontend)| {
        let mut frontend = Frontend::load(models.join("en_frontend.ktf")).unwrap();
        choose(&mut frontend);
        texts.each_ref().map(|text| frontend.run(text.as_bytes()).unwrap().chunks)
    };
    let (app, package) = (read(&|f| f.set_model(&kokoro)), read(&|f| f.read_like_kokoro()));
    assert!(app[0] != package[0] && app[1] != package[1]);
    let set_model_last = |f: &mut Frontend| {
        f.read_like_kokoro();
        f.set_model(&kokoro);
    };
    let package_last = |f: &mut Frontend| {
        f.set_model(&kokoro);
        f.read_like_kokoro();
    };
    assert_eq!(read(&set_model_last), app);
    assert_eq!(read(&package_last), package);
}

const KOKORO_APP_HEADER: &str = "\
# Texts that Kokoro reads differently in apps than in its Python package, with their phonemes and token ids.
# This is the library's own output, and not Python's. Do not edit: `BB_RECORD=1 cargo test --release --test frontend`
# writes it.
";

#[test]
fn hints_belong_to_their_words() {
    let Some(mut frontend) = frontend() else { return };
    frontend.read_like_kokoro();
    let text = "Say [New York](/nu jɔɹk/) now.\n\nFor $5.";
    let result = frontend.run(text.as_bytes()).unwrap();
    assert_eq!(result.text, "Say New York now.\nFor $5.");
    assert_eq!(result.chunks.len(), 2);
    let words: Vec<&str> = result.words.iter().flatten().map(|word| &text[word.source.clone()]).collect();
    assert_eq!(words, ["Say", "New York", "now.", "For", "$5."]);
    let text = "[The](1) [cat](/kˈæt/) [sat](1) on [é](my cat) cat.";
    let result = frontend.run(text.as_bytes()).unwrap();
    let words: Vec<&str> = result.words.iter().flatten().map(|word| &text[word.source.clone()]).collect();
    assert_eq!(words, ["The", "cat", "sat", "on", "é", "cat."]);
}

#[test]
fn space_around_a_text_for_kokoro_changes_nothing() {
    let Some(mut frontend) = frontend() else { return };
    frontend.read_like_kokoro();
    for text in ["It costs $5", "I paid $20", "Come in"] {
        let expected = frontend.run(text.as_bytes()).unwrap().chunks;
        for after in ["\r\n", "\t", " ", " \n\n"] {
            assert_eq!(
                frontend.run(format!("\n {text}{after}").as_bytes()).unwrap().chunks,
                expected,
                "{text}{after:?}"
            );
        }
    }
}

/// Links and codes come in any length. Taking the cube of it, this would run for hours.
#[test]
fn long_words_do_not_keep_kokoro_busy() {
    let Some(mut frontend) = frontend() else { return };
    frontend.read_like_kokoro();
    for part in ["x1", "ab-", "a/", "aB3xK9-_", "a."] {
        assert!(!frontend.run(part.repeat(4_000 / part.len()).as_bytes()).unwrap().chunks.is_empty());
    }
}

/// In a debug build this also checks that every phoneme belongs to a word.
#[test]
fn words_are_in_order_whatever_separates_them() {
    let Some(mut frontend) = frontend() else { return };
    for file in [GOLDENS, KOKORO_GOLDENS] {
        words_are_in_order(&mut frontend, &goldens(file));
        frontend.read_like_kokoro();
    }
}

fn words_are_in_order(frontend: &mut Frontend, goldens: &[Golden]) {
    for (i, few) in goldens.chunks(3).enumerate() {
        let texts: Vec<&str> = few.iter().map(|golden| golden.text).collect();
        let text = texts.join(["\n", "\t", " \n", "\n\n"][i % 4]);
        let result = frontend.run(text.as_bytes()).unwrap();
        let mut last = 0;
        for (words, tokens) in result.words.iter().zip(&result.tokens) {
            let mut token = 1;
            for word in words {
                assert!(token <= word.tokens.start && word.tokens.start < word.tokens.end, "{word:?} in {text:?}");
                assert!(last <= word.source.start && text.get(word.source.clone()).is_some(), "{word:?} in {text:?}");
                (token, last) = (word.tokens.end, word.source.start);
            }
            assert!(token < tokens.len());
        }
    }
}

#[test]
fn unknown_words_are_reported_with_their_source() {
    let Some(mut frontend) = frontend() else { return };
    let result = frontend.run("Saumya Kory's 漢".as_bytes()).unwrap();
    let sources: Vec<(&str, String)> =
        result.fallback.iter().map(|word| (word.word.as_str(), word.source.to_string())).collect();
    // from the last word to the first
    assert_eq!(sources, [("Kory's", Source::CmuDict.to_string()), ("Saumya", Source::Bart.to_string())]);
    assert_eq!(result.skipped, ["漢"]);
}

#[test]
fn any_bytes_are_text() {
    let Some(mut frontend) = frontend() else { return };
    for nothing_to_say in [&b""[..], b" \t\r\n", b"\x01\x02"] {
        assert!(frontend.run(nothing_to_say).unwrap().tokens.is_empty(), "{nothing_to_say:?}");
    }
    let expected = frontend.run("one \u{FFFD} two".as_bytes()).unwrap();
    assert_eq!(frontend.run(b"one \xFF two").unwrap(), expected);
}

#[test]
fn text_has_a_longest_length_in_characters() {
    let Some(mut frontend) = frontend() else { return };
    for word in ["word ", "wörd "] {
        let longest = word.repeat(2000);
        assert!(frontend.run(longest.as_bytes()).is_ok());
        assert!(frontend.run((longest + ".").as_bytes()).is_err());
    }
}

/// Writes a data file that is damaged in some way, and tries to load it.
fn loads(name: &str, bytes: &[u8]) -> bool {
    // The process id keeps concurrent test runs apart.
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{}-{name}", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let result = Frontend::load(&path);
    std::fs::remove_file(&path).unwrap();
    result.is_ok()
}

#[test]
fn truncated_files_are_errors() {
    let Some(path) = data_file() else { return };
    let whole = std::fs::read(path).unwrap();
    for len in [0, 3, 16, 1000, whole.len() / 2, whole.len() / 10 * 9] {
        assert!(!loads("truncated.ktf", &whole[..len]), "{len} bytes");
    }
}

#[test]
fn damaged_records_are_errors() {
    let Some(path) = data_file() else { return };
    let whole = std::fs::read(path).unwrap();
    assert!(loads("whole.ktf", &whole));
    let damages: [(&str, &[u8]); 7] = [
        // string tables: the magic, the number of entries, the first offset
        ("lex.gold", b"STB2"),
        ("lex.cmu", b"STB1\xFF\xFF\xFF\xFF"),
        ("vocab", b"STB1\x02\x00\x00\x00\xFF\xFF\xFF\x7F"),
        // patterns with an open group, and nested without end
        ("spacy.prefix_search", b"(("),
        ("spacy.infix_finditer", &[b'('; 1000]),
        ("tagger.labels", b"\n\n"),
        ("bart.max_len", &[0; 4]),
    ];
    for (record, bytes) in damages {
        let mut damaged = whole.clone();
        let start = record_offset(&whole, record);
        damaged[start..][..bytes.len()].copy_from_slice(bytes);
        assert!(!loads("damaged.ktf", &damaged), "{record}");
    }
}

/// Where the contents of a record start; `bokbok::weights` describes the file format.
fn record_offset(file: &[u8], name: &str) -> usize {
    let entries = file[16..].as_chunks::<128>().0;
    let entry = entries.iter().find(|entry| entry.starts_with(name.as_bytes()) && entry[name.len()] == 0).unwrap();
    u64::from_le_bytes(entry[104..112].try_into().unwrap()) as usize
}
