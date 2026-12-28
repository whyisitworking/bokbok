//! Chatterbox Nano as an app uses it. Needs the files that `reference/chatterbox` makes.
#![cfg(all(feature = "chatterbox", feature = "probes"))]
use bokbok::{ChatterboxMethod, ChatterboxTts, Speech};
use std::time::Duration;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/chatterbox_nano");

fn open() -> ChatterboxTts {
    ChatterboxTts::open(MODEL).unwrap().threads(4).unwrap()
}

fn speak(tts: &mut ChatterboxTts, text: &str) -> Vec<Speech> {
    tts.stream(text, None).unwrap().collect::<Result<_, _>>().unwrap()
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn speaks_with_words() {
    let text = "Hello there. It costs $5.";
    let speech = speak(&mut open(), text);
    let duration: Duration = speech.iter().map(Speech::duration).sum();
    assert!((1.0..5.0).contains(&duration.as_secs_f64()), "{duration:?}");
    let words: Vec<_> = speech.iter().flat_map(Speech::words).collect();
    let captions: Vec<_> = words.iter().map(|word| (word.text(), &text[word.source()])).collect();
    assert_eq!(captions, ["Hello", "there.", "It", "costs", "$5."].map(|word| (word, word)));
    for pair in words.windows(2) {
        assert!(pair[0].start() < pair[1].start() && pair[0].end() <= pair[1].start(), "{pair:?}");
    }
    assert!(words.iter().all(|word| word.start() < word.end() && word.end() <= duration), "{words:?}");
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn the_same_seed_gives_the_same_sound() {
    let mut tts = open();
    let first = speak(&mut tts, "Good morning.");
    assert!(first == speak(&mut tts, "Good morning."));
    tts.seed(1);
    assert!(first != speak(&mut tts, "Good morning."));
    tts.seed(0);
    assert!(first == speak(&mut tts, "Good morning."));
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn odd_texts_do_not_fail() {
    let mut tts = open();
    let long = "a".repeat(300);
    for text in ["", " ", "…", "🙂", "[laugh]", &long] {
        let speech = speak(&mut tts, text);
        let samples: Vec<_> = speech.iter().flat_map(Speech::samples).collect();
        assert!(!samples.is_empty() && samples.iter().all(|x| x.is_finite() && x.abs() <= 1.0), "{text:?}");
        assert!(speech.iter().flat_map(Speech::words).all(|word| text.get(word.source()).is_some()), "{text:?}");
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn an_unknown_voice_is_an_error() {
    let mut tts = open();
    let error = tts.stream("Hello.", Some("nobody")).err().unwrap().to_string();
    assert!(error.contains("nobody"), "{error}");
    assert!(tts.prepare("nobody").is_err());
    speak(&mut tts, "Hello.");
}

#[test]
fn a_missing_file_is_named() {
    let error = ChatterboxTts::open("nowhere/nano").err().unwrap().to_string();
    assert!(error.contains("nano.ktw"), "{error}");
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn all_methods_speak() {
    let text = "How are you today?";
    let sounds = [ChatterboxMethod::Fast, ChatterboxMethod::Balanced, ChatterboxMethod::Original].map(|method| {
        let speech = speak(&mut open().method(method), text);
        speech.into_iter().flat_map(Speech::into_samples).collect::<Vec<_>>()
    });
    // They say the same, but do not sound the same to the last digit.
    assert!(sounds.iter().all(|sound| sound.len() == sounds[0].len()));
    assert!(sounds[0] != sounds[1] && sounds[1] != sounds[2]);
    let loudness = sounds.map(|sound| (sound.iter().map(|x| x * x).sum::<f32>() / sound.len() as f32).sqrt());
    assert!(loudness.iter().all(|one| (0.7..1.4).contains(&(one / loudness[2]))), "{loudness:?}");
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn dropping_a_stream_early_leaves_the_engine_usable() {
    let mut tts = open();
    let expected = speak(&mut tts, "Good morning.");
    let long = "The first sentence is here to be heard by all. ".repeat(12);
    let mut stream = tts.stream(&long, None).unwrap();
    stream.next().unwrap().unwrap();
    stream.next().unwrap().unwrap();
    drop(stream);
    assert!(expected == speak(&mut tts, "Good morning."));
}
