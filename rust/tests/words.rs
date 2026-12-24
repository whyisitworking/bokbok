//! When words are heard, for every model there is. Needs the converted models, see `testing.rs`.
use kitten_oxide::{KittenTts, Speech, Utterance, Word};
use std::path::PathBuf;
use std::time::Duration;
use testing::models_with;

#[path = "../src/testing.rs"]
mod testing;

/// The models at hand, of which some speak like KittenTTS and one like Kokoro.
fn models() -> Vec<PathBuf> {
    let find = |name: &str| {
        let folder = models_with(&[&format!("{name}.ktw"), &format!("{name}_en.ktv"), "en_frontend.ktf"])?;
        Some(folder.join(name))
    };
    ["pico", "nano", "mini", "kokoro"].into_iter().filter_map(find).collect()
}

/// Words with the text they stand for.
fn captions<'a>(words: &'a [Word], text: &'a str) -> Vec<(&'a str, &'a str)> {
    words.iter().map(|word| (word.text(), &text[word.source()])).collect()
}

/// The root mean square of the samples between two times.
fn loudness(speech: &Speech, from: Duration, to: Duration) -> f32 {
    let at = |time: Duration| ((time.as_secs_f64() * 24e3).round() as usize).min(speech.samples().len());
    let samples = &speech.samples()[at(from)..at(to)];
    (samples.iter().map(|x| x * x).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

#[test]
fn words_point_to_the_text_they_were_written_as() {
    let text = "Dr. Smith paid $5 today, didn’t he?";
    for model in models() {
        let speech = KittenTts::open(&model).unwrap().synthesize(text).unwrap();
        // Kokoro reads the text as it is, and the others write it out first.
        let expected = if model.ends_with("kokoro") {
            text.split(' ').map(|word| (word, word)).collect()
        } else {
            vec![
                ("Doctor", "Dr."),
                ("Smith", "Smith"),
                ("paid", "paid"),
                ("five", "$5"),
                ("dollars", "$5"),
                ("today,", "today,"),
                ("didn't", "didn’t"),
                ("he?", "he?"),
            ]
        };
        assert_eq!(captions(speech.words(), text), expected, "{model:?}");
    }
}

#[test]
fn kokoro_says_whole_numbers_before_a_unit() {
    for model in models().into_iter().filter(|model| model.ends_with("kokoro")) {
        // Opened anew, because the noise in the voice goes on from one text to the next.
        let speak = |text: &str| KittenTts::open(&model).unwrap().synthesize(text).unwrap();
        let speech = speak("10km");
        assert_eq!(captions(speech.words(), "10km"), [("10km", "10km")]);
        assert!(speech.samples() == speak("ten km").samples());
    }
}

#[test]
fn line_breaks_and_tabs_separate_words() {
    let Some(model) = models().into_iter().next() else { return };
    let mut tts = KittenTts::open(&model).unwrap();
    // "Zyxxwort" and "Kubernetes" are in no lexicon, and the fallback gets both at once.
    for (text, expected) in [
        ("Roses are red\nViolets are blue", "Roses|are|red|Violets|are|blue"),
        ("- milk\n- eggs,\n\tbread", "milk|eggs,|bread"),
        ("It costs $5\nNext line", "It|costs|$5|$5|Next|line"),
        ("Dr. Smith\nMr. Jones\r\n20\tapples", "Dr.|Smith|Mr.|Jones|20|apples"),
        ("the Kubernetes\nZyxxwort\tand me", "the|Kubernetes|Zyxxwort|and|me"),
        ("the Zyxxwort\n-\nKubernetes end", "the|Zyxxwort|Kubernetes|end"),
    ] {
        let speech = tts.synthesize(text).unwrap();
        let written: Vec<&str> = speech.words().iter().map(|word| &text[word.source()]).collect();
        assert_eq!(written.join("|"), expected);
        assert!(speech
            .words()
            .iter()
            .all(|word| !word.text().contains(char::is_whitespace) && word.start() < word.end()));
    }
}

#[test]
fn a_long_run_that_is_broken_up_leaves_its_neighbours_places_alone() {
    let Some(model) = models().into_iter().next() else { return };
    let mut tts = KittenTts::open(&model).unwrap();
    // Without spaces, and with some that only the rules for punctuation take away.
    for run in ["name,".repeat(40), format!("'name'{}", "\n,'name'".repeat(40)), "x".repeat(200)] {
        let text = format!("Read this {run} and sleep.");
        let place = 10..10 + run.len();
        let speech = tts.synthesize(&*text).unwrap();
        let (inside, around): (Vec<&Word>, Vec<&Word>) =
            speech.words().iter().partition(|word| word.source().start < place.end && place.start < word.source().end);
        let around: Vec<&str> = around.into_iter().map(|word| &text[word.source()]).collect();
        assert_eq!(around, ["Read", "this", "and", "sleep."], "{run}");
        assert!(!inside.is_empty(), "{run}");
        assert!(inside.iter().all(|word| place.start <= word.source().start && word.source().end <= place.end));
        assert!(speech.words().is_sorted_by_key(|word| word.source().start), "{run}");
    }
}

#[test]
fn every_model_opens_with_its_voices() {
    for model in models() {
        let voices = match model.file_name().and_then(|name| name.to_str()) {
            Some("pico") => 4,
            Some("nano") => 10,
            Some("mini") => 11,
            _ => 28,
        };
        assert_eq!(KittenTts::open(&model).unwrap().voices().names().count(), voices, "{model:?}");
    }
}

#[test]
fn words_are_heard_when_they_say() {
    // The commas make pauses, so that every word is between silences.
    let text = "Apples, oranges, bananas, melons.";
    for model in models() {
        let speech = KittenTts::open(&model).unwrap().synthesize(text).unwrap();
        let whole = loudness(&speech, Duration::ZERO, speech.duration());
        for word in speech.words() {
            assert!(loudness(&speech, word.start(), word.end()) > 0.5 * whole, "{model:?} {word:?}");
        }
        let first = speech.words()[0].start();
        assert!(loudness(&speech, Duration::ZERO, first.saturating_sub(Duration::from_millis(100))) < 0.05 * whole);
    }
}

#[test]
fn words_of_a_stream_are_those_of_the_whole_in_order() {
    // Long enough for several pieces, beyond the front end's limit, and with pieces that must be split: danny is slow.
    let text =
        "The kitten… looked at the moon, and the moon… looked back. Dr. Smith paid $5 for it in 1999. ".repeat(9);
    for (model, padding) in models().into_iter().zip([10_000, 0, 0, 0]) {
        let text = format!("{text}\n\n{}{text}", " ".repeat(padding));
        let mut tts = KittenTts::builder().threads(4).open(&model).unwrap();
        let mut words: Vec<Word> = Vec::new();
        let utterance = match tts.voices().names().find(|&name| name == "danny") {
            Some(danny) => Utterance::new(&text).voice(danny).speed(0.7),
            None => Utterance::new(&text).speed(4.0),
        };
        for speech in tts.stream(utterance).unwrap() {
            let speech = speech.unwrap();
            let (start, end) = (speech.start(), speech.start() + speech.duration());
            assert!(speech.words().iter().all(|word| start <= word.start() && word.end() <= end), "{model:?}");
            words.extend_from_slice(speech.words());
        }
        for pair in words.windows(2) {
            assert!(pair[0].start() < pair[0].end() && pair[0].end() <= pair[1].start(), "{model:?} {pair:?}");
            assert!(pair[0].source().start <= pair[1].source().start, "{model:?} {pair:?}");
        }
        // Written out, "$5" and "1999." are two words each. Kokoro reads them as they are.
        let count = if model.ends_with("kokoro") { 19 } else { 21 };
        assert_eq!(words.len(), 18 * count, "{model:?}");
        assert!(words.iter().all(|word| !text[word.source()].contains(char::is_whitespace)), "{model:?}");
    }
}
