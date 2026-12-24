//! The simple API against the parts it is made of. Needs the converted models, see `testing.rs`.
use kitten_oxide::fe::Frontend;
use kitten_oxide::{audio, Chunk, Error, KittenTts, Model, Precision, Speech, Synthesizer, Utterance, Voices, SPEEDS};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use testing::models_with;

#[path = "../src/testing.rs"]
mod testing;

fn models() -> Option<PathBuf> {
    models_with(&["pico.ktw", "pico_en.ktv", "en_frontend.ktf"])
}

/// Three pieces long.
fn story() -> String {
    "The kitten looked at the moon, and the moon looked back. Dr. Smith paid $5 for it in 1999. ".repeat(9)
}

/// What KittenTTS' Python does, from the parts: pieces, each after a pause, trimmed and faded.
fn from_parts(models: &std::path::Path, text: &str, voice: &str, speed: f32) -> Vec<Vec<f32>> {
    let voice = Voices::load(models.join("pico_en.ktv")).unwrap().voice(voice).unwrap();
    let mut synthesizer = Synthesizer::new(Arc::new(Model::load(models.join("pico.ktw")).unwrap()), 2).unwrap();
    let result = Frontend::load(models.join("en_frontend.ktf")).unwrap().run(text.as_bytes()).unwrap();
    let speak = |(i, tokens): (usize, &Vec<i32>)| {
        let style = voice.style(tokens.len());
        let mut spoken = synthesizer.synthesize(Chunk { tokens, style }, speed).unwrap();
        let playable = audio::postprocess(&mut spoken.samples, &spoken.durations, i == 0);
        let mut samples = vec![0.0; if i == 0 { 0 } else { 3600 }];
        samples.extend_from_slice(&spoken.samples[playable]);
        samples
    };
    result.tokens.iter().enumerate().map(speak).collect()
}

#[test]
fn speaks_exactly_what_the_parts_do() {
    let Some(models) = models() else { return };
    let text = story();
    let expected = from_parts(&models, &text, "otis", 1.2);
    assert!(expected.len() >= 3);
    // Two threads speak piece by piece; six overlap the pieces.
    for threads in [2, 6] {
        let utterance = Utterance::new(&text).voice("Otis").speed(1.2);
        let open = || KittenTts::builder().threads(threads).open(models.join("pico")).unwrap();
        let mut tts = open();
        let mut start = Duration::ZERO;
        let mut pieces = Vec::new();
        for speech in tts.stream(utterance.clone()).unwrap() {
            let speech = speech.unwrap();
            assert!(speech.start().abs_diff(start) < Duration::from_micros(1));
            start += speech.duration();
            pieces.push(speech.into_samples());
        }
        assert!(pieces == expected, "{threads} threads");
        assert!(open().synthesize(utterance).unwrap().samples() == expected.concat(), "{threads} threads, whole");
    }
}

#[test]
fn a_stream_can_be_dropped_and_the_engine_used_again() {
    let Some(models) = models() else { return };
    for threads in [2, 6] {
        let mut tts = KittenTts::builder().threads(threads).open(models.join("pico")).unwrap();
        assert!(tts.stream(story()).unwrap().next().unwrap().is_ok());
        assert!(!tts.synthesize("Hello.").unwrap().samples().is_empty());
    }
}

#[test]
fn every_listed_voice_can_be_used_and_the_first_is_the_default() {
    let Some(models) = models() else { return };
    let mut tts = KittenTts::open(models.join("pico")).unwrap();
    let voices = tts.voices().clone();
    for voice in voices.names() {
        assert!(!tts.synthesize(Utterance::new("Hi.").voice(voice)).unwrap().samples().is_empty());
    }
    let first = voices.names().next().unwrap();
    let speak = |utterance: Utterance| KittenTts::open(models.join("pico")).unwrap().synthesize(utterance).unwrap();
    assert!(speak("Hi.".into()) == speak(Utterance::new("Hi.").voice(first)));
}

#[test]
fn a_clone_speaks_like_the_original_at_the_same_time() {
    let Some(models) = models() else { return };
    let mut tts = KittenTts::builder().precision(Precision::Fastest).seed(7).open(models.join("pico")).unwrap();
    let mut other = tts.try_clone().unwrap();
    assert_eq!(other.precision(), tts.precision());
    let theirs = std::thread::spawn(move || other.synthesize("Two at once.").unwrap());
    assert!(tts.synthesize("Two at once.").unwrap() == theirs.join().unwrap());
}

#[test]
fn a_mix_of_voices_is_a_voice_of_its_own() {
    let Some(models) = models() else { return };
    let speak = |voice: &str| {
        let mut tts = KittenTts::open(models.join("pico")).unwrap();
        tts.synthesize(Utterance::new("Who is speaking now?").voice(voice)).unwrap().samples().to_vec()
    };
    let mix = speak("otis+eleanor");
    assert_eq!(mix, speak("Eleanor:20 + Otis:20"));
    let others = [speak("otis"), speak("eleanor"), speak("otis:70+eleanor:30")];
    assert!(others.iter().all(|other| *other != mix));
    assert_eq!(others[0], speak("otis:3"));
}

#[test]
fn mistakes_are_told_apart_before_anything_is_spoken() {
    let Some(models) = models() else { return };
    let mut tts = KittenTts::open(models.join("pico")).unwrap();
    assert!(
        matches!(tts.stream(Utterance::new("Hi.").voice("ottis")), Err(Error::UnknownVoice(name)) if name == "ottis")
    );
    assert!(tts.stream(Utterance::new("Hi.").voice("otis:0+eleanor:1")).is_err());
    for speed in [0.0, 0.69, 4.1, f32::NAN, f32::INFINITY] {
        assert!(matches!(tts.stream(Utterance::new("Hi.").speed(speed)), Err(Error::InvalidSpeed(_))));
    }
    match KittenTts::open(models.join("tiger")) {
        Err(Error::File { path, .. }) => assert!(path.ends_with("tiger_en.ktv"), "{path:?}"),
        other => panic!("{other:?}"),
    }
    let [weights, voices, language] = ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"].map(|name| models.join(name));
    match KittenTts::builder().open_files(&language, &voices, &language) {
        Err(Error::InvalidFile { path, .. }) => assert_eq!(path, language),
        other => panic!("{other:?}"),
    }
    assert!(matches!(KittenTts::builder().open_files(&weights, &weights, &language), Err(Error::InvalidFile { .. })));
}

#[test]
fn nothing_to_say_is_silence() {
    let Some(models) = models() else { return };
    let mut tts = KittenTts::open(models.join("pico")).unwrap();
    for text in ["", "  \n"] {
        assert!(tts.synthesize(text).unwrap().samples().is_empty());
        assert!(tts.stream(text).unwrap().next().is_none());
    }
}

/// Pauses take far longer to speak than letters, so these run into the limit of 30 s a piece.
#[test]
fn text_full_of_pauses_is_spoken_to_the_end() {
    let Some(models) = models() else { return };
    let hesitant = "Well... I... um... I don't know... maybe... ".repeat(12);
    let (dots, commas) = ("... ".repeat(120), ",".repeat(400));
    for (model, voice) in [("pico", "otis"), ("nano", "danny"), ("nano", "eleanor")] {
        let model = models.join(model);
        if !model.with_extension("ktw").exists() {
            continue;
        }
        let mut splits = 0;
        // Six threads also meet the limit in the prosody worked out ahead.
        for (threads, speed, text) in
            [(2, 0.7, &hesitant), (6, 0.7, &hesitant), (6, 1.0, &dots), (2, 0.7, &dots), (2, 0.7, &commas)]
        {
            let mut tts = KittenTts::builder().threads(threads).open(&model).unwrap();
            let text = format!("Hello there, this comes first. {text} And this is the rest of it.");
            let utterance = Utterance::new(&text).voice(voice).speed(speed);
            let mut pieces = 0;
            for speech in tts.stream(utterance).unwrap() {
                let speech = speech.unwrap();
                assert!(speech.duration() <= Duration::from_millis(30_150));
                assert!(speech.samples().iter().all(|x| (-1.0..=1.0).contains(x)), "{model:?} {voice} {speed}");
                pieces += 1;
            }
            let mut frontend = Frontend::load(models.join("en_frontend.ktf")).unwrap();
            splits += pieces - frontend.run(text.as_bytes()).unwrap().tokens.len();
        }
        assert!(splits > 0 || voice != "danny", "nothing was too long: the test needs slower text");
    }
}

/// Memory grows with a piece, and mini and Kokoro need a lot of it. These are slow voices: with most others, the pieces
/// stay just below the limit.
#[test]
fn slow_speech_comes_in_more_pieces_cut_after_sentences() {
    let Some(models) = models() else { return };
    let sentence = "The keeper climbed the narrow stairs with a can of oil and a clean cloth in his hand. ";
    let text = sentence.repeat(8);
    for (model, voice) in [("nano", "danny"), ("mini", "danny"), ("kokoro", "bm_lewis")] {
        let mut tts = KittenTts::builder().threads(4).open(models.join(model)).unwrap();
        let mut speak = |speed| -> Vec<_> {
            let utterance = Utterance::new(&text).voice(voice).speed(speed);
            tts.stream(utterance).unwrap().map(Result::unwrap).collect()
        };
        let (normal, slow) = (speak(1.0), speak(*SPEEDS.start()));
        assert!(slow.len() > normal.len(), "{model}: {} pieces", slow.len());
        let mut end = Duration::ZERO;
        for speech in &slow {
            assert!(speech.duration() <= Duration::from_millis(30_150), "{model}: {speech:?}");
            assert_eq!(speech.words().last().unwrap().text(), "hand.", "{model}");
            for word in speech.words() {
                assert!(end <= word.start() && word.start() < word.end(), "{model}: {word:?}");
                end = word.end();
            }
        }
        let words = |pieces: &[Speech]| -> Vec<_> {
            pieces.iter().flat_map(Speech::words).map(|word| (word.text().to_owned(), word.source())).collect()
        };
        assert_eq!(words(&normal), words(&slow), "{model}");
    }
}

/// Without a sentence to end, the cut is within one: Kokoro's long silence is shortened there, and the times follow.
#[test]
fn slow_speech_cut_within_a_sentence_goes_on_soon() {
    let Some(models) = models() else { return };
    let text = "the keeper climbed the narrow stairs with a can of oil and a clean cloth in his hand and ".repeat(8);
    for (model, voice) in [("nano", "danny"), ("kokoro", "bm_lewis")] {
        // Six threads also work out the prosody ahead, which then turns out too long.
        let [few, many] = [2, 6].map(|threads| -> Vec<Speech> {
            let mut tts = KittenTts::builder().threads(threads).open(models.join(model)).unwrap();
            let pieces = tts.stream(Utterance::new(&text).voice(voice).speed(*SPEEDS.start())).unwrap();
            pieces.map(Result::unwrap).collect()
        });
        assert!(few == many, "{model}");
        let words: Vec<_> = few.iter().flat_map(Speech::words).collect();
        let spoken: Vec<_> = words.iter().map(|word| word.text()).collect();
        assert_eq!(spoken, text.split_whitespace().collect::<Vec<_>>(), "{model}");
        // The front end cuts too, at 350 phonemes, and leaves the silence as it is.
        let silence = |samples: &mut dyn Iterator<Item = &f32>| samples.take_while(|x| x.abs() <= 0.003).count();
        let joins = few
            .windows(2)
            .map(|pair| silence(&mut pair[0].samples().iter().rev()) + silence(&mut pair[1].samples().iter()));
        let short = joins.filter(|&samples| samples <= 24_000 * 31 / 100).count();
        let mut tts = KittenTts::builder().open(models.join(model)).unwrap();
        let chunks = tts.stream(&text[..]).unwrap().count();
        assert!(few.len() > chunks, "{model}: {} pieces", few.len());
        assert!(model != "kokoro" || short == few.len() - chunks, "{short} short pauses, {} pieces", few.len());
    }
}

#[test]
fn text_beyond_the_front_ends_limit_is_spoken_in_sections() {
    let Some(models) = models() else { return };
    let mut tts = KittenTts::builder().threads(8).open(models.join("pico")).unwrap();
    let text = format!("Hello there.\n\n{}", " ".repeat(10_000)) + "Goodbye.";
    let pieces: Vec<_> = tts.stream(text).unwrap().map(Result::unwrap).collect();
    assert_eq!(pieces.len(), 2);
}

/// Of such a file, the header still tells what the network looks like, but the numbers are gone.
#[test]
fn a_damaged_model_is_an_error_and_not_silence() {
    let Some(models) = models() else { return };
    let mut file = std::fs::read(models.join("pico.ktw")).unwrap();
    let half = file.len() / 2;
    file[half..].fill(0);
    let damaged = std::env::temp_dir().join(format!("damaged-{}.ktw", std::process::id()));
    std::fs::write(&damaged, file).unwrap();
    let tts = KittenTts::builder().open_files(&damaged, models.join("pico_en.ktv"), models.join("en_frontend.ktf"));
    let result = tts.and_then(|mut tts| tts.synthesize("Hello there."));
    std::fs::remove_file(&damaged).unwrap();
    match result {
        Err(Error::InvalidFile { path, reason, .. }) => {
            assert_eq!(path, damaged);
            assert!(reason.contains("no valid sound"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
}
