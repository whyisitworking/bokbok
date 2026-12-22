//! What must hold for any model and text. Closeness to the PyTorch original is checked by
//! `engine/tests/test_engine.py`, which needs its reference outputs.
//!
//! The tests need the converted model files in `engine/models`, and pass vacuously without them.
use kitten_oxide::error::Result;
use kitten_oxide::{Audio, Chunk, Model, Precision, Synthesizer, Voices, SAMPLES_PER_FRAME};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

/// "Hello world."
const HELLO: [i32; 16] = [0, 50, 83, 54, 156, 31, 16, 65, 156, 87, 123, 54, 46, 4, 10, 0];
/// "Hello."
const SHORT: [i32; 9] = [0, 50, 83, 54, 156, 31, 4, 10, 0];

struct Files {
    model: Arc<Model>,
    voices: Voices,
}

static FILES: LazyLock<Option<Files>> = LazyLock::new(|| {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/models");
    let path = |name: &str| models.join(name).to_str().map(String::from);
    let (model, voices) = (path("pico.ktw")?, path("pico_en.ktv")?);
    if !std::fs::exists(&model).ok()? {
        eprintln!("skipped: no {model}");
        return None;
    }
    Some(Files { model: Arc::new(Model::load(&model).unwrap()), voices: Voices::load(&voices).unwrap() })
});

impl Files {
    fn synthesizer(&self, threads: usize) -> Synthesizer {
        Synthesizer::new(Arc::clone(&self.model), threads).unwrap()
    }

    fn chunk<'a>(&'a self, tokens: &'a [i32]) -> Chunk<'a> {
        let voice = self.voices.names().next().unwrap();
        Chunk { tokens, style: self.voices.style(voice, tokens.len()).unwrap() }
    }
}

#[test]
fn audio_length_follows_from_the_durations() {
    let Some(files) = &*FILES else { return };
    let Audio { samples, durations } = files.synthesizer(2).synthesize(files.chunk(&HELLO), 1.0).unwrap();
    assert_eq!(durations.len(), HELLO.len());
    assert!(durations.iter().all(|&frames| frames >= 1));
    assert_eq!(samples.len(), SAMPLES_PER_FRAME * durations.iter().sum::<i32>() as usize);
    let loudest = samples.iter().fold(0.0, |peak: f32, x| peak.max(x.abs()));
    assert!((0.05..2.0).contains(&loudest), "loudest sample {loudest}");
}

#[test]
fn every_precision_works_and_ignores_the_thread_count() {
    let Some(files) = &*FILES else { return };
    for precision in [Precision::Exact, Precision::HalfVocoder, Precision::Fastest] {
        let speak = |threads| {
            let mut synthesizer = files.synthesizer(threads);
            synthesizer.set_precision(precision);
            // On Apple devices this holds only with KT_ACCELERATE=0; everything runs exact otherwise.
            if std::env::var("KT_ACCELERATE").as_deref() == Ok("0") && cfg!(target_vendor = "apple") {
                assert_eq!(synthesizer.precision(), precision, "needs an M2 or later");
            }
            synthesizer.synthesize(files.chunk(&HELLO), 1.0).unwrap()
        };
        assert!(speak(1) == speak(3), "{precision:?} depends on the number of threads");
    }
}

#[test]
fn a_seed_determines_the_audio() {
    let Some(files) = &*FILES else { return };
    let mut synthesizer = files.synthesizer(2);
    let mut speak = |seed| {
        synthesizer.set_seed(seed);
        synthesizer.synthesize(files.chunk(&SHORT), 1.0).unwrap()
    };
    let first = speak(1);
    assert!(first == speak(1));
    assert!(first != speak(2));
}

#[test]
fn a_batch_equals_its_chunks_one_by_one() {
    let Some(files) = &*FILES else { return };
    let chunks = [&HELLO[..], &SHORT, &HELLO, &SHORT].map(|tokens| files.chunk(tokens));
    // Six threads are enough for the chunks to overlap.
    let mut synthesizer = files.synthesizer(6);
    let expected: Result<Vec<_>> = chunks.iter().map(|&chunk| synthesizer.synthesize(chunk, 1.0)).collect();
    synthesizer.set_seed(0);
    let mut delivered = Vec::new();
    let count = synthesizer.synthesize_batch(&chunks, 1.0, |i, audio| {
        assert_eq!(i, delivered.len());
        delivered.push(audio);
        true
    });
    assert_eq!(count.unwrap(), 4);
    assert!(delivered == expected.unwrap());

    let count = synthesizer.synthesize_batch(&chunks, 1.0, |i, _| i < 1);
    assert_eq!(count.unwrap(), 2, "stops when told to");
}

#[test]
fn stopping_a_batch_hides_what_comes_after() {
    let Some(files) = &*FILES else { return };
    let good = files.chunk(&SHORT);
    let bad = Chunk { tokens: &[0, 9999, 0], ..good };
    for threads in [2, 6] {
        let count = files.synthesizer(threads).synthesize_batch(&[good, bad], 1.0, |_, _| false);
        assert_eq!(count.unwrap(), 1, "{threads} threads");
    }
}

#[test]
fn a_bad_chunk_is_an_error_and_leaves_the_synthesizer_usable() {
    let Some(files) = &*FILES else { return };
    let mut synthesizer = files.synthesizer(6);
    let good = files.chunk(&SHORT);
    let before = synthesizer.synthesize(good, 1.0).unwrap();
    for (tokens, speed) in
        [(&[0][..], 1.0), (&[0, 9999, 0], 1.0), (&[0, -1, 0], 1.0), (&HELLO, 0.0), (&HELLO, f32::NAN)]
    {
        let bad = Chunk { tokens, ..good };
        assert!(synthesizer.synthesize(bad, speed).is_err());
        assert!(synthesizer.synthesize_batch(&[good, bad, good], speed, |_, _| true).is_err());
    }
    synthesizer.set_seed(0);
    assert!(synthesizer.synthesize(good, 1.0).unwrap() == before);
}
