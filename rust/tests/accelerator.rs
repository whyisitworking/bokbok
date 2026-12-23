//! Speech with the GPU against speech without, through the public API.
//!
//! Whether or not there is a GPU, asking for one must never break anything, so most of this runs everywhere. Set
//! `KT_REQUIRE_GPU` to make a missing one an error, and `KT_MODELS` if the models are not in `engine/models`.
use kitten_oxide::fe::Frontend;
use kitten_oxide::{Accelerator, Audio, Chunk, KittenTts, Model, Precision, Synthesizer, Utterance, Voices};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

fn gpu_required() -> bool {
    std::env::var_os("KT_REQUIRE_GPU").is_some()
}

fn models() -> Option<PathBuf> {
    let default = || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/models");
    let models = std::env::var_os("KT_MODELS").map_or_else(default, PathBuf::from);
    let found = ["pico.ktw", "nano.ktw", "pico_en.ktv", "nano_en.ktv", "en_frontend.ktf"];
    let found = found.iter().all(|file| models.join(file).exists());
    if !found {
        assert!(!gpu_required(), "no models in {}", models.display());
        eprintln!("skipped: no models in {}", models.display());
    }
    found.then_some(models)
}

fn open(name: &str, threads: usize, accelerator: Accelerator) -> Option<KittenTts> {
    let tts = KittenTts::builder().threads(threads).accelerator(accelerator).open(models()?.join(name)).unwrap();
    if accelerator == Accelerator::Gpu {
        assert_on_gpu(tts.accelerator());
    }
    Some(tts)
}

/// Fails if there is a GPU to use and it is not in use. To be called at the end of every test: the CPU takes over
/// quietly from a GPU that fails, and compares very well with itself.
fn assert_on_gpu(in_use: Accelerator) {
    static EXPECTED: OnceLock<Accelerator> = OnceLock::new();
    let expected = *EXPECTED.get_or_init(|| {
        let Some(models) = models() else { return Accelerator::Cpu };
        let tts = KittenTts::builder().accelerator(Accelerator::Gpu).open(models.join("pico")).unwrap();
        assert!(!gpu_required() || tts.accelerator() == Accelerator::Gpu, "no GPU");
        tts.accelerator()
    });
    assert_eq!(in_use, expected, "the GPU failed");
}

/// In dB.
fn signal_to_noise(expected: &[f32], found: &[f32]) -> f64 {
    assert_eq!(expected.len(), found.len(), "the GPU must not change the timing");
    let power = |values: &mut dyn Iterator<Item = f64>| values.map(|x| x * x).sum::<f64>();
    let signal = power(&mut expected.iter().map(|&x| x.into()));
    let noise = power(&mut expected.iter().zip(found).map(|(&x, &y)| f64::from(x) - f64::from(y)));
    10.0 * (signal / noise.max(f64::MIN_POSITIVE)).log10()
}

/// The least that the GPU may agree with the CPU, in dB. Far below what anyone could hear.
const MIN_RATIO: f64 = 33.0;

const TEXTS: [&str; 9] = [
    "I.",
    "Hello from the GPU.",
    "Wait... what? No! Yes -- 3.14, $5.20 and 10% of 1,000,000.",
    "Dr. Smith's kitten, Zyxwv, purrs at 7:45 p.m. on 12/23/2026.",
    "UPPER lower MiXeD, naïve café, “quotes” (and brackets).",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "Well... I... um... maybe... no... yes... so... then...",
    "The quick brown fox jumps over the lazy dog, and the dog, who is not as lazy as they say, jumps back.",
    "Line one\nline two\r\n\r\nA new paragraph\twith a tab.",
];

#[test]
fn sounds_like_the_cpu_for_every_text_voice_and_speed() {
    for name in ["pico", "nano"] {
        let (Some(mut cpu), Some(mut gpu)) = (open(name, 4, Accelerator::Cpu), open(name, 4, Accelerator::Gpu)) else {
            return;
        };
        let voices: Vec<String> = cpu.voices().names().map(String::from).collect();
        let speeds = [1.0, 0.5, 4.0, 1.7];
        for i in 0..TEXTS.len().max(voices.len()) {
            let (text, voice) = (TEXTS[i % TEXTS.len()], &voices[i % voices.len()]);
            let utterance = Utterance::new(text).voice(voice).speed(speeds[i % speeds.len()]);
            let expected = cpu.synthesize(utterance.clone()).unwrap();
            let found = gpu.synthesize(utterance).unwrap();
            let ratio = signal_to_noise(expected.samples(), found.samples());
            assert!(ratio > MIN_RATIO, "{name}, {voice}, {text:?}: {ratio:.1} dB");
        }
        assert_on_gpu(gpu.accelerator());
    }
}

#[test]
fn nothing_to_say_stays_nothing() {
    let Some(mut gpu) = open("pico", 2, Accelerator::Gpu) else { return };
    for text in ["", " ", "\n\n\t", "\u{200b}"] {
        let speech = gpu.synthesize(text).unwrap();
        assert!(speech.samples().len() < 24_000, "{text:?}");
    }
    assert!(gpu.synthesize(Utterance::new("Hi.").voice("nobody")).is_err());
    assert!(gpu.synthesize(Utterance::new("Hi.").speed(f32::NAN)).is_err());
    assert!(!gpu.synthesize("Hi.").unwrap().samples().is_empty());
    assert_on_gpu(gpu.accelerator());
}

fn long_text() -> String {
    TEXTS[1..].join(" ").repeat(6)
}

#[test]
fn long_text_is_the_same_whole_in_pieces_and_with_any_number_of_threads() {
    let Some(mut gpu) = open("pico", 2, Accelerator::Gpu) else { return };
    let text = long_text();
    let expected = gpu.synthesize(&*text).unwrap();
    for threads in [1, 3, 8] {
        let mut gpu = open("pico", threads, Accelerator::Gpu).unwrap();
        let pieces: Vec<_> = gpu.stream(&*text).unwrap().map(|speech| speech.unwrap().into_samples()).collect();
        assert!(pieces.len() > 3 && pieces.concat() == expected.samples(), "{threads} threads");
        assert_on_gpu(gpu.accelerator());
    }
    let mut cpu = open("pico", 4, Accelerator::Cpu).unwrap();
    assert!(signal_to_noise(cpu.synthesize(&*text).unwrap().samples(), expected.samples()) > MIN_RATIO);
    assert_on_gpu(gpu.accelerator());
}

#[test]
fn an_abandoned_stream_leaves_no_trace() {
    let Some(models) = models() else { return };
    let text = "Other words entirely, but many of them. ".repeat(30);
    // In the fastest precision, nano's text model is on the GPU too.
    for (name, precision) in [("pico", Precision::Exact), ("nano", Precision::Fastest)] {
        let builder = KittenTts::builder().threads(2).precision(precision).accelerator(Accelerator::Gpu);
        let open = || builder.clone().open(models.join(name)).unwrap();
        let after =
            "Hello again, and this time it is one sentence that is so long, with so many more words than it needs, \
                     that the graphics processor takes care of the text as well as of the sound.";
        // Every synthesis moves the noise on by one, however it is made.
        let mut whole = open();
        let expected: Vec<_> = (0..4).map(|_| whole.synthesize(after).unwrap()).collect();
        for (pieces, expected) in expected.iter().enumerate() {
            let mut gpu = open();
            assert_eq!(gpu.stream(&*text).unwrap().take(pieces).count(), pieces);
            assert!(gpu.synthesize(after).unwrap() == *expected, "{name}, after {pieces} pieces");
            assert_on_gpu(gpu.accelerator());
        }
    }
}

#[test]
fn clones_use_the_gpu_too_and_all_can_speak_at_once() {
    let Some(mut first) = open("pico", 1, Accelerator::Gpu) else { return };
    let mut engines: Vec<_> = (0..3).map(|_| first.try_clone().unwrap()).collect();
    let expected = first.synthesize("All together now, one, two, three.").unwrap();
    std::thread::scope(|scope| {
        for tts in &mut engines {
            let expected = &expected;
            scope.spawn(move || {
                assert!(tts.synthesize("All together now, one, two, three.").unwrap() == *expected);
                assert_on_gpu(tts.accelerator());
            });
        }
    });
}

struct Parts {
    model: Arc<Model>,
    voices: Voices,
    tokens: Vec<Vec<i32>>,
}

impl Parts {
    fn load() -> Option<Self> {
        let models = models()?;
        let text = long_text();
        Some(Self {
            model: Arc::new(Model::load(models.join("nano.ktw")).unwrap()),
            voices: Voices::load(models.join("nano_en.ktv")).unwrap(),
            tokens: Frontend::load(models.join("en_frontend.ktf")).unwrap().run(text.as_bytes()).unwrap().tokens,
        })
    }

    fn chunks(&self) -> Vec<Chunk<'_>> {
        let voice = self.voices.names().next().unwrap();
        let chunk = |tokens| Chunk { tokens, style: self.voices.style(voice, <[i32]>::len(tokens)).unwrap() };
        self.tokens.iter().map(|tokens| chunk(tokens)).collect()
    }
}

#[test]
fn batches_equal_single_chunks_in_every_mode() {
    let Some(parts) = Parts::load() else { return };
    // With some in between around the length from which the GPU does the text too.
    let mut chunks = parts.chunks()[..4].to_vec();
    let words = [50, 83, 54, 156, 31, 16].repeat(17);
    let cut = |len: usize| [&[0], &words[..len - 2], &[0]].concat();
    let (below, above) = (cut(99), cut(100));
    chunks.insert(2, Chunk { tokens: &below, ..chunks[0] });
    chunks.insert(3, Chunk { tokens: &above, ..chunks[0] });
    let chunks = &chunks[..];
    for precision in [Precision::Exact, Precision::HalfVocoder, Precision::Fastest] {
        for overlap in [None, Some(false), Some(true)] {
            // A new one each time: what the GPU did before must not matter.
            let open = || {
                let mut synthesizer = Synthesizer::new(Arc::clone(&parts.model), 4).unwrap();
                synthesizer.set_precision(precision);
                let _ = synthesizer.set_accelerator(Accelerator::Gpu);
                if let Some(overlap) = overlap {
                    synthesizer.set_overlap(overlap);
                }
                synthesizer.set_seed(9);
                synthesizer
            };
            let mut synthesizer = open();
            let single: Vec<Audio> = chunks.iter().map(|&chunk| synthesizer.synthesize(chunk, 1.0).unwrap()).collect();
            let mut synthesizer = open();
            let mut batch = Vec::new();
            let collect = |_, audio| {
                batch.push(audio);
                true
            };
            assert_eq!(synthesizer.synthesize_batch(chunks, 1.0, collect).unwrap(), chunks.len());
            assert!(batch == single, "{precision:?}, overlap {overlap:?}");
            assert_on_gpu(synthesizer.accelerator());
        }
    }
}

#[test]
fn switching_back_and_forth_changes_nothing_else() {
    let Some(parts) = Parts::load() else { return };
    let chunk = parts.chunks()[0];
    let mut synthesizer = Synthesizer::new(Arc::clone(&parts.model), 3).unwrap();
    let mut speak = |accelerator| {
        let _ = synthesizer.set_accelerator(accelerator);
        synthesizer.set_seed(1);
        let spoken = synthesizer.synthesize(chunk, 1.0).unwrap();
        if accelerator == Accelerator::Gpu {
            assert_on_gpu(synthesizer.accelerator());
        }
        synthesizer.trim();
        spoken
    };
    let (cpu, gpu) = (speak(Accelerator::Cpu), speak(Accelerator::Gpu));
    for _ in 0..3 {
        assert!(speak(Accelerator::Cpu) == cpu);
        assert!(speak(Accelerator::Gpu) == gpu);
    }
    assert_eq!(cpu.durations, gpu.durations);
}

#[test]
fn a_text_that_is_too_long_fails_and_the_next_one_works() {
    let Some(parts) = Parts::load() else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&parts.model), 4).unwrap();
    synthesizer.set_precision(Precision::Fastest);
    let _ = synthesizer.set_accelerator(Accelerator::Gpu);
    let longest = *parts.chunks().iter().max_by_key(|chunk| chunk.tokens.len()).unwrap();
    assert!(matches!(synthesizer.synthesize(longest, 0.1), Err(kitten_oxide::Error::TooLong)));
    // Third in line, a bad chunk is found out while the second is on the GPU.
    for bad in [&[][..], &[0, 9999, 0]] {
        let good = parts.chunks()[0];
        let chunks = [good, good, Chunk { tokens: bad, ..good }, good];
        let mut spoken = Vec::new();
        synthesizer.set_seed(4);
        let result = synthesizer.synthesize_batch(&chunks, 1.0, |_, audio| {
            spoken.push(audio);
            true
        });
        assert!(result.is_err() && spoken.len() == 2, "{} spoken", spoken.len());
        assert_on_gpu(synthesizer.accelerator());
        synthesizer.set_seed(4);
        assert!(synthesizer.synthesize(good, 1.0).unwrap() == spoken[0]);
        assert!(synthesizer.synthesize(good, 1.0).unwrap() == spoken[1]);
    }
    synthesizer.synthesize(longest, 1.0).unwrap();
    assert_on_gpu(synthesizer.accelerator());
}

#[test]
fn the_fastest_precision_keeps_the_timing_to_a_frame() {
    let Some(models) = models() else { return };
    for name in ["pico", "nano"] {
        let model = Arc::new(Model::load(models.join(name).with_extension("ktw")).unwrap());
        let voices = Voices::load(models.join(format!("{name}_en.ktv"))).unwrap();
        let voice = voices.names().next().unwrap();
        let mut exact = Synthesizer::new(Arc::clone(&model), 4).unwrap();
        let mut fastest = Synthesizer::new(model, 4).unwrap();
        fastest.set_precision(Precision::Fastest);
        let _ = fastest.set_accelerator(Accelerator::Gpu);
        let mut frontend = Frontend::load(models.join("en_frontend.ktf")).unwrap();
        for text in TEXTS.iter().copied().chain([&*long_text()]) {
            for tokens in frontend.run(text.as_bytes()).unwrap().tokens {
                let chunk = Chunk { tokens: &tokens, style: voices.style(voice, tokens.len()).unwrap() };
                let expected = exact.synthesize(chunk, 1.0).unwrap().durations;
                let found = fastest.synthesize(chunk, 1.0).unwrap().durations;
                assert_eq!(expected.len(), found.len());
                let off = expected.iter().zip(&found).map(|(a, b)| a.abs_diff(*b)).max();
                assert!(off <= Some(1), "{name}, {text:?}: {off:?} frames");
            }
        }
        assert_on_gpu(fastest.accelerator());
    }
}

#[test]
fn the_fastest_precision_sounds_the_same_in_pieces_and_with_any_number_of_threads() {
    let Some(models) = models() else { return };
    let text = long_text();
    let open = |threads| {
        let builder = KittenTts::builder().threads(threads).precision(Precision::Fastest);
        builder.accelerator(Accelerator::Gpu).open(models.join("pico")).unwrap()
    };
    let mut first = open(2);
    let expected = first.synthesize(&*text).unwrap();
    for threads in [1, 3, 8] {
        let mut gpu = open(threads);
        let pieces: Vec<_> = gpu.stream(&*text).unwrap().map(|speech| speech.unwrap().into_samples()).collect();
        assert!(pieces.concat() == expected.samples(), "{threads} threads");
        assert_on_gpu(gpu.accelerator());
    }
    let mut clone = first.try_clone().unwrap();
    assert!(clone.synthesize(&*text).unwrap() == expected);
    assert_on_gpu(clone.accelerator());
}
