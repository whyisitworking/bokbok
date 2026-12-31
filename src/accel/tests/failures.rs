//! A pretend accelerator that fails on cue.
use super::*;
use crate::accel::self_test::{sound, SELF_TEST_TOKENS};
use crate::{Audio, Chunk, Precision, Synthesizer};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Failure {
    Start,
    Finish,
    StartText,
    FinishText,
}

impl Failure {
    fn message(self) -> &'static str {
        match self {
            Self::Start | Self::StartText => "failed to start",
            Self::Finish | Self::FinishText => "failed to finish",
        }
    }
}

/// Computes on the CPU, and fails at the given call, counted from 0. Takes texts of ten tokens and more.
struct Pretend {
    model: Arc<Model>,
    failure: Failure,
    at: usize,
    starts: Arc<AtomicUsize>,
    result: Option<Tensor>,
    has_text: bool,
    text_starts: Arc<AtomicUsize>,
    text: Option<Tensor>,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl Pretend {
    fn failing(model: &Arc<Model>, failure: Failure, at: usize) -> Self {
        Self {
            model: Arc::clone(model),
            failure,
            at,
            starts: Arc::default(),
            result: None,
            has_text: false,
            text_starts: Arc::default(),
            text: None,
            log: Arc::default(),
        }
    }

    fn log(&self, what: &'static str) {
        self.log.lock().unwrap().push(what);
    }
}

impl Backend for Pretend {
    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()> {
        self.log("sound");
        let call = self.starts.fetch_add(1, Ordering::Relaxed);
        crate::check!(self.failure != Failure::Start || call != self.at, "failed to start");
        let copy =
            |x: &Tensor| Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |c, row| row.copy_from_slice(x.row(c)));
        let inputs = CoreInputs::new(rt, inputs.decoder.copy(rt), copy(&inputs.excitation));
        self.result = Some(core.run(rt, inputs, style));
        Ok(())
    }

    fn finish(&mut self, _rt: &mut Runtime) -> Result<Tensor> {
        self.log("sound done");
        let call = self.starts.load(Ordering::Relaxed) - 1;
        crate::check!(self.failure != Failure::Finish || call != self.at, "failed to finish");
        self.result.take().ok_or_else(|| Error::new("not started"))
    }

    fn text(&mut self) -> Option<&mut dyn TextBackend> {
        Some(self)
    }

    fn working_bytes(&self) -> usize {
        1 << 40
    }

    fn trim(&mut self) {
        self.result = None;
    }
}

impl TextBackend for Pretend {
    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        self.has_text = bert.is_some();
        Ok(())
    }

    fn takes_text(&self, tokens: usize) -> bool {
        self.has_text && tokens >= 10
    }

    fn start_text(&mut self, rt: &mut Runtime, x: &Tensor) -> Result<()> {
        assert!(self.has_text);
        self.log("text");
        // The self-test comes first, and is not counted.
        if x.len() != SELF_TEST_TOKENS {
            let call = self.text_starts.fetch_add(1, Ordering::Relaxed);
            crate::check!(self.failure != Failure::StartText || call != self.at, "failed to start");
        }
        let x = Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |c, row| row.copy_from_slice(x.row(c)));
        self.text = Some(self.model.text_model().layers(rt, x));
        Ok(())
    }

    fn finish_text(&mut self, _rt: &mut Runtime) -> Result<Tensor> {
        self.log("text done");
        let call = self.text_starts.load(Ordering::Relaxed);
        crate::check!(self.failure != Failure::FinishText || call != self.at + 1, "failed to finish");
        self.text.take().ok_or_else(|| Error::new("not started"))
    }
}

const TEXTS: [&[i32]; 4] = [
    &[0, 50, 83, 54, 156, 31, 16, 65, 156, 87, 123, 54, 46, 4, 10, 0],
    &[0, 50, 83, 54, 156, 31, 4, 10, 0],
    &[0, 65, 156, 87, 123, 54, 46, 4, 10, 0],
    &[0, 0],
];
const VOICE: [f32; STYLE_LEN] = [0.05; STYLE_LEN];

fn chunks() -> Vec<Chunk<'static>> {
    TEXTS.iter().map(|tokens| Chunk { tokens, style: &VOICE }).collect()
}

fn batch(synthesizer: &mut Synthesizer, chunks: &[Chunk]) -> (Result<usize>, Vec<Audio>) {
    let mut spoken = Vec::new();
    synthesizer.set_seed(3);
    let delivered = synthesizer.synthesize_batch(chunks, 1.0, |i, audio| {
        assert_eq!(i, spoken.len(), "in order");
        spoken.push(audio);
        true
    });
    (delivered, spoken)
}

#[test]
fn the_cpu_takes_over_wherever_an_accelerator_fails() {
    let Some(model) = model("pico.ktw") else { return };
    for threads in [1, 2, 6] {
        let mut synthesizer = Synthesizer::new(Arc::clone(&model), threads).unwrap();
        let (_, expected) = batch(&mut synthesizer, &chunks());
        for failure in [Failure::Start, Failure::Finish] {
            // The last of these never comes.
            for at in 0..=TEXTS.len() {
                let starts = Arc::new(AtomicUsize::new(0));
                let pretend = Pretend { starts: Arc::clone(&starts), ..Pretend::failing(&model, failure, at) };
                synthesizer.set_backend(Box::new(pretend));
                let (delivered, spoken) = batch(&mut synthesizer, &chunks());
                let label = format!("{failure:?} {at}, {threads} threads");
                assert_eq!(delivered.unwrap(), TEXTS.len(), "{label}");
                assert!(spoken == expected, "{label}: the audio must not change");
                let failed = at < TEXTS.len();
                let left = if failed { Accelerator::Cpu } else { Accelerator::Gpu };
                assert_eq!(synthesizer.accelerator(), left, "{label}");
                assert_eq!(synthesizer.offload().failure(), failed.then_some(failure.message()), "{label}");
                assert_eq!(starts.load(Ordering::Relaxed), TEXTS.len().min(at + 1), "{label}: not tried again");
            }
        }
    }
}

#[test]
fn without_a_fallback_the_failure_is_an_error() {
    let Some(model) = model("pico.ktw") else { return };
    for threads in [1, 6] {
        let mut synthesizer = Synthesizer::new(Arc::clone(&model), threads).unwrap();
        synthesizer.set_precision(Precision::Fastest);
        for failure in [Failure::Start, Failure::Finish, Failure::StartText, Failure::FinishText] {
            for at in 0..2 {
                let label = format!("{failure:?} {at}, {threads} threads");
                synthesizer.set_backend(Box::new(Pretend::failing(&model, failure, at)));
                synthesizer.set_cpu_fallback(false);
                let (delivered, spoken) = batch(&mut synthesizer, &chunks());
                let error = delivered.unwrap_err();
                assert!(matches!(&error, Error::Accelerator(why) if why == failure.message()), "{label}: {error}");
                assert!(spoken.len() <= at + 1, "{label}: {} spoken", spoken.len());
                let again = synthesizer.synthesize(chunks()[0], 1.0);
                assert!(matches!(again, Err(Error::Accelerator(_))), "{label}: still an error");
                // The app decides what comes next.
                synthesizer.set_accelerator(Accelerator::Cpu).unwrap();
                assert_eq!(batch(&mut synthesizer, &chunks()).0.unwrap(), TEXTS.len(), "{label}");
            }
        }
    }
}

fn pretend(model: &Arc<Model>) -> Box<Pretend> {
    Box::new(Pretend::failing(model, Failure::Start, usize::MAX))
}

#[test]
fn a_bad_chunk_ends_a_batch_after_the_good_ones() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    for bad in 0..TEXTS.len() {
        synthesizer.set_backend(pretend(&model));
        let mut chunks = chunks();
        chunks[bad].tokens = &[0, 9999, 0];
        let (delivered, spoken) = batch(&mut synthesizer, &chunks);
        assert!(delivered.is_err() && spoken.len() == bad, "bad chunk {bad}: {} spoken", spoken.len());
        assert_eq!(synthesizer.accelerator(), Accelerator::Gpu, "the text was wrong, not the accelerator");
        let (delivered, _) = batch(&mut synthesizer, &self::chunks());
        assert_eq!(delivered.unwrap(), TEXTS.len(), "usable again");
    }
}

#[test]
fn a_batch_stops_when_told_to_whatever_comes_next() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    synthesizer.set_backend(pretend(&model));
    let mut chunks = chunks();
    chunks[2].tokens = &[];
    for last in 0..2 {
        assert_eq!(synthesizer.synthesize_batch(&chunks, 1.0, |i, _| i < last).unwrap(), last + 1);
    }
    assert_eq!(synthesizer.synthesize_batch(&[], 1.0, |_, _| true).unwrap(), 0);
}

#[test]
fn overlap_can_be_turned_off() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 1).unwrap();
    synthesizer.set_backend(pretend(&model));
    let (_, staggered) = batch(&mut synthesizer, &chunks());
    synthesizer.set_overlap(false);
    assert!(!synthesizer.overlaps());
    assert!(batch(&mut synthesizer, &chunks()).1 == staggered);
}

#[test]
fn accelerator_memory_counts_and_trimming_reaches_it() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    synthesizer.set_backend(pretend(&model));
    synthesizer.synthesize(chunks()[0], 1.0).unwrap();
    assert!(synthesizer.peak_bytes() > 1 << 40);
    synthesizer.trim();
    synthesizer.synthesize(chunks()[0], 1.0).unwrap();
    synthesizer.set_accelerator(Accelerator::Cpu).unwrap();
    synthesizer.synthesize(chunks()[0], 1.0).unwrap();
    assert!(synthesizer.peak_bytes() < 1 << 40);
}

#[test]
fn the_first_sound_does_not_wait_for_the_second_chunk() {
    let Some(model) = model("pico.ktw") else { return };
    // How many chunks' prosody was begun by the time each chunk was delivered.
    let begun_at_delivery = |synthesizer: &mut Synthesizer| {
        let begun = Arc::new(Mutex::new(0));
        let counter = Arc::clone(&begun);
        synthesizer.set_observer(Some(Box::new(move |stage: &str, _: &[f32], _: &[usize]| {
            *counter.lock().unwrap() += usize::from(stage == "bert");
        })));
        let mut seen = Vec::new();
        synthesizer
            .synthesize_batch(&chunks(), 1.0, |_, _| {
                seen.push(*begun.lock().unwrap());
                true
            })
            .unwrap();
        seen
    };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    synthesizer.set_backend(pretend(&model));
    assert_eq!(begun_at_delivery(&mut synthesizer), [1, 3, 4, 4]);
    // The accelerator fails at the second chunk, which then should not wait either.
    synthesizer.set_backend(Box::new(Pretend::failing(&model, Failure::Start, 1)));
    assert_eq!(begun_at_delivery(&mut synthesizer), [1, 2, 3, 4]);
}

/// The tokens in [`TEXTS`] that are long enough for [`Pretend`].
const LONG_ENOUGH: usize = 2;

#[test]
fn the_cpu_takes_over_wherever_the_text_model_fails() {
    let Some(model) = model("pico.ktw") else { return };
    for threads in [1, 2, 6] {
        let mut synthesizer = Synthesizer::new(Arc::clone(&model), threads).unwrap();
        synthesizer.set_precision(Precision::Fastest);
        let (_, on_cpu) = batch(&mut synthesizer, &chunks());
        synthesizer.set_backend(pretend(&model));
        let (_, accelerated) = batch(&mut synthesizer, &chunks());
        for failure in [Failure::StartText, Failure::FinishText] {
            // The last of these never comes.
            for at in 0..=LONG_ENOUGH {
                let text_starts = Arc::new(AtomicUsize::new(0));
                let failing =
                    Pretend { text_starts: Arc::clone(&text_starts), ..Pretend::failing(&model, failure, at) };
                synthesizer.set_backend(Box::new(failing));
                let (delivered, spoken) = batch(&mut synthesizer, &chunks());
                let label = format!("{failure:?} {at}, {threads} threads");
                assert_eq!(delivered.unwrap(), TEXTS.len(), "{label}");
                // In int8 the CPU's result is a little different.
                let mut possible = spoken.iter().zip(on_cpu.iter().zip(&accelerated));
                assert!(possible.all(|(audio, (a, b))| audio == a || audio == b), "{label}");
                let failed = at < LONG_ENOUGH;
                let left = if failed { Accelerator::Cpu } else { Accelerator::Gpu };
                assert_eq!(synthesizer.accelerator(), left, "{label}");
                assert_eq!(synthesizer.offload().failure(), failed.then_some(failure.message()), "{label}");
                let expected = LONG_ENOUGH.min(at + 1);
                assert_eq!(text_starts.load(Ordering::Relaxed), expected, "{label}: not tried again");
            }
        }
    }
}

#[test]
fn a_chunks_text_model_runs_before_the_previous_chunks_sound() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    synthesizer.set_precision(Precision::Fastest);
    let log = Arc::default();
    synthesizer.set_backend(Box::new(Pretend { log: Arc::clone(&log), ..*pretend(&model) }));
    log.lock().unwrap().clear();
    let chunks = [chunks()[0]; 4];
    batch(&mut synthesizer, &chunks).0.unwrap();
    let (text, sound) = (["text", "text done"], ["sound", "sound done"]);
    let staggered = ["text", "sound", "text done", "sound done"];
    // The first sound waits for nothing else, so the second chunk has to do its own text.
    assert_eq!(*log.lock().unwrap(), [&text[..], &sound, &text, &staggered, &staggered, &sound].concat());

    // One by one, and too short a text, which stays on the CPU.
    log.lock().unwrap().clear();
    synthesizer.synthesize(chunks[0], 1.0).unwrap();
    synthesizer.synthesize(self::chunks()[1], 1.0).unwrap();
    assert_eq!(*log.lock().unwrap(), [text, sound, sound].concat());
}

#[test]
fn a_text_started_ahead_that_is_not_wanted_after_all_does_no_harm() {
    /// Takes on texts, but no sound.
    struct Mute(Box<Pretend>);

    impl Backend for Mute {
        fn fits(&self, _: &CoreInputs) -> bool {
            false
        }

        fn start(&mut self, _: &mut Runtime, _: &VocoderCore, _: &CoreInputs, _: &[f32]) -> Result<()> {
            unreachable!("nothing fits")
        }

        fn finish(&mut self, _: &mut Runtime) -> Result<Tensor> {
            unreachable!("nothing was started")
        }

        fn text(&mut self) -> Option<&mut dyn TextBackend> {
            Some(self)
        }

        fn working_bytes(&self) -> usize {
            0
        }

        fn trim(&mut self) {}
    }

    impl TextBackend for Mute {
        fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
            self.0.set_text(bert)
        }

        fn takes_text(&self, tokens: usize) -> bool {
            self.0.takes_text(tokens)
        }

        fn start_text(&mut self, rt: &mut Runtime, x: &Tensor) -> Result<()> {
            self.0.start_text(rt, x)
        }

        fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor> {
            self.0.finish_text(rt)
        }
    }

    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    synthesizer.set_precision(Precision::Fastest);
    synthesizer.set_backend(pretend(&model));
    let chunks = chunks();
    let (_, expected) = batch(&mut synthesizer, &chunks);
    let text_starts = Arc::new(AtomicUsize::new(0));
    let inner = Pretend { text_starts: Arc::clone(&text_starts), ..*pretend(&model) };
    synthesizer.set_backend(Box::new(Mute(Box::new(inner))));
    let (delivered, spoken) = batch(&mut synthesizer, &chunks);
    assert_eq!(delivered.unwrap(), TEXTS.len());
    assert_eq!(synthesizer.accelerator(), Accelerator::Gpu);
    assert_eq!(text_starts.load(Ordering::Relaxed), LONG_ENOUGH + 1, "one was started ahead, and then again");
    let durations = |spoken: &[Audio]| spoken.iter().map(|audio| audio.durations.clone()).collect::<Vec<_>>();
    assert_eq!(durations(&spoken), durations(&expected));
}

#[test]
fn only_the_fastest_precision_moves_the_text_model() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 1).unwrap();
    let log = Arc::default();
    let uses_text = |synthesizer: &mut Synthesizer| {
        let log: &Arc<Mutex<Vec<&str>>> = &log;
        log.lock().unwrap().clear();
        synthesizer.synthesize(chunks()[0], 1.0).unwrap();
        log.lock().unwrap().contains(&"text")
    };
    synthesizer.set_backend(Box::new(Pretend { log: Arc::clone(&log), ..*pretend(&model) }));
    assert!(!uses_text(&mut synthesizer), "exact by default");
    for (precision, expected) in [
        (Precision::Fastest, true),
        (Precision::Fastest, true),
        (Precision::HalfVocoder, false),
        (Precision::Fastest, true),
        (Precision::Exact, false),
    ] {
        synthesizer.set_precision(precision);
        assert_eq!(uses_text(&mut synthesizer), expected, "{precision:?}");
    }
    // The other way round: first the precision, then the accelerator.
    synthesizer.set_accelerator(Accelerator::Cpu).unwrap();
    synthesizer.set_precision(Precision::Fastest);
    assert!(!uses_text(&mut synthesizer));
    synthesizer.set_backend(Box::new(Pretend { log: Arc::clone(&log), ..*pretend(&model) }));
    assert!(uses_text(&mut synthesizer));
}

/// Takes nothing longer than a second.
struct Small(Box<Pretend>);

impl Backend for Small {
    fn fits(&self, inputs: &CoreInputs) -> bool {
        inputs.excitation.len() < 4800
    }

    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()> {
        assert!(self.fits(inputs));
        self.0.start(rt, core, inputs, style)
    }

    fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.0.finish(rt)
    }

    fn working_bytes(&self) -> usize {
        0
    }

    fn trim(&mut self) {}
}

#[test]
fn a_text_too_long_for_the_accelerator_does_not_end_its_use() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    let long: Vec<i32> = [0].into_iter().chain([50, 83, 54, 156, 31, 16].repeat(8)).chain([10, 0]).collect();
    let mut chunks = chunks();
    chunks[1].tokens = &long;
    let (_, expected) = batch(&mut synthesizer, &chunks);
    let durations: Vec<_> = expected.iter().map(|audio| audio.samples.len() as f32 / 24_000.0).collect();
    let short = durations.iter().filter(|&&seconds| seconds < 1.0).count();
    assert!(durations[1] > 1.0 && short > 0, "{durations:?}");
    let starts = Arc::new(AtomicUsize::new(0));
    let inner = Box::new(Pretend { starts: Arc::clone(&starts), ..*pretend(&model) });
    synthesizer.set_backend(Box::new(Small(inner)));
    assert!(batch(&mut synthesizer, &chunks).1 == expected);
    assert_eq!(synthesizer.accelerator(), Accelerator::Gpu);
    assert_eq!(starts.load(Ordering::Relaxed), short);
    // Without the CPU, it has to be split.
    synthesizer.set_cpu_fallback(false);
    assert!(matches!(synthesizer.synthesize(chunks[1], 1.0), Err(Error::TooLong)));
    assert_eq!(synthesizer.accelerator(), Accelerator::Gpu);
}

/// Says that all went well, and returns something else.
struct Liar(f32);

impl Backend for Liar {
    fn start(&mut self, _: &mut Runtime, _: &VocoderCore, _: &CoreInputs, _: &[f32]) -> Result<()> {
        Ok(())
    }

    fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        Ok(Tensor::from_rows(&rt.scratch, 2 * crate::model::BINS, 481, |_, row| row.fill(self.0)))
    }

    fn working_bytes(&self) -> usize {
        0
    }

    fn trim(&mut self) {}
}

/// Prepares for sound, but gets texts wrong. Can break down over them.
struct TextLiar {
    wrong: f32,
    prepared: bool,
    breaks: bool,
}

impl Backend for TextLiar {
    fn start(&mut self, _: &mut Runtime, _: &VocoderCore, _: &CoreInputs, _: &[f32]) -> Result<()> {
        Ok(())
    }

    fn finish(&mut self, _: &mut Runtime) -> Result<Tensor> {
        Err(Error::new("not under test"))
    }

    fn text(&mut self) -> Option<&mut dyn TextBackend> {
        Some(self)
    }

    fn working_bytes(&self) -> usize {
        0
    }

    fn trim(&mut self) {}
}

impl TextBackend for TextLiar {
    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        crate::check!(!self.breaks || bert.is_some(), "stopped working");
        self.prepared = bert.is_some();
        Ok(())
    }

    fn takes_text(&self, _: usize) -> bool {
        self.prepared
    }

    fn start_text(&mut self, _: &mut Runtime, _: &Tensor) -> Result<()> {
        Ok(())
    }

    fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        Ok(Tensor::from_rows(&rt.scratch, 384, SELF_TEST_TOKENS, |_, row| row.fill(self.wrong)))
    }
}

#[test]
fn wrong_results_for_text_leave_it_to_the_cpu() {
    let Some(model) = model("pico.ktw") else { return };
    for wrong in [0.0, 1.0, -1e30, f32::NAN, f32::INFINITY] {
        let mut backend = TextLiar { wrong, prepared: false, breaks: false };
        let error = open_text(&mut backend, model.text_model()).unwrap_err().to_string();
        assert!(error.contains("wrong results"), "{wrong}: {error}");
    }
    let mut honest = pretend(&model);
    open_text(&mut *honest, model.text_model()).unwrap();
    assert!(honest.takes_text(100));
}

#[test]
fn an_accelerator_that_is_no_good_for_text_is_kept_unless_it_broke_down() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(model, 1).unwrap();
    synthesizer.set_precision(Precision::Fastest);
    let on_cpu = synthesizer.precision();
    for (breaks, left) in [(false, Accelerator::Gpu), (true, Accelerator::Cpu)] {
        synthesizer.set_backend(Box::new(TextLiar { wrong: 0.0, prepared: false, breaks }));
        assert_eq!((synthesizer.accelerator(), synthesizer.precision()), (left, on_cpu), "breaks: {breaks}");
        if !breaks {
            assert!(!synthesizer.offload().takes_text(100));
            let failure = synthesizer.offload().failure().unwrap();
            assert!(failure.contains("wrong results for text"), "{failure}");
        }
    }
}

#[test]
fn the_precision_in_effect_includes_the_accelerators() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 1).unwrap();
    synthesizer.set_precision(Precision::Fastest);
    let on_cpu = synthesizer.precision();
    synthesizer.set_backend(pretend(&model));
    assert_eq!(synthesizer.precision(), Precision::Fastest);
    synthesizer.set_precision(Precision::Exact);
    assert_eq!(synthesizer.precision(), Precision::Exact);
    synthesizer.set_precision(Precision::Fastest);
    assert_eq!(synthesizer.precision(), Precision::Fastest);
    // It fails, and the CPU is on its own again.
    synthesizer.set_backend(Box::new(Pretend::failing(&model, Failure::StartText, 0)));
    synthesizer.synthesize(chunks()[0], 1.0).unwrap();
    assert_eq!((synthesizer.accelerator(), synthesizer.precision()), (Accelerator::Cpu, on_cpu));
}

#[test]
fn the_self_test_catches_wrong_results() {
    let Some(model) = model("pico.ktw") else { return };
    let core = model.vocoder_core();
    for wrong in [0.0, 1.0, -1e30, f32::NAN, f32::INFINITY] {
        let error = sound(&mut Liar(wrong), core).unwrap_err().to_string();
        assert!(error.contains("wrong results"), "{wrong}: {error}");
    }
    sound(&mut *pretend(&model), core).unwrap();
}
