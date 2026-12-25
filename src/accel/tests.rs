//! Backends against the CPU, on made-up inputs of every awkward size; and what happens when one fails.
//!
//! The first kind needs a GPU and the crate feature `vulkan` or, on a Mac, `metal`, and all need the converted
//! models, see `testing.rs`. Without a GPU, tests pass without testing anything, unless `BB_REQUIRE_GPU` is set.
use super::self_test::{sound, SELF_TEST_TOKENS};
use super::*;
use crate::model::{Model, STYLE_LEN};
use crate::testing::models_with;
use crate::{Audio, Chunk, Precision, Synthesizer};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(gpu)]
use std::sync::{PoisonError, RwLock, RwLockReadGuard};

/// Held by every test that uses the GPU. The longest text keeps it busy for so long that others would give up waiting,
/// so its test takes the GPU for itself.
#[cfg(gpu)]
static GPU: RwLock<()> = RwLock::new(());

#[cfg(gpu)]
pub(crate) fn share_gpu() -> RwLockReadGuard<'static, ()> {
    GPU.read().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(vulkan)]
pub(crate) fn alone_on_gpu() -> std::sync::RwLockWriteGuard<'static, ()> {
    GPU.write().unwrap_or_else(PoisonError::into_inner)
}

pub(super) fn model(name: &str) -> Option<Arc<Model>> {
    Some(Arc::new(Model::load(models_with(&[name])?.join(name)).unwrap()))
}

mod failures {
    //! A pretend accelerator that fails on cue.
    use super::*;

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
        fn failing(failure: Failure, at: usize) -> Self {
            Self {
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
            let copy = |x: &Tensor| {
                Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |c, row| row.copy_from_slice(x.row(c)))
            };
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

        fn start_text(&mut self, rt: &mut Runtime, bert: &Bert, x: &Tensor) -> Result<()> {
            assert!(self.has_text);
            self.log("text");
            // The self-test comes first, and is not counted.
            if x.len() != SELF_TEST_TOKENS {
                let call = self.text_starts.fetch_add(1, Ordering::Relaxed);
                crate::check!(self.failure != Failure::StartText || call != self.at, "failed to start");
            }
            let x = Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |c, row| row.copy_from_slice(x.row(c)));
            self.text = Some(bert.layers(rt, x));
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
                    let pretend = Pretend { starts: Arc::clone(&starts), ..Pretend::failing(failure, at) };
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

    fn pretend() -> Box<Pretend> {
        Box::new(Pretend::failing(Failure::Start, usize::MAX))
    }

    #[test]
    fn a_bad_chunk_ends_a_batch_after_the_good_ones() {
        let Some(model) = model("pico.ktw") else { return };
        let mut synthesizer = Synthesizer::new(model, 2).unwrap();
        for bad in 0..TEXTS.len() {
            synthesizer.set_backend(pretend());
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
        let mut synthesizer = Synthesizer::new(model, 2).unwrap();
        synthesizer.set_backend(pretend());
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
        let mut synthesizer = Synthesizer::new(model, 1).unwrap();
        synthesizer.set_backend(pretend());
        let (_, staggered) = batch(&mut synthesizer, &chunks());
        synthesizer.set_overlap(false);
        assert!(!synthesizer.overlaps());
        assert!(batch(&mut synthesizer, &chunks()).1 == staggered);
    }

    #[test]
    fn accelerator_memory_counts_and_trimming_reaches_it() {
        let Some(model) = model("pico.ktw") else { return };
        let mut synthesizer = Synthesizer::new(model, 2).unwrap();
        synthesizer.set_backend(pretend());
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
        let mut synthesizer = Synthesizer::new(model, 2).unwrap();
        synthesizer.set_backend(pretend());
        assert_eq!(begun_at_delivery(&mut synthesizer), [1, 3, 4, 4]);
        // The accelerator fails at the second chunk, which then should not wait either.
        synthesizer.set_backend(Box::new(Pretend::failing(Failure::Start, 1)));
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
            synthesizer.set_backend(pretend());
            let (_, accelerated) = batch(&mut synthesizer, &chunks());
            for failure in [Failure::StartText, Failure::FinishText] {
                // The last of these never comes.
                for at in 0..=LONG_ENOUGH {
                    let text_starts = Arc::new(AtomicUsize::new(0));
                    let failing = Pretend { text_starts: Arc::clone(&text_starts), ..Pretend::failing(failure, at) };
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
        let mut synthesizer = Synthesizer::new(model, 2).unwrap();
        synthesizer.set_precision(Precision::Fastest);
        let log = Arc::default();
        synthesizer.set_backend(Box::new(Pretend { log: Arc::clone(&log), ..*pretend() }));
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

            fn start_text(&mut self, rt: &mut Runtime, bert: &Bert, x: &Tensor) -> Result<()> {
                self.0.start_text(rt, bert, x)
            }

            fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor> {
                self.0.finish_text(rt)
            }
        }

        let Some(model) = model("pico.ktw") else { return };
        let mut synthesizer = Synthesizer::new(model, 2).unwrap();
        synthesizer.set_precision(Precision::Fastest);
        synthesizer.set_backend(pretend());
        let chunks = chunks();
        let (_, expected) = batch(&mut synthesizer, &chunks);
        let text_starts = Arc::new(AtomicUsize::new(0));
        let inner = Pretend { text_starts: Arc::clone(&text_starts), ..*pretend() };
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
        let mut synthesizer = Synthesizer::new(model, 1).unwrap();
        let log = Arc::default();
        let uses_text = |synthesizer: &mut Synthesizer| {
            let log: &Arc<Mutex<Vec<&str>>> = &log;
            log.lock().unwrap().clear();
            synthesizer.synthesize(chunks()[0], 1.0).unwrap();
            log.lock().unwrap().contains(&"text")
        };
        synthesizer.set_backend(Box::new(Pretend { log: Arc::clone(&log), ..*pretend() }));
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
        synthesizer.set_backend(Box::new(Pretend { log: Arc::clone(&log), ..*pretend() }));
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
        let mut synthesizer = Synthesizer::new(model, 2).unwrap();
        let long: Vec<i32> = [0].into_iter().chain([50, 83, 54, 156, 31, 16].repeat(8)).chain([10, 0]).collect();
        let mut chunks = chunks();
        chunks[1].tokens = &long;
        let (_, expected) = batch(&mut synthesizer, &chunks);
        let durations: Vec<_> = expected.iter().map(|audio| audio.samples.len() as f32 / 24_000.0).collect();
        let short = durations.iter().filter(|&&seconds| seconds < 1.0).count();
        assert!(durations[1] > 1.0 && short > 0, "{durations:?}");
        let starts = Arc::new(AtomicUsize::new(0));
        let inner = Box::new(Pretend { starts: Arc::clone(&starts), ..*pretend() });
        synthesizer.set_backend(Box::new(Small(inner)));
        assert!(batch(&mut synthesizer, &chunks).1 == expected);
        assert_eq!(synthesizer.accelerator(), Accelerator::Gpu);
        assert_eq!(starts.load(Ordering::Relaxed), short);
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

        fn start_text(&mut self, _: &mut Runtime, _: &Bert, _: &Tensor) -> Result<()> {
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
        let mut honest = pretend();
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
        let mut synthesizer = Synthesizer::new(model, 1).unwrap();
        synthesizer.set_precision(Precision::Fastest);
        let on_cpu = synthesizer.precision();
        synthesizer.set_backend(pretend());
        assert_eq!(synthesizer.precision(), Precision::Fastest);
        synthesizer.set_precision(Precision::Exact);
        assert_eq!(synthesizer.precision(), Precision::Exact);
        synthesizer.set_precision(Precision::Fastest);
        assert_eq!(synthesizer.precision(), Precision::Fastest);
        // It fails, and the CPU is on its own again.
        synthesizer.set_backend(Box::new(Pretend::failing(Failure::StartText, 0)));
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
        sound(&mut *pretend(), core).unwrap();
    }
}

#[cfg(not(gpu))]
#[test]
fn a_build_without_gpu_support_says_so() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(model, 1).unwrap();
    let error = synthesizer.set_accelerator(Accelerator::Gpu).unwrap_err().to_string();
    assert!(error.contains("vulkan"), "{error}");
    assert_eq!(synthesizer.accelerator(), Accelerator::Cpu);
}

#[cfg(gpu)]
mod gpu {
    use super::super::self_test::{made_up_inputs, signal_to_noise};
    use super::*;
    use crate::fe::Frontend;
    use crate::model::{DecoderInputs, MAX_FRAMES};
    use std::sync::OnceLock;

    const STYLE: [f32; STYLE_LEN / 2] = [0.1; STYLE_LEN / 2];

    fn open(core: &VocoderCore) -> Option<Box<dyn Backend>> {
        match open_gpu(core) {
            Ok(backend) => Some(backend),
            Err(error) => {
                assert!(std::env::var_os("BB_REQUIRE_GPU").is_none(), "{error}");
                eprintln!("skipped: {error}");
                None
            }
        }
    }

    fn run(backend: &mut dyn Backend, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs) -> Result<Tensor> {
        backend.start(rt, core, inputs, &STYLE)?;
        backend.finish(rt)
    }

    fn same(a: &Tensor, b: &Tensor) -> bool {
        a.len() == b.len() && a.rows().eq(b.rows())
    }

    /// A backend that runs the text model too.
    fn open_both(model: &Model) -> Option<Box<dyn Backend>> {
        let mut backend = open(model.vocoder_core())?;
        open_text(backend.text().unwrap(), model.text_model()).unwrap();
        Some(backend)
    }

    /// The first `count` tokens of a story, long enough for any text model, with the padding that ends every text.
    fn story(count: usize) -> Vec<usize> {
        const STORY: &str =
            "The old lighthouse keeper climbed the stairs every evening, just before the sun went down. \
            He had done so for forty years, and he knew every step by its sound. One night in November, when the wind \
            came from the north, he heard something new: a small voice, somewhere below him. Was it a gull? No, it was \
            a kitten, wet and very angry. He carried it up to the lamp, dried it with his scarf, and gave it half of \
            his supper. By midnight the storm had passed, and both of them were asleep. In the morning there were \
            three boats in the harbour, and everybody wanted to know who had kept the light burning so brightly.";
        static TOKENS: OnceLock<Vec<usize>> = OnceLock::new();
        let tokens = TOKENS.get_or_init(|| {
            let mut frontend =
                Frontend::load(models_with(&["en_frontend.ktf"]).unwrap().join("en_frontend.ktf")).unwrap();
            frontend.run(STORY.as_bytes()).unwrap().tokens.concat().into_iter().map(|id| id as usize).collect()
        });
        tokens[..count - 1].iter().copied().chain([0]).collect()
    }

    fn run_text(backend: &mut dyn Backend, rt: &mut Runtime, bert: &Bert, tokens: &[usize]) -> Result<Tensor> {
        let x = bert.embed(rt, tokens);
        backend.text().unwrap().start_text(rt, bert, &x)?;
        backend.text().unwrap().finish_text(rt)
    }

    /// Compares every token's result with the CPU's in single precision.
    ///
    /// Pico's text model is even-tempered, so a wrong shader would show there. Nano's amplifies rounding errors at some
    /// tokens. For comparison, int8, which this replaces, is off by 0.05 at nano's median token and 0.7 at the worst.
    fn assert_text_matches(rt: &mut Runtime, bert: &Bert, tokens: &[usize], found: &Tensor, label: &str) {
        assert_eq!((found.channels(), found.len()), (bert.config.bert_hidden, tokens.len()), "{label}");
        let (most, most_at_median) = if label.starts_with("pico") { (0.005, 0.002) } else { (0.15, 0.015) };
        let expected = bert.run(rt, tokens);
        let error = |t: usize| {
            let (mut signal, mut noise) = (0.0, 0.0);
            for (x, y) in expected.rows().zip(found.rows()) {
                signal += x[t].powi(2);
                noise += (x[t] - y[t]).powi(2);
            }
            (noise / signal).sqrt()
        };
        let mut errors: Vec<f32> = (0..tokens.len()).map(error).collect();
        for (t, error) in errors.iter().enumerate() {
            assert!(*error < most, "{label}: token {t} of {} is off by {error:.4}", tokens.len());
        }
        errors.sort_unstable_by(f32::total_cmp);
        let median = errors[errors.len() / 2];
        assert!(median < most_at_median, "{label}: the median of {} tokens is off by {median:.4}", tokens.len());
    }

    #[test]
    fn short_texts_stay_on_the_cpu_if_that_is_faster() {
        let _shared = share_gpu();
        // Waking an Adreno up takes too long for them. A Mac's GPU always wins.
        let shortest = if cfg!(metal) { 0 } else { 100 };
        for name in ["nano.ktw", "pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let Some(mut backend) = open(model.vocoder_core()) else { return };
            assert!(!backend.text().unwrap().takes_text(512), "{name}: not prepared");
            open_text(backend.text().unwrap(), model.text_model()).unwrap();
            let taken: Vec<_> = (0..=512).filter(|&count| backend.text().unwrap().takes_text(count)).collect();
            assert!(taken.into_iter().eq(shortest..=512), "{name}");
        }
    }

    #[test]
    fn text_matches_the_cpu_at_every_length() {
        let _shared = share_gpu();
        for name in ["nano.ktw", "pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let bert = model.text_model();
            let Some(mut backend) = open_both(&model) else { return };
            let rt = &mut Runtime::new(4).unwrap();
            // Every remainder of 64 invocations, of one or two tokens each; and the most that a model takes.
            for count in (2..=66).chain([127, 128, 129, 130, 255, 256, 257, 350, 511, 512]) {
                let tokens = story(count);
                let found = run_text(&mut *backend, rt, bert, &tokens).unwrap();
                assert_text_matches(rt, bert, &tokens, &found, &format!("{name}, {count} tokens"));
            }
        }
    }

    /// With pico only. On nonsense, nano's text model is so sensitive that half precision alone changes its result.
    #[test]
    fn nonsense_matches_the_cpu() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let bert = model.text_model();
        let Some(mut backend) = open_both(&model) else { return };
        let rt = &mut Runtime::new(4).unwrap();
        for token in 0..178 {
            let tokens = [token; 21];
            let found = run_text(&mut *backend, rt, bert, &tokens).unwrap();
            assert_text_matches(rt, bert, &tokens, &found, &format!("pico, all {token}"));
        }
        let alternating: Vec<_> = (0..300).map(|i| [0, 177][i % 2]).collect();
        let found = run_text(&mut *backend, rt, bert, &alternating).unwrap();
        assert_text_matches(rt, bert, &alternating, &found, "pico, alternating");
    }

    #[test]
    fn text_results_do_not_depend_on_what_ran_before() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let (bert, core) = (model.text_model(), model.vocoder_core());
        let Some(mut backend) = open_both(&model) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        let tokens = story(37);
        let first = run_text(&mut *backend, rt, bert, &tokens).unwrap();
        for count in [2, 512, 36, 38, 200, 39, 40, 3] {
            run_text(&mut *backend, rt, bert, &story(count)).unwrap();
            assert!(same(&run_text(&mut *backend, rt, bert, &tokens).unwrap(), &first), "after {count} tokens");
        }
        let inputs = made_up_inputs(rt, core, 9, 1);
        run(&mut *backend, rt, core, &inputs).unwrap();
        assert!(same(&run_text(&mut *backend, rt, bert, &tokens).unwrap(), &first), "after sound");
        assert!(backend.working_bytes() > 0);
        backend.trim();
        assert_eq!(backend.working_bytes(), 0);
        assert!(same(&run_text(&mut *backend, rt, bert, &tokens).unwrap(), &first), "after trimming");
        assert!(backend.working_bytes() > 0, "texts count");
        backend.text().unwrap().set_text(None).unwrap();
        assert_eq!(backend.working_bytes(), 0);
        assert!(run_text(&mut *backend, rt, bert, &tokens).is_err() && !backend.text().unwrap().takes_text(500));
        backend.text().unwrap().set_text(Some(bert)).unwrap();
        assert!(same(&run_text(&mut *backend, rt, bert, &tokens).unwrap(), &first), "set again");
        let threads = &mut Runtime::new(5).unwrap();
        assert!(same(&run_text(&mut *backend, threads, bert, &tokens).unwrap(), &first), "with other threads");
    }

    #[test]
    fn text_and_sound_can_be_started_and_finished_in_any_order() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let (bert, core) = (model.text_model(), model.vocoder_core());
        let Some(mut backend) = open_both(&model) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        let (x, inputs) = (bert.embed(rt, &story(90)), made_up_inputs(rt, core, 60, 1));
        let text = run_text(&mut *backend, rt, bert, &story(90)).unwrap();
        let sound = run(&mut *backend, rt, core, &inputs).unwrap();
        for text_starts_first in [true, false] {
            for text_ends_first in [true, false] {
                if text_starts_first {
                    backend.text().unwrap().start_text(rt, bert, &x).unwrap();
                }
                backend.start(rt, core, &inputs, &STYLE).unwrap();
                if !text_starts_first {
                    backend.text().unwrap().start_text(rt, bert, &x).unwrap();
                }
                let found = text_ends_first.then(|| backend.text().unwrap().finish_text(rt).unwrap());
                assert!(same(&backend.finish(rt).unwrap(), &sound), "{text_starts_first}, {text_ends_first}");
                let found = found.unwrap_or_else(|| backend.text().unwrap().finish_text(rt).unwrap());
                assert!(same(&found, &text), "{text_starts_first}, {text_ends_first}");
            }
        }
    }

    #[test]
    fn text_calls_out_of_order_do_no_harm() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let (bert, core) = (model.text_model(), model.vocoder_core());
        let Some(mut backend) = open_both(&model) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        assert!(backend.text().unwrap().finish_text(rt).is_err(), "never started");
        let (short, long) = (story(5), story(400));
        let (x_short, x_long) = (bert.embed(rt, &short), bert.embed(rt, &long));
        let expected = run_text(&mut *backend, rt, bert, &short).unwrap();
        assert!(backend.text().unwrap().finish_text(rt).is_err(), "finished twice");
        backend.text().unwrap().start_text(rt, bert, &x_long).unwrap();
        backend.text().unwrap().start_text(rt, bert, &x_short).unwrap();
        assert!(same(&backend.text().unwrap().finish_text(rt).unwrap(), &expected), "the later start counts");
        backend.text().unwrap().start_text(rt, bert, &x_long).unwrap();
        backend.trim();
        assert!(backend.text().unwrap().finish_text(rt).is_err(), "trimmed away");

        // Read out for the sake of the sound, and then replaced.
        let inputs = made_up_inputs(rt, core, 5, 1);
        backend.text().unwrap().start_text(rt, bert, &x_long).unwrap();
        backend.start(rt, core, &inputs, &STYLE).unwrap();
        backend.text().unwrap().start_text(rt, bert, &x_short).unwrap();
        assert!(same(&backend.text().unwrap().finish_text(rt).unwrap(), &expected));
        assert!(backend.finish(rt).is_ok());
        backend.text().unwrap().start_text(rt, bert, &x_long).unwrap();
        backend.text().unwrap().set_text(None).unwrap();
        assert!(backend.text().unwrap().finish_text(rt).is_err(), "no text model any more");
        for _ in 0..5 {
            let mut dropped = open_both(&model).unwrap();
            dropped.text().unwrap().start_text(rt, bert, &x_long).unwrap();
        }
    }

    #[test]
    fn extreme_values_in_a_text_give_a_finite_result_or_an_error() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let bert = model.text_model();
        let Some(mut backend) = open_both(&model) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        // The good text is shorter, so that what the bad one leaves behind is right after its end.
        let (long, tokens) = (story(30), story(13));
        for (factor, must_work) in
            [(0.0, true), (1e-30, true), (1e5, false), (1e30, false), (f32::INFINITY, false), (f32::NAN, false)]
        {
            let mut x = bert.embed(rt, &long);
            x.rows_mut().flatten().for_each(|x| *x *= factor);
            let result =
                backend.text().unwrap().start_text(rt, bert, &x).and_then(|()| backend.text().unwrap().finish_text(rt));
            match result {
                Ok(found) => assert!(found.rows().flatten().all(|x| x.is_finite()), "{factor}"),
                Err(error) => assert!(!must_work && error.to_string().contains("not finite"), "{factor}: {error}"),
            }
            let found = run_text(&mut *backend, rt, bert, &tokens).unwrap();
            assert_text_matches(rt, bert, &tokens, &found, "pico, afterwards");
        }
    }

    #[test]
    fn a_text_can_move_to_another_thread_while_it_is_computed() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let bert = model.text_model();
        let Some(mut backend) = open_both(&model) else { return };
        let rt = &mut Runtime::new(1).unwrap();
        let tokens = story(300);
        let expected = run_text(&mut *backend, rt, bert, &tokens).unwrap();
        let x = bert.embed(rt, &tokens);
        backend.text().unwrap().start_text(rt, bert, &x).unwrap();
        let found = std::thread::scope(|scope| {
            scope
                .spawn(move || backend.text().unwrap().finish_text(&mut Runtime::new(1).unwrap()).unwrap())
                .join()
                .unwrap()
        });
        assert!(same(&found, &expected));
    }

    /// Every remainder of the workgroups' 64 and 256 steps comes up among these: a frame is 20 steps of the first
    /// stage and 120 of the second.
    #[test]
    fn matches_the_cpu_at_every_length() {
        let _shared = share_gpu();
        for name in ["nano.ktw", "pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let core = model.vocoder_core();
            let Some(mut backend) = open(core) else { return };
            let rt = &mut Runtime::new(4).unwrap();
            for frames in (1..=66).chain([127, 128, 129, 255, 256, 257, 400]) {
                let inputs = made_up_inputs(rt, core, frames, frames as u32);
                let found = run(&mut *backend, rt, core, &inputs).unwrap();
                assert_eq!((found.channels(), found.len()), (22, 120 * frames + 1));
                let expected = core.run(rt, inputs, &STYLE);
                let ratio = signal_to_noise(&expected, &found);
                if frames == 2 {
                    // The decoder's first normalisations have two values to go by, and amplify any rounding: with some
                    // seeds, the CPU's own result changes as much if its inputs are rounded to half precision.
                    assert!(ratio > 12.0, "{name}, {frames} frames: {ratio:.1} dB");
                    continue;
                }
                assert!(ratio > 35.0, "{name}, {frames} frames: {ratio:.1} dB");
                // An error at one end would drown in the average.
                for (c, (x, y)) in expected.rows().zip(found.rows()).enumerate() {
                    let largest = x.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    let worst =
                        x.iter().zip(y).map(|(x, y)| (x - y).abs()).enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
                    let (at, worst) = worst.unwrap();
                    assert!(worst < 0.2 * largest, "{name}, {frames} frames: channel {c} off by {worst} at {at}");
                }
            }
        }
    }

    /// As in speech: the pitch, in Hz, is far from zero in every frame, and the text features change from one to the
    /// next. Three frames are the fewest that a text can have.
    #[test]
    fn inputs_like_those_of_speech_match_the_cpu() {
        let _shared = share_gpu();
        for name in ["nano.ktw", "pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let core = model.vocoder_core();
            let Some(mut backend) = open(core) else { return };
            let rt = &mut Runtime::new(4).unwrap();
            for frames in [3, 4, 17, 300] {
                let mut inputs = made_up_inputs(rt, core, frames, 11);
                let DecoderInputs { front, skip } = &mut inputs.decoder;
                for x in [front, skip] {
                    let pitch = x.channels() - 2;
                    for (c, row) in x.rows_mut().enumerate() {
                        for (t, x) in row.iter_mut().enumerate() {
                            let sign = if (t + c) % 2 == 0 { 1.0 } else { -1.0 };
                            *x = if c == pitch { 200.0 + 3.0 * *x + 5.0 * sign } else { 0.3 * *x + sign };
                        }
                    }
                }
                let found = run(&mut *backend, rt, core, &inputs).unwrap();
                let ratio = signal_to_noise(&core.run(rt, inputs, &STYLE), &found);
                assert!(ratio > 35.0, "{name}, {frames} frames: {ratio:.1} dB");
            }
        }
    }

    #[test]
    fn the_longest_text_fits() {
        let _alone = GPU.write().unwrap_or_else(PoisonError::into_inner);
        for model in ["nano.ktw", "kokoro.ktw"].into_iter().filter_map(model) {
            let core = model.vocoder_core();
            let Some(mut backend) = open(core) else { return };
            let rt = &mut Runtime::new(4).unwrap();
            let inputs = made_up_inputs(rt, core, MAX_FRAMES, 5);
            assert!(backend.fits(&inputs));
            let found = run(&mut *backend, rt, core, &inputs).unwrap();
            assert_eq!(backend.working_bytes(), 0, "too much to keep");
            let ratio = signal_to_noise(&core.run(rt, inputs, &STYLE), &found);
            assert!(ratio > 35.0, "{ratio:.1} dB");
        }
    }

    #[test]
    fn results_do_not_depend_on_what_ran_before() {
        let _shared = share_gpu();
        for name in ["pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let core = model.vocoder_core();
            let Some(mut backend) = open(core) else { return };
            let rt = &mut Runtime::new(2).unwrap();
            let inputs = made_up_inputs(rt, core, 3, 7);
            let first = run(&mut *backend, rt, core, &inputs).unwrap();
            for frames in [1, 200, 2, 4, 150, 3, 1300, 5] {
                let other = made_up_inputs(rt, core, frames, 8);
                run(&mut *backend, rt, core, &other).unwrap();
                assert!(same(&run(&mut *backend, rt, core, &inputs).unwrap(), &first), "after {frames} frames");
            }
            backend.trim();
            assert_eq!(backend.working_bytes(), 0);
            assert!(same(&run(&mut *backend, rt, core, &inputs).unwrap(), &first), "after trimming");
            let mut another = open(core).unwrap();
            assert!(same(&run(&mut *another, rt, core, &inputs).unwrap(), &first), "on another backend");
        }
    }

    #[test]
    fn a_style_applies_to_its_own_text_only() {
        let _shared = share_gpu();
        for name in ["pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let core = model.vocoder_core();
            let Some(mut backend) = open(core) else { return };
            let rt = &mut Runtime::new(2).unwrap();
            let mut results = Vec::new();
            for strength in [0.0, 0.3, -0.3, 0.0] {
                let style = [strength; STYLE_LEN / 2];
                let inputs = made_up_inputs(rt, core, 9, 1);
                backend.start(rt, core, &inputs, &style).unwrap();
                let found = backend.finish(rt).unwrap();
                let ratio = signal_to_noise(&core.run(rt, inputs, &style), &found);
                assert!(ratio > 35.0, "{strength}: {ratio:.1} dB");
                results.push(found);
            }
            assert!(
                same(&results[0], &results[3]) && !same(&results[0], &results[1]) && !same(&results[1], &results[2])
            );
        }
    }

    #[test]
    fn calls_out_of_order_do_no_harm() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        let Some(mut backend) = open(core) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        let (short, long) = (made_up_inputs(rt, core, 3, 1), made_up_inputs(rt, core, 300, 2));
        let expected = run(&mut *backend, rt, core, &short).unwrap();

        assert!(backend.finish(rt).is_err(), "finished twice");
        backend.start(rt, core, &long, &STYLE).unwrap();
        backend.start(rt, core, &short, &STYLE).unwrap();
        assert!(same(&backend.finish(rt).unwrap(), &expected), "the later start counts");
        backend.start(rt, core, &short, &STYLE).unwrap();
        backend.start(rt, core, &long, &STYLE).unwrap();
        assert_eq!(backend.finish(rt).unwrap().len(), 36_001);
        backend.start(rt, core, &long, &STYLE).unwrap();
        backend.trim();
        assert!(backend.finish(rt).is_err(), "trimmed away");
        assert!(same(&run(&mut *backend, rt, core, &short).unwrap(), &expected));
        for _ in 0..5 {
            let mut dropped = open(core).unwrap();
            dropped.start(rt, core, &long, &STYLE).unwrap();
        }
    }

    #[test]
    fn no_input_is_an_error() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        let Some(mut backend) = open_both(&model) else { return };
        let rt = &mut Runtime::new(1).unwrap();
        let mut inputs = made_up_inputs(rt, core, 1, 3);
        inputs.decoder.front = Tensor::new(&rt.scratch, inputs.decoder.front.channels(), 0);
        assert!(backend.start(rt, core, &inputs, &STYLE).is_err() && backend.finish(rt).is_err());
        let x = Tensor::new(&rt.scratch, model.text_model().config.bert_hidden, 0);
        let text = backend.text().unwrap();
        assert!(text.start_text(rt, model.text_model(), &x).is_err() && text.finish_text(rt).is_err());
    }

    #[test]
    fn extreme_inputs_give_the_cpus_result_or_an_error() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        let Some(mut backend) = open(core) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        type Change = fn(f32) -> f32;
        let changes: [(&str, bool, Change); 9] = [
            ("silence", true, |_| 0.0),
            ("a constant", true, |_| 0.5),
            ("faint", true, |x| 1e-6 * x),
            ("subnormal", true, |x| 1e-40 * x),
            ("loud", true, |x| 30.0 * x),
            ("beyond half precision", false, |x| 1e6 * x),
            ("huge", false, |x| 1e30 * x),
            ("infinite", false, |x| x * f32::INFINITY),
            ("not a number", false, |_| f32::NAN),
        ];
        for (name, must_work, change) in changes {
            let mut inputs = made_up_inputs(rt, core, 7, 3);
            let DecoderInputs { front, skip } = &mut inputs.decoder;
            front.rows_mut().chain(skip.rows_mut()).flatten().for_each(|x| *x = change(*x));
            let found = run(&mut *backend, rt, core, &inputs);
            match found {
                Ok(found) => {
                    let ratio = signal_to_noise(&core.run(rt, inputs, &STYLE), &found);
                    assert!(ratio > 25.0 || !must_work && ratio.is_finite(), "{name}: {ratio:.1} dB");
                }
                Err(error) => assert!(!must_work && error.to_string().contains("not finite"), "{name}: {error}"),
            }
            let inputs = made_up_inputs(rt, core, 3, 1);
            let after = run(&mut *backend, rt, core, &inputs).unwrap();
            assert!(signal_to_noise(&core.run(rt, inputs, &STYLE), &after) > 35.0, "after {name}");
        }
    }

    #[test]
    fn backends_work_side_by_side() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        if open(model.vocoder_core()).is_none() {
            return;
        }
        std::thread::scope(|scope| {
            for seed in 0..4 {
                let core = model.vocoder_core();
                scope.spawn(move || {
                    let mut backend = open(core).unwrap();
                    let rt = &mut Runtime::new(1).unwrap();
                    let inputs = made_up_inputs(rt, core, 20 + seed as usize, seed);
                    let first = run(&mut *backend, rt, core, &inputs).unwrap();
                    for _ in 0..20 {
                        assert!(same(&run(&mut *backend, rt, core, &inputs).unwrap(), &first));
                    }
                });
            }
        });
    }

    /// Two engines in one app, or in two: a short sentence has to wait until the GPU is done with the other's long one.
    #[test]
    fn a_short_text_waits_for_the_longest_of_another_engine() {
        /// The most that [`BokbokTts`](crate::BokbokTts) speaks in one piece, 31 s.
        const LONG: usize = 1240;
        let _alone = GPU.write().unwrap_or_else(PoisonError::into_inner);
        let Some(model) = model("mini.ktw") else { return };
        let core = model.vocoder_core();
        let Some(mut busy) = open(core) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        let long = made_up_inputs(rt, core, LONG, 1);
        let mut other = open(core).unwrap();
        let short = made_up_inputs(rt, core, 4, 2);
        let expected = run(&mut *other, rt, core, &short).unwrap();
        for _ in 0..3 {
            busy.start(rt, core, &long, &STYLE).unwrap();
            let found = run(&mut *other, rt, core, &short).unwrap();
            assert!(same(&found, &expected));
            busy.finish(rt).unwrap();
        }
        // Opening one tries it out, which has to wait just as long.
        busy.start(rt, core, &long, &STYLE).unwrap();
        assert!(open_gpu(core).is_ok());
        busy.finish(rt).unwrap();
    }

    #[test]
    fn a_backend_can_move_to_another_thread_while_it_works() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        let Some(mut backend) = open(core) else { return };
        let rt = &mut Runtime::new(1).unwrap();
        let inputs = made_up_inputs(rt, core, 50, 1);
        let expected = run(&mut *backend, rt, core, &inputs).unwrap();
        backend.start(rt, core, &inputs, &STYLE).unwrap();
        let found = std::thread::scope(|scope| {
            scope.spawn(move || backend.finish(&mut Runtime::new(1).unwrap()).unwrap()).join().unwrap()
        });
        assert!(same(&found, &expected));
    }

    #[test]
    fn can_be_opened_and_closed_many_times() {
        let _shared = share_gpu();
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        for _ in 0..40 {
            if open(core).is_none() {
                return;
            }
        }
    }
}
