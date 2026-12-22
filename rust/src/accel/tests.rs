//! Backends against the CPU, on made-up inputs of every awkward size; and what happens when one fails.
//!
//! The first kind needs a GPU and the crate feature `vulkan`, and all need the files in `engine/models` (or in
//! `KT_MODELS`). Tests pass without testing anything if these are missing, and fail if `KT_REQUIRE_GPU` is set.
use super::*;
use crate::model::{Model, STYLE_LEN};
use crate::{Audio, Chunk, Synthesizer};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn model(name: &str) -> Option<Arc<Model>> {
    let folder = std::env::var("KT_MODELS").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/../engine/models").into());
    let path = std::path::Path::new(&folder).join(name);
    if !path.exists() {
        assert!(std::env::var_os("KT_REQUIRE_GPU").is_none(), "no {}", path.display());
        eprintln!("skipped: no {}", path.display());
        return None;
    }
    Some(Arc::new(Model::load(path).unwrap()))
}

mod failures {
    //! A pretend accelerator that fails on cue.
    use super::*;

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Failure {
        Start,
        Finish,
    }

    /// Computes on the CPU, and fails at the given call, counted from 0.
    struct Pretend {
        failure: Failure,
        at: usize,
        starts: Arc<AtomicUsize>,
        result: Option<Tensor>,
    }

    impl CoreBackend for Pretend {
        fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()> {
            let call = self.starts.fetch_add(1, Ordering::Relaxed);
            crate::check!(self.failure != Failure::Start || call != self.at, "failed to start");
            let copy = |x: &Tensor| {
                Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |c, row| row.copy_from_slice(x.row(c)))
            };
            let inputs = CoreInputs::new(rt, copy(&inputs.features), copy(&inputs.excitation));
            self.result = Some(core.run(rt, inputs, style));
            Ok(())
        }

        fn finish(&mut self, _rt: &mut Runtime) -> Result<Tensor> {
            let call = self.starts.load(Ordering::Relaxed) - 1;
            crate::check!(self.failure != Failure::Finish || call != self.at, "failed to finish");
            self.result.take().ok_or_else(|| Error::new("not started"))
        }

        fn working_bytes(&self) -> usize {
            1 << 40
        }

        fn trim(&mut self) {
            self.result = None;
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
                    synthesizer.set_backend(Box::new(Pretend {
                        failure,
                        at,
                        starts: Arc::clone(&starts),
                        result: None,
                    }));
                    let (delivered, spoken) = batch(&mut synthesizer, &chunks());
                    let label = format!("{failure:?} {at}, {threads} threads");
                    assert_eq!(delivered.unwrap(), TEXTS.len(), "{label}");
                    assert!(spoken == expected, "{label}: the audio must not change");
                    let failed = at < TEXTS.len();
                    let left = if failed { Accelerator::Cpu } else { Accelerator::Gpu };
                    assert_eq!(synthesizer.accelerator(), left, "{label}");
                    assert_eq!(starts.load(Ordering::Relaxed), TEXTS.len().min(at + 1), "{label}: not tried again");
                }
            }
        }
    }

    fn pretend() -> Box<Pretend> {
        Box::new(Pretend { failure: Failure::Start, at: usize::MAX, starts: Arc::default(), result: None })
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
        use std::sync::Mutex;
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
        let starts = Arc::default();
        synthesizer.set_backend(Box::new(Pretend { failure: Failure::Start, at: 1, starts, result: None }));
        assert_eq!(begun_at_delivery(&mut synthesizer), [1, 2, 3, 4]);
    }

    /// Takes nothing longer than a second.
    struct Small(Box<Pretend>);

    impl CoreBackend for Small {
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
        let failure = Failure::Start;
        let inner = Box::new(Pretend { failure, at: usize::MAX, starts: Arc::clone(&starts), result: None });
        synthesizer.set_backend(Box::new(Small(inner)));
        assert!(batch(&mut synthesizer, &chunks).1 == expected);
        assert_eq!(synthesizer.accelerator(), Accelerator::Gpu);
        assert_eq!(starts.load(Ordering::Relaxed), short);
    }

    /// Says that all went well, and returns something else.
    struct Liar(f32);

    impl CoreBackend for Liar {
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

    #[test]
    fn the_self_test_catches_wrong_results() {
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        for wrong in [0.0, 1.0, -1e30, f32::NAN, f32::INFINITY] {
            let error = self_test(&mut Liar(wrong), core).unwrap_err().to_string();
            assert!(error.contains("wrong results"), "{wrong}: {error}");
        }
        self_test(&mut *pretend(), core).unwrap();
    }
}

#[cfg(not(feature = "vulkan"))]
#[test]
fn a_build_without_gpu_support_says_so() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = Synthesizer::new(model, 1).unwrap();
    let error = synthesizer.set_accelerator(Accelerator::Gpu).unwrap_err().to_string();
    assert!(error.contains("vulkan"), "{error}");
    assert_eq!(synthesizer.accelerator(), Accelerator::Cpu);
}

#[cfg(feature = "vulkan")]
mod gpu {
    use super::*;
    use crate::model::MAX_FRAMES;

    const STYLE: [f32; STYLE_LEN / 2] = [0.1; STYLE_LEN / 2];

    fn open(core: &VocoderCore) -> Option<Box<dyn CoreBackend>> {
        match super::super::open(Accelerator::Gpu, core) {
            Ok(backend) => backend,
            Err(error) => {
                assert!(std::env::var_os("KT_REQUIRE_GPU").is_none(), "{error}");
                eprintln!("skipped: {error}");
                None
            }
        }
    }

    fn run(backend: &mut dyn CoreBackend, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs) -> Result<Tensor> {
        backend.start(rt, core, inputs, &STYLE)?;
        backend.finish(rt)
    }

    fn same(a: &Tensor, b: &Tensor) -> bool {
        a.len() == b.len() && a.rows().eq(b.rows())
    }

    /// Every remainder of the workgroups' 64 and 256 steps comes up among these: a frame is 20 steps of the first
    /// stage and 120 of the second.
    #[test]
    fn matches_the_cpu_at_every_length() {
        for name in ["nano.ktw", "pico.ktw"] {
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

    #[test]
    fn the_longest_text_fits() {
        let Some(model) = model("nano.ktw") else { return };
        let core = model.vocoder_core();
        let Some(mut backend) = open(core) else { return };
        let rt = &mut Runtime::new(4).unwrap();
        let inputs = made_up_inputs(rt, core, MAX_FRAMES, 5);
        let found = run(&mut *backend, rt, core, &inputs).unwrap();
        assert_eq!(backend.working_bytes(), 0, "too much to keep");
        let ratio = signal_to_noise(&core.run(rt, inputs, &STYLE), &found);
        assert!(ratio > 35.0, "{ratio:.1} dB");
    }

    #[test]
    fn results_do_not_depend_on_what_ran_before() {
        let Some(model) = model("pico.ktw") else { return };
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

    #[test]
    fn a_style_applies_to_its_own_text_only() {
        let Some(model) = model("pico.ktw") else { return };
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
        assert!(same(&results[0], &results[3]) && !same(&results[0], &results[1]) && !same(&results[1], &results[2]));
    }

    #[test]
    fn calls_out_of_order_do_no_harm() {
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
    fn extreme_inputs_give_the_cpus_result_or_an_error() {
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
            inputs.features.rows_mut().flatten().for_each(|x| *x = change(*x));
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

    #[test]
    fn a_backend_can_move_to_another_thread_while_it_works() {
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
        let Some(model) = model("pico.ktw") else { return };
        let core = model.vocoder_core();
        for _ in 0..40 {
            if open(core).is_none() {
                return;
            }
        }
    }
}
