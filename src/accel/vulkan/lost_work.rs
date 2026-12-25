//! What happens when the GPU does not do all that it says it has done. On an Adreno 830, long work came back as
//! finished with nothing written; we assume that the driver had cancelled it.
use super::*;
use crate::accel::job::GpuBackend;
use crate::accel::self_test::made_up_inputs;
use crate::accel::tests::{alone_on_gpu, model, share_gpu};
use crate::accel::{open_text, self_test, Backend, TextBackend};
use crate::model::{Model, STYLE_LEN};
use crate::{Accelerator, Audio, Chunk, Precision, Synthesizer};
use std::sync::atomic::{AtomicUsize, Ordering};

type VulkanBackend = GpuBackend<VulkanVocoder>;

const STYLE: [f32; STYLE_LEN / 2] = [0.1; STYLE_LEN / 2];
/// Steps lost at the end of a submission: the last one only, many, or all.
const LOST: [usize; 3] = [1, 40, usize::MAX];

fn open(model: &Model) -> Option<VulkanBackend> {
    let backend = VulkanBackend::new(model.vocoder_core());
    assert!(backend.is_ok() || std::env::var_os("BB_REQUIRE_GPU").is_none());
    backend.inspect_err(|error| eprintln!("skipped: {error}")).ok()
}

/// Has the next submission leave out this many of its last steps, and yet succeed.
fn lose(backend: &VulkanBackend, steps: usize) {
    backend.vocoder.job.gpu.lost_steps.store(steps, Ordering::Relaxed);
}

fn copy(rt: &Runtime, x: &Tensor) -> Tensor {
    Tensor::from_rows(&rt.scratch, x.channels(), x.len(), |c, row| row.copy_from_slice(x.row(c)))
}

fn same(a: &Tensor, b: &Tensor) -> bool {
    a.len() == b.len() && a.rows().eq(b.rows())
}

#[test]
fn a_sound_that_was_not_finished_is_an_error() {
    let _shared = share_gpu();
    for name in ["nano.ktw", "mini.ktw"] {
        let Some(model) = model(name) else { return };
        let core = model.vocoder_core();
        let Some(mut backend) = open(&model) else { return };
        let rt = &mut Runtime::new(2).unwrap();
        let mut run = |backend: &mut VulkanBackend, frames, seed| {
            let inputs = made_up_inputs(rt, core, frames, seed);
            backend.start(rt, core, &inputs, &STYLE)?;
            backend.finish(rt)
        };
        let expected = run(&mut backend, 40, 1).unwrap();
        // In new memory, and in what a text of the same length, a longer or a shorter one has left behind.
        for before in [None, Some(40), Some(90), Some(7)] {
            for lost in LOST {
                backend.trim();
                if let Some(frames) = before {
                    run(&mut backend, frames, 2).unwrap();
                }
                lose(&backend, lost);
                let error = run(&mut backend, 40, 1).err().map(|error| error.to_string());
                let label = format!("{name}, {lost} steps lost after {before:?}");
                assert!(error.is_some_and(|error| error.contains("not finite")), "{label}");
                assert!(same(&run(&mut backend, 40, 1).unwrap(), &expected), "{label}: right again");
            }
        }
    }
}

#[test]
fn a_text_that_was_not_finished_is_an_error() {
    let _shared = share_gpu();
    for name in ["nano.ktw", "mini.ktw"] {
        let Some(model) = model(name) else { return };
        let bert = model.text_model();
        let Some(mut backend) = open(&model) else { return };
        backend.set_text(Some(bert)).unwrap();
        let rt = &mut Runtime::new(2).unwrap();
        let mut run = |backend: &mut VulkanBackend, count: usize, first: usize| {
            let tokens: Vec<_> = (0..count).map(|i| (first + 7 * i) % bert.config.vocabulary).collect();
            let x = bert.embed(rt, &tokens);
            backend.start_text(rt, bert, &x)?;
            backend.finish_text(rt)
        };
        let expected = run(&mut backend, 110, 1).unwrap();
        for before in [None, Some(110), Some(203), Some(9)] {
            for lost in LOST {
                backend.trim();
                if let Some(count) = before {
                    run(&mut backend, count, 2).unwrap();
                }
                lose(&backend, lost);
                let error = run(&mut backend, 110, 1).err().map(|error| error.to_string());
                let label = format!("{name}, {lost} steps lost after {before:?}");
                assert!(error.is_some_and(|error| error.contains("not finite")), "{label}");
                assert!(same(&run(&mut backend, 110, 1).unwrap(), &expected), "{label}: right again");
            }
        }
    }
}

/// A list of steps can go to the GPU in more or fewer parts. None may be missing, even if those after it have run.
#[test]
fn parts_change_nothing_unless_one_is_lost() {
    let _shared = share_gpu();
    for name in ["pico.ktw", "nano.ktw", "mini.ktw", "kokoro.ktw"] {
        let Some(model) = model(name) else { return };
        let (core, bert) = (model.vocoder_core(), model.text_model());
        let Some(mut backend) = open(&model) else { return };
        backend.set_text(Some(bert)).unwrap();
        let rt = &mut Runtime::new(2).unwrap();
        let tokens: Vec<_> = (0..200).map(|i| (1 + 7 * i) % bert.config.vocabulary).collect();
        // `lost` are the parts to lose of the sound and of the text, counted from 1.
        let mut run = |backend: &mut VulkanBackend, limit, lost: [usize; 2]| {
            backend.vocoder.job.gpu.part.store(limit, Ordering::Relaxed);
            backend.vocoder.job.gpu.lost_part.store(lost[0], Ordering::Relaxed);
            let inputs = made_up_inputs(rt, core, 130, 1);
            backend.start(rt, core, &inputs, &STYLE)?;
            let sound = backend.finish(rt)?;
            let x = bert.embed(rt, &tokens);
            backend.vocoder.job.gpu.lost_part.store(lost[1], Ordering::Relaxed);
            backend.start_text(rt, bert, &x)?;
            Ok::<_, Error>((sound, backend.finish_text(rt)?))
        };
        let whole = run(&mut backend, u64::MAX, [0, 0]).unwrap();
        for limit in [1, 300_000_000, 4_000_000_000] {
            let cut = run(&mut backend, limit, [0, 0]).unwrap();
            assert!(same(&whole.0, &cut.0) && same(&whole.1, &cut.1), "{name}, parts of {limit}");
        }
        for lost in [[1, 0], [5, 0], [12, 0], [0, 1], [0, 5], [0, 12]] {
            let mut backend = open(&model).unwrap();
            backend.set_text(Some(bert)).unwrap();
            // Leaves the signs of a run that was complete.
            run(&mut backend, 1, [0, 0]).unwrap();
            let error = run(&mut backend, 1, lost).err().map(|error| error.to_string());
            assert!(error.is_some_and(|error| error.contains("did not finish")), "{name}, parts {lost:?}");
            let error = run(&mut backend, 1, [0, 0]).err().map(|error| error.to_string());
            assert!(error.is_some_and(|error| error.contains("stopped working")), "{name}: used again");
        }
    }
}

/// For a hot phone: the longest text as one part and in short ones, in turn, as often as `BB_REPEAT` says. Prints how
/// long each took, and whether it got to the end. Only the short parts have to.
#[test]
fn short_parts_get_to_the_end() {
    let _alone = alone_on_gpu();
    let repeat = std::env::var("BB_REPEAT").ok().and_then(|repeat| repeat.parse().ok());
    let Some(model) = model("kokoro.ktw") else { return };
    let core = model.vocoder_core();
    let Some(mut backend) = open(&model) else { return };
    let usual = backend.vocoder.job.gpu.part.load(Ordering::Relaxed);
    let rt = &mut Runtime::new(2).unwrap();
    let mut expected = None;
    for i in 0..repeat.unwrap_or(1) {
        // As many frames as `MAX_FRAMES`, and as in a piece of 32.5 s.
        for frames in if repeat.is_some() { vec![3000, 1300] } else { vec![1300] } {
            for limit in if repeat.is_some() { vec![usual, u64::MAX] } else { vec![usual] } {
                let inputs = made_up_inputs(rt, core, frames, 5);
                backend.vocoder.job.gpu.part.store(limit, Ordering::Relaxed);
                let start = std::time::Instant::now();
                let result = backend.start(rt, core, &inputs, &STYLE).and_then(|()| backend.finish(rt));
                let kind = if limit == usual { "short parts" } else { "one part" };
                let outcome = result.as_ref().map_or_else(|error| error.to_string(), |_| "complete".into());
                eprintln!("{i}: {frames} frames, {kind}: {:.2} s, {outcome}", start.elapsed().as_secs_f32());
                match result {
                    Ok(found) if frames == 1300 => {
                        assert!(same(expected.get_or_insert_with(|| copy(rt, &found)), &found), "the same every time");
                    }
                    Ok(_) => {}
                    Err(_) if limit != usual => backend = open(&model).unwrap(),
                    Err(error) => panic!("{frames} frames: {error}"),
                }
            }
        }
    }
}

/// A GPU that loses the end of one sound or text, counted from 0 without the self-tests.
struct Forgetful {
    gpu: VulkanBackend,
    sound: Option<usize>,
    text: Option<usize>,
    /// Whether it takes on sounds at all.
    takes_sounds: bool,
    sounds: Arc<AtomicUsize>,
    texts: Arc<AtomicUsize>,
}

impl Forgetful {
    fn new(model: &Model) -> Option<Self> {
        let (sounds, texts) = (Arc::default(), Arc::default());
        Some(Self { gpu: open(model)?, sound: None, text: None, takes_sounds: true, sounds, texts })
    }
}

impl Backend for Forgetful {
    fn fits(&self, inputs: &CoreInputs) -> bool {
        self.takes_sounds && self.gpu.fits(inputs)
    }

    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()> {
        if self.sound == Some(self.sounds.fetch_add(1, Ordering::Relaxed)) {
            lose(&self.gpu, 1);
        }
        self.gpu.start(rt, core, inputs, style)
    }

    fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.gpu.finish(rt)
    }

    fn text(&mut self) -> Option<&mut dyn TextBackend> {
        Some(self)
    }

    fn working_bytes(&self) -> usize {
        self.gpu.working_bytes()
    }

    fn trim(&mut self) {
        self.gpu.trim();
    }
}

impl TextBackend for Forgetful {
    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        self.gpu.set_text(bert)
    }

    fn takes_text(&self, tokens: usize) -> bool {
        self.gpu.takes_text(tokens)
    }

    fn start_text(&mut self, rt: &mut Runtime, bert: &Bert, x: &Tensor) -> Result<()> {
        // The self-test is shorter than any text that comes here otherwise.
        if x.len() >= VulkanVocoder::MIN_TOKENS && self.text == Some(self.texts.fetch_add(1, Ordering::Relaxed)) {
            lose(&self.gpu, 1);
        }
        self.gpu.start_text(rt, bert, x)
    }

    fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.gpu.finish_text(rt)
    }
}

/// Ways to speak several chunks.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    OneByOne,
    Batch,
    /// As a stream does.
    Ahead,
}

const WAYS: [Way; 3] = [Way::OneByOne, Way::Batch, Way::Ahead];
const VOICE: [f32; STYLE_LEN] = [0.05; STYLE_LEN];

fn speak(synthesizer: &mut Synthesizer, texts: &[Vec<i32>], way: Way) -> Vec<Audio> {
    let chunks: Vec<_> = texts.iter().map(|tokens| Chunk { tokens, style: &VOICE }).collect();
    synthesizer.set_seed(3);
    let mut spoken = Vec::new();
    match way {
        Way::OneByOne => spoken.extend(chunks.iter().map(|&chunk| synthesizer.synthesize(chunk, 1.0).unwrap())),
        Way::Batch => {
            let keep = |_, audio| {
                spoken.push(audio);
                true
            };
            assert_eq!(synthesizer.synthesize_batch(&chunks, 1.0, keep).unwrap(), chunks.len());
        }
        Way::Ahead => {
            let mut ready = None;
            for (i, &chunk) in chunks.iter().enumerate() {
                let next = chunks.get(i + 1).copied();
                let (audio, next) = synthesizer.synthesize_ahead(chunk, ready.take(), next, 1.0).unwrap();
                ready = next.transpose().unwrap();
                spoken.push(audio);
            }
        }
    }
    spoken
}

/// Long enough for the GPU, of different lengths, and two of the same.
fn texts() -> Vec<Vec<i32>> {
    let text = |repeats| [0].into_iter().chain([50, 83, 54, 156, 31, 16, 65].repeat(repeats)).chain([10, 0]).collect();
    vec![text(16), text(20), text(20), text(15)]
}

#[test]
fn the_cpu_speaks_what_the_gpu_did_not_finish() {
    let _shared = share_gpu();
    let Some(model) = model("pico.ktw") else { return };
    let texts = texts();
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    let on_cpu = speak(&mut synthesizer, &texts, Way::OneByOne);
    let Some(backend) = Forgetful::new(&model) else { return };
    synthesizer.set_backend(Box::new(backend));
    let on_gpu = speak(&mut synthesizer, &texts, Way::OneByOne);
    assert!(on_gpu.iter().zip(&on_cpu).all(|(a, b)| a != b), "one can tell who spoke");
    for way in WAYS {
        for at in 0..texts.len() {
            let backend = Forgetful { sound: Some(at), ..Forgetful::new(&model).unwrap() };
            let sounds = Arc::clone(&backend.sounds);
            synthesizer.set_backend(Box::new(backend));
            let spoken = speak(&mut synthesizer, &texts, way);
            assert!(spoken[..at] == on_gpu[..at], "{way:?}: before sound {at}");
            assert!(spoken[at..] == on_cpu[at..], "{way:?}: from sound {at} on");
            assert_eq!(synthesizer.accelerator(), Accelerator::Cpu, "{way:?}, {at}");
            assert_eq!(sounds.load(Ordering::Relaxed), at + 1, "{way:?}, {at}: not tried again");
        }
    }
}

#[test]
fn the_cpu_reads_what_the_gpu_did_not_finish() {
    let _shared = share_gpu();
    let Some(model) = model("pico.ktw") else { return };
    let texts = texts();
    let mut synthesizer = Synthesizer::new(Arc::clone(&model), 2).unwrap();
    synthesizer.set_precision(Precision::Fastest);
    let on_cpu = speak(&mut synthesizer, &texts, Way::OneByOne);
    let Some(backend) = Forgetful::new(&model) else { return };
    synthesizer.set_backend(Box::new(backend));
    let on_gpu = speak(&mut synthesizer, &texts, Way::OneByOne);
    // Read by the GPU and spoken by the CPU.
    synthesizer.set_backend(Box::new(Forgetful { takes_sounds: false, ..Forgetful::new(&model).unwrap() }));
    let mixed = speak(&mut synthesizer, &texts, Way::OneByOne);
    for way in WAYS {
        for at in 0..texts.len() {
            let backend = Forgetful { text: Some(at), ..Forgetful::new(&model).unwrap() };
            let read = Arc::clone(&backend.texts);
            synthesizer.set_backend(Box::new(backend));
            let spoken = speak(&mut synthesizer, &texts, way);
            assert!(spoken[at..] == on_cpu[at..], "{way:?}: from text {at} on");
            for i in 0..at {
                // The GPU may have been at work on the sound before when it was dropped for the text.
                let interrupted = i + 1 == at && spoken[i] == mixed[i];
                assert!(spoken[i] == on_gpu[i] || interrupted, "{way:?}: {i}, before text {at}");
            }
            assert_eq!(synthesizer.accelerator(), Accelerator::Cpu, "{way:?}, {at}");
            assert_eq!(read.load(Ordering::Relaxed), at + 1, "{way:?}, {at}: not tried again");
        }
    }
}

/// Not the GPU's fault, but it looks the same. The CPU tries once, and what it makes counts.
#[test]
fn a_voice_that_gives_no_valid_sound_is_tried_once_on_each() {
    let _shared = share_gpu();
    let Some(model) = model("pico.ktw") else { return };
    let mut style = VOICE;
    style[..STYLE_LEN / 2].fill(f32::NAN);
    let texts = texts();
    let chunks: Vec<_> = texts.iter().map(|tokens| Chunk { tokens, style: &style }).collect();
    let Some(backend) = Forgetful::new(&model) else { return };
    let sounds = Arc::clone(&backend.sounds);
    let mut synthesizer = Synthesizer::new(model, 2).unwrap();
    synthesizer.set_backend(Box::new(backend));
    let invalid = |_, audio: Audio| {
        assert!(!audio.samples.is_empty() && !audio.samples.iter().any(|x| x.is_finite()));
        true
    };
    assert_eq!(synthesizer.synthesize_batch(&chunks, 1.0, invalid).unwrap(), chunks.len());
    assert_eq!((sounds.load(Ordering::Relaxed), synthesizer.accelerator()), (1, Accelerator::Cpu));
}

#[test]
fn a_gpu_that_loses_work_from_the_start_is_not_used() {
    let _shared = share_gpu();
    let Some(model) = model("pico.ktw") else { return };
    let Some(mut backend) = open(&model) else { return };
    lose(&backend, 1);
    assert!(self_test::sound(&mut backend, model.vocoder_core()).is_err());
    self_test::sound(&mut backend, model.vocoder_core()).unwrap();
    lose(&backend, 1);
    assert!(open_text(&mut backend, model.text_model()).is_err());
    open_text(&mut backend, model.text_model()).unwrap();
}
