//! The GPU against the CPU, on made-up inputs of every awkward size.
use super::*;
use crate::accel::self_test::{made_up_inputs, signal_to_noise};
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
    const STORY: &str = "The old lighthouse keeper climbed the stairs every evening, just before the sun went down. \
        He had done so for forty years, and he knew every step by its sound. One night in November, when the wind \
        came from the north, he heard something new: a small voice, somewhere below him. Was it a gull? No, it was \
        a kitten, wet and very angry. He carried it up to the lamp, dried it with his scarf, and gave it half of \
        his supper. By midnight the storm had passed, and both of them were asleep. In the morning there were \
        three boats in the harbour, and everybody wanted to know who had kept the light burning so brightly.";
    static TOKENS: OnceLock<Vec<usize>> = OnceLock::new();
    let tokens = TOKENS.get_or_init(|| {
        let mut frontend = Frontend::load(models_with(&["en_frontend.ktf"]).unwrap().join("en_frontend.ktf")).unwrap();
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
        scope.spawn(move || backend.text().unwrap().finish_text(&mut Runtime::new(1).unwrap()).unwrap()).join().unwrap()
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
                let worst = x.iter().zip(y).map(|(x, y)| (x - y).abs()).enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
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
        assert!(same(&results[0], &results[3]) && !same(&results[0], &results[1]) && !same(&results[1], &results[2]));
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
