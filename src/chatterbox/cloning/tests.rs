//! Against the original, step by step. The recordings are the model's own voice.
use super::super::language::tests::{closeness, floats, tokens};
use super::super::tests::{model, temporary};
use super::super::voice::Voices;
use super::*;
use crate::tensor::Tensor;
use std::sync::mpsc;

const FP32: &str = "chatterbox_nano_clone_fp32.ktw";
const APPS: &str = "chatterbox_nano_clone.ktw";
const CASES: [&str; 2] = ["long", "short"];

fn golden() -> Weights {
    Weights::open(model("chatterbox_nano_clone_golden.ktw")).unwrap()
}

fn cloner(file: &str) -> ChatterboxCloner {
    ChatterboxCloner::open(model(file)).unwrap().threads(4).unwrap()
}

fn flat(tensor: &Tensor) -> Vec<f32> {
    tensor.rows().flatten().copied().collect()
}

/// `[bands][frames]`
fn tensor(golden: &Weights, name: &str) -> Tensor {
    let (values, bands) = (floats(golden, name), golden.shape(name).unwrap()[0]);
    let frames = values.len() / bands;
    Tensor::from_rows(&crate::tensor::Scratch::new(), bands, frames, |c, row| {
        row.copy_from_slice(&values[c * frames..][..frames]);
    })
}

/// The original's own signals.
fn signals(golden: &Weights, case: &str) -> Signals {
    let mut clip = floats(golden, &format!("{case}.normal"));
    clip.truncate(10 * HIGH);
    Signals {
        clip,
        clip_low: floats(golden, &format!("{case}.clip.wave")),
        all_low: floats(golden, &format!("{case}.all.wave")),
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

fn same(a: &[u32], b: &[u32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(a, b)| a == b).count() as f64 / a.len() as f64
}

#[track_caller]
fn assert_close(what: &str, expected: &[f32], actual: &[f32], limit: f64) {
    let closeness = closeness(expected, actual);
    println!("{what}: {closeness:.1} dB");
    assert!(closeness > limit, "{what}: {closeness:.1} dB");
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn signals_match_the_original() {
    let golden = golden();
    for case in CASES {
        let of = |name: &str| floats(&golden, &format!("{case}.{name}"));
        let loaded = resample(&of("recording"), 44_100, HIGH);
        // soxr's filter is not quite this one, and librosa may add a last sample.
        let expected = of("loaded");
        assert!(expected.len() - loaded.len() <= 1, "{case}: {} samples", loaded.len());
        assert_close(&format!("{case}, 24 kHz"), &expected[..loaded.len()], &loaded, 50.0);
        let loudness = loudness(&of("loaded")).unwrap();
        assert!((loudness - f64::from(of("loudness")[0])).abs() < 1e-4, "{case}: {loudness} LUFS");
        let normal = of("normal");
        assert_close(&format!("{case}, 16 kHz"), &of("all.wave"), &resample(&normal, HIGH, LOW), 50.0);
        let clip = resample_clip(&normal[..normal.len().min(10 * HIGH)]);
        assert_close(&format!("{case}, clip at 16 kHz"), &of("clip.wave"), &clip, 100.0);
        let all = Signals::new(&of("recording"), 44_100).unwrap();
        assert_close(&format!("{case}, all of it"), &of("clip.wave"), &all.clip_low, 50.0);
        assert_eq!(trimmed(&of("all.wave")).unwrap(), of("ve.wave"), "{case}: silence");
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn spectrograms_match_the_original() {
    let (golden, mut rt) = (golden(), Runtime::new(4).unwrap());
    let spectrograms = Spectrograms::new(&Weights::open(model(FP32)).unwrap()).unwrap();
    for case in CASES {
        let of = |name: &str| floats(&golden, &format!("{case}.{name}"));
        let signals = signals(&golden, case);
        let clip = spectrograms.clip(&mut rt, &signals.clip);
        let expected = tensor(&golden, &format!("{case}.voice.clip_mel"));
        // The original has a frame too many of the short one.
        assert_eq!(clip.len(), if case == "short" { 301 } else { 500 });
        let clip: Vec<f32> = clip.rows().flat_map(|row| &row[..expected.len()]).copied().collect();
        assert_close(&format!("{case}, clip"), &flat(&expected), &clip, 90.0);
        let tokens = spectrograms.tokens(&mut rt, &signals.clip_low);
        assert_close(&format!("{case}, tokens"), &of("clip.mel"), &flat(&tokens), 90.0);
        let voice = spectrograms.voice(&mut rt, &of("ve.wave"));
        assert_close(&format!("{case}, voice"), &of("ve.mel"), &flat(&voice), 90.0);
        let speaker = spectrograms.speaker(&mut rt, &signals.clip_low);
        let expected = tensor(&golden, &format!("{case}.campplus.mel")); // [frame][band], with the mean
        let mut each: Vec<f32> = (0..80).flat_map(|band| expected.rows().map(move |frame| frame[band])).collect();
        for band in each.chunks_exact_mut(speaker.len()) {
            let mean = band.iter().sum::<f32>() / band.len() as f32;
            band.iter_mut().for_each(|x| *x -= mean);
        }
        assert_close(&format!("{case}, speaker"), &each, &flat(&speaker), 80.0);
    }
}

/// Runs a network, and compares what is observed on the way.
#[track_caller]
fn check_stages(rt: &mut Runtime, golden: &Weights, case: &str, limit: f64, run: impl FnOnce(&mut Runtime)) {
    let (send, receive) = mpsc::channel();
    rt.observer = Some(Box::new(move |name, values, _| send.send((name.to_owned(), values.to_vec())).unwrap()));
    run(rt);
    rt.observer = None;
    let seen: Vec<_> = receive.iter().collect();
    assert!(seen.len() >= 5, "only {} stages", seen.len());
    for (name, values) in seen {
        assert_close(&format!("{case}, {name}"), &floats(golden, &format!("{case}.{name}")), &values, limit);
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn speech_tokens_are_the_originals() {
    let (golden, mut cloner) = (golden(), cloner(FP32));
    for case in CASES {
        let mel = tensor(&golden, &format!("{case}.prompt.mel"));
        check_stages(&mut cloner.rt, &golden, case, 70.0, |rt| {
            let prompt = cloner.tokenizer.run(rt, &mel);
            assert_eq!(prompt, tokens(&golden, &format!("{case}.voice.prompt")), "{case}");
        });
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn campplus_matches_the_original() {
    let (golden, mut cloner) = (golden(), cloner(FP32));
    for case in CASES {
        let mel = cloner.spectrograms.speaker(&mut cloner.rt, &signals(&golden, case).clip_low);
        check_stages(&mut cloner.rt, &golden, case, 70.0, |rt| {
            let speaker = cloner.campplus.run(rt, &mel);
            assert_close(case, &floats(&golden, &format!("{case}.voice.clip_speaker")), &speaker, 70.0);
        });
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn the_voice_encoder_matches_the_original() {
    let (golden, mut cloner) = (golden(), cloner(FP32));
    for case in CASES {
        let speaker = cloner.encoder.run(&mut cloner.rt, &tensor(&golden, &format!("{case}.ve.mel")));
        assert_close(case, &floats(&golden, &format!("{case}.voice.speaker")), &speaker, 90.0);
    }
}

/// The voice of the original's own signals: tokens that are the same, and how alike the speakers are.
fn compare(file: &str) -> Vec<[f64; 4]> {
    let (golden, mut cloner) = (golden(), cloner(file));
    let compared = CASES.map(|case| {
        let voice = cloner.listen(&signals(&golden, case), "original").unwrap();
        let of = |name: &str| format!("{case}.voice.{name}");
        assert_close(&format!("{case}, spectrogram"), &floats(&golden, &of("clip_mel")), &voice.clip_mel, 90.0);
        let result = [
            same(&tokens(&golden, &of("prompt")), &voice.prompt),
            same(&tokens(&golden, &of("clip")), &voice.clip),
            cosine(&floats(&golden, &of("speaker")), &voice.speaker),
            cosine(&floats(&golden, &of("clip_speaker")), &voice.clip_speaker),
        ];
        println!("{file}, {case}: {result:?}");
        result
    });
    compared.into()
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn voices_are_the_originals() {
    for [prompt, clip, speaker, clip_speaker] in compare(FP32) {
        assert_eq!((prompt, clip), (1.0, 1.0));
        assert!(speaker > 0.999 && clip_speaker > 0.999);
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn half_precision_changes_almost_nothing() {
    for [prompt, clip, speaker, clip_speaker] in compare(APPS) {
        assert!(prompt >= 0.99 && clip >= 0.99);
        assert!(speaker > 0.999 && clip_speaker > 0.999);
    }
}

/// From the recording itself, whose way to 16 kHz differs a little from the original's.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn a_recording_becomes_a_voice_file() {
    let (golden, mut cloner) = (golden(), cloner(APPS));
    for case in CASES {
        let path = temporary(&format!("{case}.cbv"));
        cloner.make_voice(&floats(&golden, &format!("{case}.recording")), 44_100, "Somebody", &path).unwrap();
        let voice = Voices::load(&path).unwrap().voice("somebody").unwrap();
        std::fs::remove_file(path).unwrap();
        let of = |name: &str| format!("{case}.voice.{name}");
        let prompt = same(&tokens(&golden, &of("prompt")), &voice.prompt);
        let clip = same(&tokens(&golden, &of("clip")), &voice.clip);
        println!("{case}: {prompt:.3} of the prompt, {clip:.3} of the clip");
        assert!(prompt > 0.9 && clip > 0.9);
        assert!(cosine(&floats(&golden, &of("speaker")), &voice.speaker) > 0.999);
        assert!(cosine(&floats(&golden, &of("clip_speaker")), &voice.clip_speaker) > 0.999);
        assert_eq!(voice.licence, "Personal: not to be shared");
    }
}

#[test]
fn names_have_to_fit_the_file() {
    for good in ["me", "Zoë", &"x".repeat(64)] {
        check_name(good).unwrap();
        let voice = Voice {
            name: good.to_owned(),
            origin: String::new(),
            licence: String::new(),
            speaker: vec![0.0; 256],
            prompt: vec![0],
            clip: vec![0; 10],
            clip_mel: vec![0.0; 20 * BANDS],
            clip_speaker: vec![0.0; 192],
        };
        let path = temporary("name.cbv");
        voice.write(&path).unwrap();
        assert_eq!(Voices::load(&path).unwrap().names(), [good]);
        std::fs::remove_file(path).unwrap();
    }
    for bad in ["", "a\nb", "a\0b", &"मे".repeat(11)] {
        assert!(check_name(bad).is_err(), "{bad:?}");
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn long_recordings_need_no_more_memory() {
    let (golden, mut cloner) = (golden(), cloner(APPS));
    let mel = tensor(&golden, "long.ve.mel");
    let repeated = |times: usize| {
        Tensor::from_rows(&crate::tensor::Scratch::new(), mel.channels(), times * mel.len(), |c, row| {
            row.chunks_exact_mut(mel.len()).for_each(|part| part.copy_from_slice(mel.row(c)));
        })
    };
    let mut peak = |times: usize| {
        cloner.rt.scratch.reset_peak();
        let speaker = cloner.encoder.run(&mut cloner.rt, &repeated(times));
        assert!(cosine(&floats(&golden, "long.voice.speaker"), &speaker) > 0.99);
        cloner.rt.scratch.peak_bytes()
    };
    assert_eq!(peak(4), peak(12));
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn a_failed_voice_leaves_no_file() {
    let (golden, mut cloner, folder) = (golden(), cloner(APPS), temporary("failed"));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("me.cbv");
    let recording = floats(&golden, "short.recording");
    let useless: [(&[f32], &str); 3] =
        [(&[0.0; 300_000], "silent"), (&recording[..44_100], "more than 5"), (&[], "more than 5")];
    for (samples, why) in useless {
        let error = cloner.make_voice(samples, 44_100, "me", &path).unwrap_err();
        assert!(matches!(&error, Error::UnusableRecording(reason) if reason.contains(why)), "{error}");
    }
    assert!(cloner.make_voice(&recording, 44_100, "", &path).is_err());
    let nowhere = folder.join("none/me.cbv");
    assert_eq!(cloner.make_voice(&recording, 44_100, "me", nowhere).unwrap_err().kind(), 2);
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0);
    // A new voice replaces the old one.
    for name in ["me", "again"] {
        cloner.make_voice(&recording, 44_100, name, &path).unwrap();
        assert_eq!(Voices::load(&path).unwrap().names(), [name]);
    }
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
    std::fs::remove_dir_all(folder).unwrap();
}

#[test]
fn useless_recordings_are_refused() {
    #[track_caller]
    fn refused(samples: &[f32], rate: u32, why: &str) {
        let error = Signals::new(samples, rate).err().expect("no error").to_string();
        assert!(error.contains(why), "{error}");
    }
    let noise: Vec<f32> =
        (0..60_000u32).map(|n| (n.wrapping_mul(2_654_435_761) >> 16) as f32 / 65_536.0 - 0.5).collect();
    assert!(Signals::new(&noise, 11_025).is_ok());
    refused(&noise, 12_000, "more than 5");
    refused(&[], 16_000, "more than 5");
    refused(&noise, 0, "sample rate");
    refused(&noise, 4_000, "sample rate");
    refused(&[0.0; 60_000], 8_000, "silent");
    let mut broken = noise;
    broken[7] = f32::NAN;
    refused(&broken, 8_000, "not finite");
}
