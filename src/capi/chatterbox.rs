//! Chatterbox Nano and Turbo, `bb_chatterbox_*` in `bokbok_chatterbox.h`.
use super::speaking::{BbWord, Latest};
use super::{accelerator, c_string, export, free, guard, into_handle, null, path, text};
use crate::chatterbox::{ChatterboxCloner, ChatterboxMethod, ChatterboxReading, ChatterboxSampling, ChatterboxTts};
use crate::error::{Error, Result};
use crate::speech::Speech;
use std::ffi::{c_char, c_int, CString};
use std::path::Path;
use std::ptr;

/// An engine, and what it is reading.
pub struct BbChatterbox {
    tts: ChatterboxTts,
    voices: Vec<CString>,
    reading: Option<ChatterboxReading>,
    latest: Latest,
    /// Why the accelerator is not in use, for the caller to look at.
    problem: Option<CString>,
}

/// `bb_chatterbox_sampling`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BbSampling {
    temperature: f32,
    top_p: f32,
    top_k: c_int,
    repetition_penalty: f32,
}

impl BbChatterbox {
    fn note_voices(&mut self) {
        self.voices = self.tts.voices().iter().map(|name| c_string(name)).collect();
    }

    fn note_problem(&mut self) {
        self.problem = self.tts.accelerator_failure().map(c_string);
    }
}

/// `None` lets the voice decide.
fn method(number: c_int) -> Result<Option<ChatterboxMethod>> {
    match number {
        0 => Ok(Some(ChatterboxMethod::Fast)),
        1 => Ok(Some(ChatterboxMethod::Balanced)),
        2 => Ok(Some(ChatterboxMethod::Original)),
        3 => Ok(None),
        _ => Err(Error::new("unknown method")),
    }
}

/// Runs `f` with the engine and returns 0, or -1 after an error.
///
/// # Safety
/// `tts` is null or an engine that nobody else uses.
unsafe fn change(tts: *mut BbChatterbox, f: impl FnOnce(&mut BbChatterbox) -> Result<()>) -> c_int {
    guard(-1, || {
        // SAFETY: by the caller.
        f(unsafe { tts.as_mut() }.ok_or_else(null)?)?;
        Ok(0)
    })
}

#[no_mangle]
pub extern "C" fn bb_chatterbox_is_supported() -> c_int {
    ChatterboxTts::is_supported().into()
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_open(model: *const c_char, n_threads: c_int) -> *mut BbChatterbox {
    guard(ptr::null_mut(), || {
        // SAFETY: by the header's contract, here and in all functions below.
        let model = unsafe { path(model) }?;
        let mut tts = ChatterboxTts::open(model)?;
        if let Some(threads) = usize::try_from(n_threads).ok().filter(|&n| n > 0) {
            tts.set_threads(threads)?;
        }
        let voices = tts.voices().iter().map(|name| c_string(name)).collect();
        Ok(into_handle(BbChatterbox { tts, voices, reading: None, latest: Latest::default(), problem: None }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_free(tts: *mut BbChatterbox) {
    // SAFETY: by the header's contract.
    unsafe { free(tts) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_set_sampling(tts: *mut BbChatterbox, sampling: *const BbSampling) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            let mut chosen = ChatterboxSampling::default();
            if let Some(sampling) = sampling.as_ref() {
                chosen.temperature = sampling.temperature;
                chosen.top_p = sampling.top_p;
                // Less than 0 is refused as 0 is.
                chosen.top_k = usize::try_from(sampling.top_k).unwrap_or(0);
                chosen.repetition_penalty = sampling.repetition_penalty;
            }
            tts.tts.set_sampling(chosen)
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_set_seed(tts: *mut BbChatterbox, seed: u64) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            tts.tts.seed(seed);
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_set_method(tts: *mut BbChatterbox, number: c_int) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            tts.tts.set_method(method(number)?);
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_set_watermark(tts: *mut BbChatterbox, on: c_int) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            tts.tts.set_watermark(on != 0);
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_set_cache_folder(tts: *mut BbChatterbox, folder: *const c_char) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            let folder = if folder.is_null() { "" } else { path(folder)? };
            tts.tts.set_cache_folder(Path::new(folder));
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_set_accelerator(tts: *mut BbChatterbox, number: c_int) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let tts = unsafe { tts.as_mut() }.ok_or_else(null)?;
        let changed = tts.tts.set_accelerator(accelerator(number)?);
        tts.note_problem();
        changed?;
        Ok(tts.tts.accelerator_in_use() as c_int)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_set_cpu_fallback(tts: *mut BbChatterbox, allowed: c_int) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        unsafe { tts.as_mut() }.ok_or_else(null)?.tts.set_cpu_fallback(allowed != 0);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_get_accelerator(tts: *const BbChatterbox) -> c_int {
    // SAFETY: by the header's contract.
    guard(-1, || Ok(unsafe { tts.as_ref() }.ok_or_else(null)?.tts.accelerator_in_use() as c_int))
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_accelerator_problem(tts: *const BbChatterbox) -> *const c_char {
    // SAFETY: by the header's contract.
    let problem = unsafe { tts.as_ref() }.and_then(|tts| tts.problem.as_ref());
    problem.map_or(ptr::null(), |problem| problem.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_voice_count(tts: *const BbChatterbox) -> c_int {
    // SAFETY: by the header's contract.
    unsafe { tts.as_ref() }.map_or(0, |tts| tts.voices.len() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_voice_name(tts: *const BbChatterbox, i: c_int) -> *const c_char {
    // SAFETY: by the header's contract.
    let tts = unsafe { tts.as_ref() };
    let name = tts.and_then(|tts| tts.voices.get(usize::try_from(i).ok()?));
    name.map_or(ptr::null(), |name| name.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_prepare(tts: *mut BbChatterbox, voice: *const c_char) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            let voice = if voice.is_null() { tts.voices[0].to_string_lossy() } else { text(voice)?.to_string_lossy() };
            tts.tts.prepare(&voice)?;
            tts.note_problem();
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_add_voice(tts: *mut BbChatterbox, voices: *const c_char) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            let added = tts.tts.add_voice(path(voices)?);
            tts.note_voices();
            added
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_remove_voice(tts: *mut BbChatterbox, name: *const c_char) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            tts.tts.remove_voice(&text(name)?.to_string_lossy())?;
            tts.note_voices();
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_make_voice(
    weights: *const c_char,
    samples: *const f32,
    n_samples: i64,
    sample_rate: c_int,
    name: *const c_char,
    file: *const c_char,
    n_threads: c_int,
) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let (weights, name, file) = unsafe { (path(weights)?, text(name)?.to_string_lossy(), path(file)?) };
        if samples.is_null() {
            return Err(null());
        }
        let count = usize::try_from(n_samples).map_err(|_| Error::new("a negative number of samples"))?;
        // SAFETY: by the header's contract.
        let samples = unsafe { std::slice::from_raw_parts(samples, count) };
        let mut cloner = ChatterboxCloner::open(weights)?;
        if let Some(threads) = usize::try_from(n_threads).ok().filter(|&n| n > 0) {
            cloner = cloner.threads(threads)?;
        }
        // No rate that is less than 0 is allowed, and neither is 0.
        cloner.make_voice(samples, u32::try_from(sample_rate).unwrap_or(0), &name, file)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_start(
    tts: *mut BbChatterbox,
    utf8_text: *const c_char,
    voice: *const c_char,
) -> c_int {
    // SAFETY: by the header's contract.
    unsafe {
        change(tts, |tts| {
            let input = text(utf8_text)?.to_string_lossy();
            let voice = if voice.is_null() { None } else { Some(text(voice)?.to_string_lossy()) };
            tts.reading = Some(tts.tts.begin(&input, voice.as_deref())?);
            tts.note_problem();
            Ok(())
        })
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_next(
    tts: *mut BbChatterbox,
    samples: *mut *const f32,
    n_samples: *mut i64,
) -> c_int {
    let publish = |speech: &[f32]| {
        // SAFETY: valid for writes by the header's contract.
        let data = unsafe { export(Some(speech), n_samples) };
        if !samples.is_null() {
            // SAFETY: as above.
            unsafe { samples.write(data) };
        }
    };
    publish(&[]);
    guard(-1, || {
        // SAFETY: by the header's contract.
        let tts = unsafe { tts.as_mut() }.ok_or_else(null)?;
        tts.latest.set(Speech::default());
        // Put back only after success, so that neither an error nor a panic is followed by more of the text.
        let Some(mut reading) = tts.reading.take() else { return Ok(0) };
        let Some(piece) = reading.next(&mut tts.tts) else { return Ok(0) };
        tts.note_problem();
        tts.latest.set(piece?.speech);
        tts.reading = Some(reading);
        publish(tts.latest.samples());
        Ok(1)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_chatterbox_words(tts: *const BbChatterbox, n_words: *mut c_int) -> *const BbWord {
    // SAFETY: by the header's contract.
    let tts = unsafe { tts.as_ref() };
    // SAFETY: by the header's contract.
    unsafe { export(tts.map(|tts| tts.latest.words()), n_words) }
}

#[cfg(test)]
mod tests {
    use super::super::bb_last_error_kind;
    use super::super::tests::last_error;
    use super::*;
    use std::path::PathBuf;

    const TEXT: &std::ffi::CStr = c"The rain had stopped by noon. Nobody in the village had expected that, least of all the \
        old fisherman. He put down his cup, looked at the sky for a long time, and smiled. Then he went to get his boat. \
        It took him an hour to reach the harbour, and by then half of the village was already there, waiting for him.";

    fn model() -> PathBuf {
        let default = || PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models"));
        std::env::var_os("BB_MODELS").map_or_else(default, PathBuf::from).join("chatterbox_nano")
    }

    /// An engine that is freed at the end.
    struct Handle(*mut BbChatterbox);

    impl Handle {
        fn new() -> Self {
            // SAFETY: a valid path.
            let tts = unsafe { bb_chatterbox_open(c_string(model().to_str().unwrap()).as_ptr(), 0) };
            assert!(!tts.is_null(), "{}", last_error());
            Self(tts)
        }

        fn start(&self, text: &std::ffi::CStr) -> c_int {
            // SAFETY: alive.
            unsafe { bb_chatterbox_start(self.0, text.as_ptr(), ptr::null()) }
        }

        /// The status, the samples, and from and until which byte and sample each word goes.
        fn next(&self) -> (c_int, Vec<f32>, Vec<[i64; 4]>) {
            let (mut samples, mut count, mut n_words) = (ptr::null(), -1, -1);
            // SAFETY: alive, and all is copied before the next call.
            unsafe {
                let status = bb_chatterbox_next(self.0, &mut samples, &mut count);
                assert_eq!(samples.is_null(), count == 0);
                let samples = if count > 0 { std::slice::from_raw_parts(samples, count as usize) } else { &[] };
                let words = bb_chatterbox_words(self.0, &mut n_words);
                let words = if n_words > 0 { std::slice::from_raw_parts(words, n_words as usize) } else { &[] };
                let words = words.iter().map(|w| [w.text_start, w.text_end, w.start, w.end]).collect();
                (status, samples.to_vec(), words)
            }
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: freed once.
            unsafe { bb_chatterbox_free(self.0) }
        }
    }

    #[test]
    fn null_is_an_error() {
        let none: *mut BbChatterbox = ptr::null_mut();
        // SAFETY: null is allowed everywhere.
        unsafe {
            assert!(bb_chatterbox_open(ptr::null(), 0).is_null());
            assert!(last_error().contains("null"));
            assert_eq!(bb_chatterbox_next(none, ptr::null_mut(), ptr::null_mut()), -1);
            assert_eq!(bb_chatterbox_start(none, c"Hi.".as_ptr(), ptr::null()), -1);
            assert_eq!((bb_chatterbox_set_method(none, 0), bb_chatterbox_set_watermark(none, 0)), (-1, -1));
            assert_eq!((bb_chatterbox_set_accelerator(none, 0), bb_chatterbox_get_accelerator(none)), (-1, -1));
            assert_eq!(bb_chatterbox_set_cpu_fallback(none, 1), -1);
            assert_eq!(bb_chatterbox_set_cache_folder(none, ptr::null()), -1);
            assert_eq!(bb_chatterbox_prepare(none, ptr::null()), -1);
            assert_eq!((bb_chatterbox_set_sampling(none, ptr::null()), bb_chatterbox_set_seed(none, 1)), (-1, -1));
            assert_eq!(bb_chatterbox_add_voice(none, c"me.cbv".as_ptr()), -1);
            assert_eq!(bb_chatterbox_remove_voice(none, c"me".as_ptr()), -1);
            let (weights, sample) = (c"none.ktw".as_ptr(), [0.0_f32]);
            let make =
                |weights, samples, n, name, file| bb_chatterbox_make_voice(weights, samples, n, 16_000, name, file, 0);
            let (me, file) = (c"me".as_ptr(), c"me.cbv".as_ptr());
            assert_eq!(make(ptr::null(), sample.as_ptr(), 1, me, file), -1);
            assert_eq!(make(weights, ptr::null(), 1, me, file), -1);
            assert_eq!(make(weights, sample.as_ptr(), 1, ptr::null(), file), -1);
            assert_eq!(make(weights, sample.as_ptr(), 1, me, ptr::null()), -1);
            assert!(last_error().contains("null"));
            assert_eq!(make(weights, sample.as_ptr(), -1, me, file), -1);
            assert!(last_error().contains("negative"));
            assert_eq!((make(weights, sample.as_ptr(), 1, me, file), bb_last_error_kind()), (-1, 2));
            assert_eq!(bb_chatterbox_voice_count(none), 0);
            assert!(bb_chatterbox_voice_name(none, 0).is_null() && bb_chatterbox_accelerator_problem(none).is_null());
            assert!(bb_chatterbox_words(none, ptr::null_mut()).is_null());
            bb_chatterbox_free(none);
        }
    }

    #[test]
    fn the_header_has_the_numbers_and_functions_of_the_library() {
        let header = include_str!("../../include/bokbok_chatterbox.h");
        for (name, expected) in [
            ("BB_CHATTERBOX_FAST", Some(ChatterboxMethod::Fast)),
            ("BB_CHATTERBOX_BALANCED", Some(ChatterboxMethod::Balanced)),
            ("BB_CHATTERBOX_ORIGINAL", Some(ChatterboxMethod::Original)),
            ("BB_CHATTERBOX_AUTO", None),
        ] {
            let line = header.lines().find_map(|line| line.strip_prefix("#define ")?.strip_prefix(name)).unwrap();
            let number = line.split_whitespace().next().unwrap().parse().unwrap();
            assert_eq!(method(number).unwrap(), expected);
        }
        assert!(method(4).is_err());
        let names = |text: &str, before: &str| {
            let ends = text.match_indices(before).map(|(at, _)| &text[at + before.len()..]);
            let mut names: Vec<_> = ends.map(|rest| rest.split('(').next().unwrap().to_owned()).collect();
            names.sort_unstable();
            names
        };
        let declared = header.lines().filter(|line| line.starts_with("BB_API")).collect::<Vec<_>>().join("\n");
        let defined = names(include_str!("chatterbox.rs"), "extern \"C\" fn bb_chatterbox_");
        // The string above is not a function.
        let defined: Vec<_> = defined.into_iter().filter(|name| !name.contains('"')).collect();
        // `bb_chatterbox_sampling*` is a type.
        let mut declared = names(&declared, " bb_chatterbox_");
        declared.retain(|name| !name.contains('*'));
        assert_eq!(declared, defined);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn speaks_as_the_rust_interface_does() {
        let tts = Handle::new();
        let mut expected = ChatterboxTts::open(model()).unwrap();
        for text in [TEXT, c"\u{1f642}", c"caf\xff \u{1f642} there."] {
            assert_eq!(tts.start(text), 0, "{}", last_error());
            let input = text.to_string_lossy();
            for speech in expected.stream(&input, None).unwrap() {
                let speech = speech.unwrap();
                let (status, samples, words) = tts.next();
                assert_eq!(status, 1, "{}", last_error());
                assert!(samples == speech.samples());
                let place = |word: &crate::speech::Word| {
                    let (source, samples) = (word.source(), word.samples());
                    [source.start, source.end, samples.start, samples.end].map(|x| x as i64)
                };
                assert_eq!(words, speech.words().iter().map(place).collect::<Vec<_>>());
            }
            for _ in 0..2 {
                assert_eq!(tts.next(), (0, Vec::new(), Vec::new()), "the end");
            }
        }
        for silent in [c"", c" \n "] {
            assert_eq!(tts.start(silent), 0);
            assert_eq!(tts.next().0, 0);
        }
    }

    /// An app that asks for the mark must not get speech without it, nor the other way round.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_watermark_switch_has_the_right_direction() {
        let tts = Handle::new();
        for on in [false, true] {
            // SAFETY: alive.
            assert_eq!(unsafe { bb_chatterbox_set_watermark(tts.0, on.into()) }, 0);
            assert_eq!(tts.start(c"Hi."), 0);
            let mut expected = ChatterboxTts::open(model()).unwrap().watermark(on);
            let expected = expected.stream("Hi.", None).unwrap().next().unwrap().unwrap();
            assert!(tts.next().1 == expected.samples(), "{on}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_newer_text_and_every_setting_end_the_text() {
        let tts = Handle::new();
        let folder = c_string(std::env::temp_dir().join("bokbok-chatterbox-capi").to_str().unwrap());
        assert_eq!(tts.start(c"Hi."), 0);
        let hi = tts.next();
        // SAFETY: alive in all of them.
        let settings: [&dyn Fn() -> c_int; 3] = unsafe {
            [&|| bb_chatterbox_set_method(tts.0, 1), &|| bb_chatterbox_set_watermark(tts.0, 1), &|| {
                bb_chatterbox_set_cache_folder(tts.0, folder.as_ptr())
            }]
        };
        for (i, set) in settings.iter().enumerate() {
            assert_eq!(tts.start(TEXT), 0);
            assert_eq!(tts.next().0, 1);
            assert_eq!(set(), 0, "{i}: {}", last_error());
            assert_eq!(tts.next().0, 0, "{i}");
        }
        // Another accelerator does not.
        assert_eq!((tts.start(TEXT), tts.next().0), (0, 1));
        // SAFETY: alive.
        assert_eq!(unsafe { bb_chatterbox_set_accelerator(tts.0, 0) }, 0);
        assert_eq!(tts.next().0, 1);
        assert_eq!((tts.start(TEXT), tts.next().0), (0, 1));
        assert_eq!(tts.start(c"Hi."), 0);
        assert!(tts.next() == hi);
        // Those that are refused change nothing. The engine is freed in the middle of this text.
        assert_eq!((tts.start(TEXT), tts.next().0), (0, 1));
        // SAFETY: alive.
        unsafe {
            assert_eq!(bb_chatterbox_start(tts.0, c"Hi.".as_ptr(), c"nobody".as_ptr()), -1);
            assert_eq!(bb_last_error_kind(), 4);
            assert_eq!(bb_chatterbox_start(tts.0, ptr::null(), ptr::null()), -1);
            assert_eq!((bb_chatterbox_set_method(tts.0, 4), bb_chatterbox_set_accelerator(tts.0, 2)), (-1, -1));
            assert_eq!(bb_chatterbox_prepare(tts.0, c"nobody".as_ptr()), -1);
            assert_eq!(bb_chatterbox_prepare(tts.0, ptr::null()), 0);
            assert_eq!(bb_chatterbox_voice_count(tts.0), 1);
            let name = std::ffi::CStr::from_ptr(bb_chatterbox_voice_name(tts.0, 0));
            assert_eq!(name, c"original");
            assert!(bb_chatterbox_voice_name(tts.0, 1).is_null());
        }
        assert_eq!(tts.next().0, 1);
        let _ = std::fs::remove_dir_all(folder.to_str().unwrap());
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_recording_becomes_a_voice_that_speaks() {
        let golden = crate::weights::Weights::open(model().with_file_name("chatterbox_nano_clone_golden.ktw")).unwrap();
        let count = golden.shape("short.recording").unwrap().iter().product();
        let recording = golden.f32("short.recording", count).unwrap();
        let weights = c_string(model().with_file_name("chatterbox_nano_clone.ktw").to_str().unwrap());
        let file = std::env::temp_dir().join(format!("bokbok-chatterbox-capi-{}.cbv", std::process::id()));
        let path = c_string(file.to_str().unwrap());
        let make = |count: usize| {
            // SAFETY: valid pointers, and no more samples than there are.
            unsafe {
                let samples = recording[..count].as_ptr();
                bb_chatterbox_make_voice(
                    weights.as_ptr(),
                    samples,
                    count as i64,
                    44_100,
                    c"Me".as_ptr(),
                    path.as_ptr(),
                    0,
                )
            }
        };
        assert_eq!((make(44_100), bb_last_error_kind()), (-1, 7), "{}", last_error());
        assert_eq!(make(count), 0, "{}", last_error());
        let tts = Handle::new();
        let calm = BbSampling { temperature: 0.5, top_p: 0.9, top_k: 50, repetition_penalty: 1.1 };
        // SAFETY: alive.
        unsafe {
            assert_eq!(bb_chatterbox_add_voice(tts.0, path.as_ptr()), 0, "{}", last_error());
            std::fs::remove_file(&file).unwrap();
            assert_eq!(bb_chatterbox_voice_count(tts.0), 2);
            assert_eq!(std::ffi::CStr::from_ptr(bb_chatterbox_voice_name(tts.0, 1)), c"Me");
            let speak = || {
                assert_eq!(bb_chatterbox_start(tts.0, c"Hi there.".as_ptr(), c"me".as_ptr()), 0);
                tts.next()
            };
            let usual = speak();
            assert!(usual.0 == 1 && usual == speak());
            assert_eq!(bb_chatterbox_set_seed(tts.0, 3), 0);
            assert!(usual != speak());
            assert_eq!((bb_chatterbox_set_seed(tts.0, 0), bb_chatterbox_set_sampling(tts.0, &calm)), (0, 0));
            assert!(usual != speak());
            for wrong in [BbSampling { top_k: -1, ..calm }, BbSampling { temperature: 0.0, ..calm }] {
                assert_eq!(bb_chatterbox_set_sampling(tts.0, &wrong), -1);
            }
            assert_eq!(bb_chatterbox_set_sampling(tts.0, ptr::null()), 0);
            assert!(usual == speak());
            assert_eq!(bb_chatterbox_remove_voice(tts.0, c"ME".as_ptr()), 0);
            assert_eq!(bb_chatterbox_voice_count(tts.0), 1);
            assert_eq!((bb_chatterbox_remove_voice(tts.0, c"me".as_ptr()), bb_last_error_kind()), (-1, 4));
            assert_eq!((bb_chatterbox_add_voice(tts.0, path.as_ptr()), bb_last_error_kind()), (-1, 2));
        }
    }

    /// Whatever the machine has: one of the two, and a reason if it is not the one that was asked for.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_gpu_that_is_missing_has_a_reason() {
        #[cfg(gpu)]
        let _shared = crate::accel::tests::share_gpu();
        let tts = Handle::new();
        // SAFETY: alive.
        unsafe {
            assert!(bb_chatterbox_accelerator_problem(tts.0).is_null());
            if bb_chatterbox_set_accelerator(tts.0, 1) < 0 {
                assert_eq!(bb_last_error_kind(), 8);
                assert!(!bb_chatterbox_accelerator_problem(tts.0).is_null());
                assert!(bb_chatterbox_start(tts.0, c"Hi.".as_ptr(), ptr::null()) < 0 && bb_last_error_kind() == 8);
            }
            assert_eq!(bb_chatterbox_set_cpu_fallback(tts.0, 1), 0);
            let in_use = bb_chatterbox_set_accelerator(tts.0, 1);
            assert_eq!(bb_chatterbox_get_accelerator(tts.0), in_use);
            assert_eq!(bb_chatterbox_accelerator_problem(tts.0).is_null(), in_use == 1);
            assert_eq!((tts.start(c"Hi."), tts.next().0), (0, 1));
            assert_eq!(bb_chatterbox_set_accelerator(tts.0, 0), 0);
            assert!(bb_chatterbox_accelerator_problem(tts.0).is_null());
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_cut_off_file_is_damaged() {
        let folder = std::env::temp_dir().join(format!("bokbok-chatterbox-cut-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for suffix in ["ktw", "cbv"] {
            let file = std::fs::read(model().with_extension(suffix)).unwrap();
            std::fs::write(folder.join("nano").with_extension(suffix), &file[..file.len() / 2]).unwrap();
        }
        // SAFETY: a valid path.
        let tts = unsafe { bb_chatterbox_open(c_string(folder.join("nano").to_str().unwrap()).as_ptr(), 0) };
        std::fs::remove_dir_all(folder).unwrap();
        assert!(tts.is_null());
        assert_eq!(bb_last_error_kind(), 3, "{}", last_error());
    }
}
