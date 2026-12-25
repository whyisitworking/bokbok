//! The simple API, `bb_tts_*`: an engine that turns text into speech.
use super::{accelerator, c_string, export, free, guard, into_handle, null, path, precision, text};
use crate::accel::Accelerator;
use crate::tts::{BokbokTts, Reading, Speech, Utterance};
use std::ffi::{c_char, c_int, CString};
use std::ptr;

/// An engine, and what it is reading.
pub struct BbTts {
    tts: BokbokTts,
    voices: Vec<CString>,
    reading: Option<Reading>,
    /// The latest piece, which the caller may still be looking at.
    speech: Speech,
    /// Its words, whose texts are in `word_texts`.
    words: Vec<BbWord>,
    word_texts: Vec<CString>,
}

impl BbTts {
    fn set_speech(&mut self, speech: Speech) {
        self.words.clear();
        self.word_texts = speech.words().iter().map(|word| c_string(word.text())).collect();
        self.words.extend(speech.words().iter().zip(&self.word_texts).map(|(word, text)| {
            let (source, samples) = (word.source(), word.samples());
            BbWord {
                text: text.as_ptr(),
                text_start: source.start as i64,
                text_end: source.end as i64,
                start: samples.start as i64,
                end: samples.end as i64,
            }
        }));
        self.speech = speech;
    }
}

/// `bb_word` in the header.
#[repr(C)]
pub struct BbWord {
    text: *const c_char,
    text_start: i64,
    text_end: i64,
    start: i64,
    end: i64,
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_open(model: *const c_char, n_threads: c_int) -> *mut BbTts {
    guard(ptr::null_mut(), || {
        // SAFETY: by the header's contract, here and in all functions below.
        let model = unsafe { path(model) }?;
        let mut options = BokbokTts::builder();
        if let Some(threads) = usize::try_from(n_threads).ok().filter(|&n| n > 0) {
            options = options.threads(threads);
        }
        let tts = options.open(model)?;
        let voices = tts.voices().names().map(c_string).collect();
        Ok(into_handle(BbTts {
            tts,
            voices,
            reading: None,
            speech: Speech::default(),
            words: Vec::new(),
            word_texts: Vec::new(),
        }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_free(tts: *mut BbTts) {
    // SAFETY: by the header's contract.
    unsafe { free(tts) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_set_precision(tts: *mut BbTts, mode: c_int) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let tts = unsafe { tts.as_mut() }.ok_or_else(null)?;
        let precision = precision(mode)?;
        // What was worked out ahead belongs to the old precision.
        tts.reading = None;
        tts.tts.set_precision(precision);
        Ok(tts.tts.precision() as c_int)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_set_accelerator(tts: *mut BbTts, number: c_int) -> c_int {
    let mut in_use = -1;
    guard((), || {
        // SAFETY: by the header's contract.
        let tts = unsafe { tts.as_mut() }.ok_or_else(null)?;
        let wanted = accelerator(number)?;
        // Known by now, whatever comes of it: the CPU can always be used.
        in_use = Accelerator::Cpu as c_int;
        tts.tts.set_accelerator(wanted)?;
        in_use = wanted as c_int;
        Ok(())
    });
    in_use
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_get_accelerator(tts: *const BbTts) -> c_int {
    // SAFETY: by the header's contract.
    guard(-1, || Ok(unsafe { tts.as_ref() }.ok_or_else(null)?.tts.accelerator() as c_int))
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_voice_count(tts: *const BbTts) -> c_int {
    // SAFETY: by the header's contract.
    unsafe { tts.as_ref() }.map_or(0, |tts| tts.voices.len() as c_int)
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_voice_name(tts: *const BbTts, i: c_int) -> *const c_char {
    // SAFETY: by the header's contract.
    let tts = unsafe { tts.as_ref() };
    let name = tts.and_then(|tts| tts.voices.get(usize::try_from(i).ok()?));
    name.map_or(ptr::null(), |name| name.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_start(
    tts: *mut BbTts,
    utf8_text: *const c_char,
    voice: *const c_char,
    speed: f32,
) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let (tts, input) = unsafe { (tts.as_mut().ok_or_else(null)?, text(utf8_text)?) };
        let mut utterance = Utterance::new(input.to_string_lossy()).speed(speed);
        if !voice.is_null() {
            // SAFETY: by the header's contract.
            utterance = utterance.voice(unsafe { text(voice) }?.to_string_lossy());
        }
        tts.reading = Some(Reading::new(utterance, tts.tts.voices())?);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_next(tts: *mut BbTts, samples: *mut *const f32, n_samples: *mut i64) -> c_int {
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
        tts.set_speech(Speech::default());
        // Put back only after success, so that neither an error nor a panic is followed by more of the text.
        let Some(mut reading) = tts.reading.take() else { return Ok(0) };
        let Some(speech) = reading.next(&mut tts.tts) else { return Ok(0) };
        tts.set_speech(speech?);
        tts.reading = Some(reading);
        publish(tts.speech.samples());
        Ok(1)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_tts_words(tts: *const BbTts, n_words: *mut c_int) -> *const BbWord {
    // SAFETY: by the header's contract.
    let tts = unsafe { tts.as_ref() };
    // SAFETY: by the header's contract.
    unsafe { export(tts.map(|tts| &tts.words[..]), n_words) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capi::bb_last_error_kind;
    use crate::capi::tests::{last_error, PICO};
    use crate::testing::models_with;
    use std::ffi::CStr;

    #[test]
    fn null_handles_are_errors() {
        // SAFETY: null is allowed everywhere.
        unsafe {
            assert!(bb_tts_open(ptr::null(), 2).is_null());
            assert!(last_error().contains("null"));
            assert_eq!(bb_tts_next(ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1);
            assert_eq!(bb_tts_start(ptr::null_mut(), c"Hi.".as_ptr(), ptr::null(), 1.0), -1);
            assert_eq!((bb_tts_set_accelerator(ptr::null_mut(), 1), bb_tts_get_accelerator(ptr::null())), (-1, -1));
            bb_tts_free(ptr::null_mut());
        }
    }

    #[test]
    fn a_model_without_a_valid_sound_is_a_damaged_file() {
        let Some(models) = models_with(&PICO) else { return };
        let folder = std::env::temp_dir().join(format!("bokbok-damaged-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for name in PICO {
            let mut file = std::fs::read(models.join(name)).unwrap();
            if name == "pico.ktw" {
                let half = file.len() / 2;
                file[half..].fill(0); // the header is good, so it opens
            }
            std::fs::write(folder.join(name), file).unwrap();
        }
        let model = c_string(folder.join("pico").to_str().unwrap());
        let (mut samples, mut count) = (ptr::null(), 0);
        // SAFETY: the engine is alive until it is freed.
        let (status, kind, error) = unsafe {
            let tts = bb_tts_open(model.as_ptr(), 2);
            assert!(!tts.is_null(), "{}", last_error());
            assert_eq!(bb_tts_start(tts, c"Hi.".as_ptr(), ptr::null(), 1.0), 0);
            let status = bb_tts_next(tts, &mut samples, &mut count);
            let (kind, error) = (bb_last_error_kind(), last_error());
            assert_eq!(bb_tts_next(tts, &mut samples, &mut count), 0, "the error has ended the text");
            bb_tts_free(tts);
            (status, kind, error)
        };
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!((status, kind), (-1, 3));
        assert!(error.ends_with("pico.ktw: the model made no valid sound"), "{error}");
    }

    #[test]
    fn speaks_a_text_through_the_simple_api() {
        let Some(models) = models_with(&PICO) else { return };
        let model = models.join("pico").to_str().unwrap().to_owned();
        let mut expected = BokbokTts::open(&model).unwrap();
        let expected = expected.synthesize(Utterance::new("Hello. Is it you?").voice("otis")).unwrap();
        let model = c_string(&model);
        let (mut samples, mut count) = (ptr::null(), 0);
        // SAFETY: the engine is alive, and the samples are read before the next call.
        unsafe {
            let tts = bb_tts_open(model.as_ptr(), 0);
            assert!(!tts.is_null(), "{}", last_error());
            assert_eq!(bb_tts_next(tts, &mut samples, &mut count), 0, "nothing to say yet");
            assert_eq!(bb_tts_start(tts, c"Hi.".as_ptr(), c"nobody".as_ptr(), 1.0), -1);
            assert_eq!(last_error(), "bokbok: no voice \"nobody\"");
            assert_eq!(bb_last_error_kind(), 4);
            assert_eq!(bb_tts_start(tts, c"Hi.".as_ptr(), ptr::null(), 9.0), -1);
            assert_eq!(bb_last_error_kind(), 5);
            assert_eq!(bb_tts_start(tts, c"Hello. Is it you?".as_ptr(), c"OTIS".as_ptr(), 1.0), 0);
            assert_eq!(bb_tts_next(tts, &mut samples, &mut count), 1);
            let mut n_words = 0;
            let words = std::slice::from_raw_parts(bb_tts_words(tts, &mut n_words), 4);
            assert_eq!(n_words, 4);
            assert_eq!(CStr::from_ptr(words[0].text), c"Hello.");
            assert_eq!((words[3].text_start, words[3].text_end), (13, 17));
            assert!(words.iter().all(|word| 0 <= word.start && word.start < word.end && word.end <= count));
            assert!(std::slice::from_raw_parts(samples, count as usize) == expected.samples());
            assert_eq!(bb_tts_next(tts, &mut samples, &mut count), 0);
            assert!(samples.is_null() && count == 0);
            assert!(!bb_tts_voice_name(tts, 0).is_null() && bb_tts_voice_name(tts, bb_tts_voice_count(tts)).is_null());
            assert_eq!((bb_tts_set_precision(tts, 0), bb_tts_set_precision(tts, 3)), (0, -1));
            bb_tts_free(tts);
        }
    }

    #[test]
    fn the_accelerator_can_change_in_the_middle_of_a_text() {
        #[cfg(any(feature = "vulkan", all(feature = "metal", target_os = "macos")))]
        let _shared = crate::accel::tests::share_gpu();
        let Some(models) = models_with(&PICO) else { return };
        let path = c_string(models.join("pico").to_str().unwrap());
        // SAFETY: the engine is alive until freed.
        unsafe {
            let required = std::env::var_os("BB_REQUIRE_GPU").is_some();
            let tts = bb_tts_open(path.as_ptr(), 2);
            assert!(!tts.is_null(), "{}", last_error());
            assert_eq!(bb_tts_get_accelerator(tts), 0, "the default");
            for unknown in [-1, 2, c_int::MAX] {
                assert_eq!(bb_tts_set_accelerator(tts, unknown), -1);
                assert_eq!(last_error(), "bokbok: unknown accelerator");
                assert_eq!(bb_tts_get_accelerator(tts), 0, "unchanged");
            }
            let text = c_string(&"One more sentence about the kitten and the moon. ".repeat(40));
            assert_eq!(bb_tts_start(tts, text.as_ptr(), ptr::null(), 1.0), 0);
            let (mut samples, mut count, mut pieces) = (ptr::null(), 0, 0);
            loop {
                let wanted = [1, 0, 1, 1][pieces % 4];
                let in_use = bb_tts_set_accelerator(tts, wanted);
                assert!(in_use == wanted || !required && in_use == 0 && !last_error().is_empty(), "{}", last_error());
                assert_eq!(bb_tts_get_accelerator(tts), in_use);
                match bb_tts_next(tts, &mut samples, &mut count) {
                    1 => assert!(count > 24_000),
                    end => break assert_eq!(end, 0, "{}", last_error()),
                }
                assert_eq!(bb_tts_get_accelerator(tts), in_use, "failed on the way");
                pieces += 1;
            }
            assert!(pieces >= 4, "{pieces} pieces");
            bb_tts_free(tts);
        }
    }
}
