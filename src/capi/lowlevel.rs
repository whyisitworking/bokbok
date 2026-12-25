//! The parts behind the simple API, for tokens of one's own: `bokbok_lowlevel.h`.
use super::{c_string, export, free, guard, into_handle, null, path, precision, slice, text};
use crate::audio;
use crate::check;
use crate::cpu;
use crate::error::{Error, Result};
use crate::model::{Model, STYLE_LEN};
use crate::synthesizer::{Audio, Chunk, Synthesizer};
use crate::tts::DEFAULT_THREADS;
use crate::voices::Voices;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_void, CString};
use std::ptr;
use std::sync::Arc;

pub struct BbModel(Arc<Model>);

/// A context. Callbacks hold a pointer to it while a synthesis is running on it, so nothing here may borrow it
/// as a whole: [`enter`] lends out the synthesizer to one call at a time, and the audio is borrowed by itself.
pub struct BbCtx {
    busy: Cell<bool>,
    synthesizer: Synthesizer,
    /// The latest result.
    audio: Audio,
}

/// A context's synthesizer, for the duration of one call.
pub(super) struct Entered<'a> {
    busy: &'a Cell<bool>,
    pub(super) synthesizer: &'a mut Synthesizer,
}

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        self.busy.set(false);
    }
}

/// Fails if a call on this context is already running, which means that a callback made this one.
pub(super) unsafe fn enter<'a>(ctx: *mut BbCtx) -> Result<Entered<'a>> {
    check!(!ctx.is_null(), "null argument");
    // SAFETY: not null, and alive by the header's contract.
    let busy = unsafe { &(*ctx).busy };
    check!(!busy.replace(true), "a callback may only call bb_wav and bb_durations on its context");
    // SAFETY: as above, and `busy` was clear, so nobody else has borrowed the synthesizer.
    Ok(Entered { busy, synthesizer: unsafe { &mut (*ctx).synthesizer } })
}

pub struct BbVoices {
    voices: Voices,
    names: Vec<CString>,
}

type AudioCallback = unsafe extern "C" fn(user: *mut c_void, chunk: c_int) -> c_int;

unsafe fn chunk<'a>(tokens: *const i32, count: c_int, style: *const f32) -> Result<Chunk<'a>> {
    // SAFETY: `style` points to STYLE_LEN floats by the header's contract; passed on for `tokens`.
    let (tokens, style) = unsafe { (slice(tokens, count)?, style.cast::<[f32; STYLE_LEN]>().as_ref()) };
    Ok(Chunk { tokens, style: style.ok_or_else(null)? })
}

// ---- model and context ----

#[no_mangle]
pub unsafe extern "C" fn bb_model_load(ktw_path: *const c_char) -> *mut BbModel {
    // SAFETY: by the header's contract, here and in all functions below.
    guard(ptr::null_mut(), || Ok(into_handle(BbModel(Arc::new(Model::load(unsafe { path(ktw_path) }?)?)))))
}

#[no_mangle]
pub unsafe extern "C" fn bb_model_free(model: *mut BbModel) {
    // SAFETY: by the header's contract.
    unsafe { free(model) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_new(model: *mut BbModel, n_threads: c_int) -> *mut BbCtx {
    guard(ptr::null_mut(), || {
        // SAFETY: by the header's contract.
        let model = unsafe { model.as_ref() }.ok_or_else(null)?;
        let threads = usize::try_from(n_threads).ok().filter(|&n| n > 0).unwrap_or(DEFAULT_THREADS);
        let mut synthesizer = Synthesizer::new(Arc::clone(&model.0), threads)?;
        let option = |name| std::env::var(name).ok();
        if let Some(precision) = option("BB_PRECISION") {
            synthesizer.set_precision(precision.parse()?);
        }
        if let Some(accelerator) = option("BB_ACCELERATOR") {
            synthesizer.set_accelerator(accelerator.parse()?)?;
        }
        if let Some(overlap) = option("BB_PIPELINE") {
            synthesizer.set_overlap(overlap != "0");
        }
        Ok(into_handle(BbCtx { busy: Cell::new(false), synthesizer, audio: Audio::default() }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_free(ctx: *mut BbCtx) {
    // SAFETY: by the header's contract.
    unsafe { free(ctx) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_peak_scratch_bytes(ctx: *const BbCtx) -> usize {
    // SAFETY: by the header's contract, here and below.
    guard(0, || Ok(unsafe { enter(ctx.cast_mut()) }?.synthesizer.peak_bytes()))
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_set_precision(ctx: *mut BbCtx, mode: c_int) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let ctx = unsafe { enter(ctx) }?;
        ctx.synthesizer.set_precision(precision(mode)?);
        Ok(ctx.synthesizer.precision() as c_int)
    })
}

#[no_mangle]
pub extern "C" fn bb_fp16_supported() -> c_int {
    c_int::from(cpu::has_fp16())
}

#[no_mangle]
pub extern "C" fn bb_i8mm_supported() -> c_int {
    c_int::from(cpu::has_i8mm())
}

#[no_mangle]
pub unsafe extern "C" fn bb_set_seed(ctx: *mut BbCtx, seed: u64) {
    guard((), || {
        // SAFETY: by the header's contract.
        unsafe { enter(ctx) }?.synthesizer.set_seed(seed);
        Ok(())
    });
}

// ---- synthesis ----

#[no_mangle]
pub unsafe extern "C" fn bb_synthesize(
    ctx: *mut BbCtx,
    tokens: *const i32,
    n_tokens: c_int,
    style: *const f32,
    speed: f32,
) -> i64 {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let entered = unsafe { enter(ctx) }?;
        // SAFETY: nothing borrows the audio for longer than a call, and none is running. Cleared first, so that a
        // failure does not leave the previous result behind.
        unsafe { (*ctx).audio = Audio::default() };
        // SAFETY: by the header's contract.
        let audio = entered.synthesizer.synthesize(unsafe { chunk(tokens, n_tokens, style) }?, speed)?;
        let samples = audio.samples.len();
        // SAFETY: as above.
        unsafe { (*ctx).audio = audio };
        Ok(samples as i64)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_synthesize_batch(
    ctx: *mut BbCtx,
    n_chunks: c_int,
    tokens: *const *const i32,
    n_tokens: *const c_int,
    styles: *const *const f32,
    speed: f32,
    on_audio: Option<AudioCallback>,
    user: *mut c_void,
) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let entered = unsafe { enter(ctx) }?;
        // SAFETY: nothing borrows the audio for longer than a call, and none is running while this does.
        let publish = |audio| unsafe { (*ctx).audio = audio };
        publish(Audio::default());
        let on_audio = on_audio.ok_or_else(null)?;
        // SAFETY: by the header's contract.
        let (tokens, counts, styles) =
            unsafe { (slice(tokens, n_chunks)?, slice(n_tokens, n_chunks)?, slice(styles, n_chunks)?) };
        let chunks = tokens.iter().zip(counts).zip(styles);
        // SAFETY: by the header's contract.
        let chunks = chunks.map(|((&tokens, &count), &style)| unsafe { chunk(tokens, count, style) });
        let chunks: Vec<_> = chunks.collect::<Result<_>>()?;
        let delivered = entered.synthesizer.synthesize_batch(&chunks, speed, |i, audio| {
            publish(audio);
            // SAFETY: the callback is the caller's, called as the header promises.
            unsafe { on_audio(user, i as c_int) != 0 }
        });
        if delivered.is_err() {
            publish(Audio::default());
        }
        Ok(delivered? as c_int)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_wav(ctx: *const BbCtx, n_samples: *mut i64) -> *const f32 {
    // SAFETY: by the header's contract. Borrows only the audio, since this may run inside a batch callback.
    let audio = if ctx.is_null() { None } else { Some(unsafe { &(*ctx).audio }) };
    // SAFETY: by the header's contract.
    unsafe { export(audio.map(|audio| &*audio.samples), n_samples) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_durations(ctx: *const BbCtx, n_tokens: *mut c_int) -> *const i32 {
    // SAFETY: as in `bb_wav`.
    let audio = if ctx.is_null() { None } else { Some(unsafe { &(*ctx).audio }) };
    // SAFETY: by the header's contract.
    unsafe { export(audio.map(|audio| &*audio.durations), n_tokens) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_postprocess(
    wav: *const f32,
    n: i64,
    durations: *const i32,
    n_tokens: c_int,
    keep_start: c_int,
    out: *mut f32,
) -> i64 {
    let Some(n) = usize::try_from(n).ok().filter(|&n| n > 0) else { return 0 };
    if wav.is_null() || out.is_null() || durations.is_null() || n_tokens <= 0 {
        return 0;
    }
    guard(0, || {
        // SAFETY: both have room for `n` samples by the header's contract; `copy` allows them to be the same.
        let (samples, durations) = unsafe {
            ptr::copy(wav, out, n);
            (std::slice::from_raw_parts_mut(out, n), slice(durations, n_tokens)?)
        };
        let speech = audio::postprocess(samples, durations, keep_start != 0);
        samples.copy_within(speech.clone(), 0);
        Ok(speech.len() as i64)
    })
}

// ---- voices ----

#[no_mangle]
pub unsafe extern "C" fn bb_voices_load(ktv_path: *const c_char) -> *mut BbVoices {
    guard(ptr::null_mut(), || {
        // SAFETY: by the header's contract.
        let voices = Voices::load(unsafe { path(ktv_path) }?)?;
        let names = voices.names().map(c_string).collect();
        Ok(into_handle(BbVoices { voices, names }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_voices_free(voices: *mut BbVoices) {
    // SAFETY: by the header's contract.
    unsafe { free(voices) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_voices_name(voices: *const BbVoices, i: c_int) -> *const c_char {
    guard(ptr::null(), || {
        // SAFETY: by the header's contract.
        let voices = unsafe { voices.as_ref() }.ok_or_else(null)?;
        let name = usize::try_from(i).ok().and_then(|i| voices.names.get(i));
        Ok(name.ok_or_else(|| Error::new("voice index out of range"))?.as_ptr())
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_voices_style(
    voices: *const BbVoices,
    name: *const c_char,
    n_tokens: c_int,
    out: *mut f32,
) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let (voices, name) = unsafe { (voices.as_ref().ok_or_else(null)?, text(name)?) };
        check!(!out.is_null(), "null argument");
        let tokens = usize::try_from(n_tokens).unwrap_or(0);
        let voice = voices.voices.voice(&name.to_string_lossy())?;
        // SAFETY: not null, and room for STYLE_LEN floats by the header's contract.
        unsafe { out.cast::<[f32; STYLE_LEN]>().write(*voice.style(tokens)) };
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capi::bb_last_error_kind;
    use crate::capi::tests::{last_error, PICO};
    use crate::testing::models_with;
    use std::ffi::CStr;

    #[test]
    fn null_handles_and_bad_arguments_are_errors() {
        // SAFETY: null is allowed everywhere.
        unsafe {
            assert!(bb_model_load(ptr::null()).is_null());
            assert!(last_error().contains("null"));
            assert!(bb_model_load(c"/no/such/file".as_ptr()).is_null());
            assert!(last_error().contains("/no/such/file"));
            assert_eq!(bb_last_error_kind(), 2);
            assert_eq!(bb_synthesize(ptr::null_mut(), ptr::null(), 0, ptr::null(), 1.0), -1);
            assert!(bb_wav(ptr::null(), ptr::null_mut()).is_null());
            bb_model_free(ptr::null_mut());
        }
    }

    #[test]
    fn mixes_voices() {
        let Some(models) = models_with(&["pico_en.ktv"]) else { return };
        let path = CString::new(models.join("pico_en.ktv").to_str().unwrap()).unwrap();
        // SAFETY: the voices are alive, and `out` has room for a style.
        unsafe {
            let voices = bb_voices_load(path.as_ptr());
            let style = |name: &CStr| {
                let mut out = [0.0; STYLE_LEN];
                (bb_voices_style(voices, name.as_ptr(), 9, out.as_mut_ptr()) == 0).then_some(out)
            };
            let (otis, eleanor) = (style(c"otis").unwrap(), style(c"eleanor").unwrap());
            let mean: [f32; STYLE_LEN] = std::array::from_fn(|i| (otis[i] + eleanor[i]) / 2.0);
            assert_eq!(style(c"Otis+Eleanor"), Some(mean));
            assert_eq!(style(c"otis+nobody"), None);
            assert_eq!(bb_last_error_kind(), 4);
            bb_voices_free(voices);
        }
    }

    #[test]
    fn a_callback_can_read_audio_but_not_reenter() {
        unsafe extern "C" fn on_audio(ctx: *mut c_void, _chunk: c_int) -> c_int {
            let ctx = ctx.cast::<BbCtx>();
            let mut samples = 0i64;
            // SAFETY: the context is alive; these calls are what is being tested.
            unsafe {
                assert!(!bb_wav(ctx, &mut samples).is_null() && samples > 0);
                assert_eq!(bb_ctx_set_precision(ctx, 0), -1);
                assert_eq!(bb_synthesize(ctx, ptr::null(), 0, ptr::null(), 1.0), -1);
                // The refused call must not have cleared the audio.
                assert!(!bb_wav(ctx, &mut samples).is_null());
            }
            1
        }
        let Some(models) = models_with(&PICO) else { return };
        let model = Model::load(models.join("pico.ktw")).unwrap();
        let voices = Voices::load(models.join("pico_en.ktv")).unwrap();
        let tokens = [0, 50, 83, 54, 156, 31, 4, 10, 0];
        let voice = voices.voice(voices.names().next().unwrap()).unwrap();
        let style = voice.style(tokens.len());
        let model = into_handle(BbModel(Arc::new(model)));
        // SAFETY: all handles are alive and all arrays have the lengths given.
        unsafe {
            let ctx = bb_ctx_new(model, 2);
            for mode in 0..3 {
                let in_effect = match mode {
                    _ if crate::kernels::uses_accelerate() => 0,
                    2 if cpu::has_i8mm() => 2,
                    1 | 2 if cpu::has_fp16() => 1,
                    _ => 0,
                };
                assert_eq!(bb_ctx_set_precision(ctx, mode), in_effect);
            }
            assert_eq!(bb_ctx_set_precision(ctx, 3), -1);
            assert_eq!(bb_ctx_set_precision(ctx, 0), 0);
            let (tokens, count, style) = (tokens.as_ptr(), tokens.len() as c_int, style.as_ptr());
            assert_eq!(bb_synthesize_batch(ctx, 1, &tokens, &count, &style, 1.0, Some(on_audio), ctx.cast()), 1);
            assert_eq!(bb_ctx_set_precision(ctx, 0), 0, "usable again after the batch");
            bb_ctx_free(ctx);
            bb_model_free(model);
        }
    }
}
