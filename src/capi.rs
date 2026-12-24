//! The C API declared in `bokbok.h`, for Kotlin, Swift and everything else.
//!
//! Every function here checks its pointers for null and reports errors through `bb_last_error`. No panic
//! crosses the boundary. What cannot be checked is the caller's side of the contract, which the header spells
//! out: handles must come from this library and still be alive, and a handle must not be used from two threads
//! at once.
//!
//! New contexts take options from the environment, for tests and measurements: `BB_PRECISION=fp16` or `fast`,
//! `BB_ACCELERATOR=gpu`, `BB_PIPELINE=0` or `1` to force or forbid overlapped batches, and `BB_PROFILE` to time the
//! stages.

use crate::accel::Accelerator;
use crate::audio;
use crate::check;
use crate::cpu;
use crate::error::{Error, Result};
use crate::fe::{FeResult, Frontend};
use crate::model::{Model, STYLE_LEN};
use crate::synthesizer::{Audio, Chunk, Precision, Synthesizer};
use crate::tts::{BokbokTts, Reading, Speech, Utterance};
use crate::voices::Voices;
use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::Arc;

const DEFAULT_THREADS: usize = 4;

pub struct BbModel(Arc<Model>);

/// The simple API: an engine, and what it is reading.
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

/// A context. Callbacks hold a pointer to it while a synthesis is running on it, so nothing here may borrow it
/// as a whole: [`enter`] lends out the synthesizer to one call at a time, and the audio is borrowed by itself.
pub struct BbCtx {
    busy: Cell<bool>,
    synthesizer: Synthesizer,
    /// The latest result.
    audio: Audio,
    profile: CString,
}

/// A context's synthesizer, for the duration of one call.
struct Entered<'a> {
    busy: &'a Cell<bool>,
    synthesizer: &'a mut Synthesizer,
}

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        self.busy.set(false);
    }
}

/// Fails if a call on this context is already running, which means that a callback made this one.
unsafe fn enter<'a>(ctx: *mut BbCtx) -> Result<Entered<'a>> {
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

pub struct BbFrontend {
    frontend: Frontend,
    text: CString,
    phonemes: Vec<CString>,
    tokens: Vec<Vec<i32>>,
}

type AudioCallback = unsafe extern "C" fn(user: *mut c_void, chunk: c_int) -> c_int;
#[cfg(feature = "probes")]
type DumpCallback =
    unsafe extern "C" fn(user: *mut c_void, stage: *const c_char, data: *const f32, ndim: c_int, shape: *const i64);

// ---- errors ----

thread_local! {
    /// The message, and its kind: a `BB_ERROR_*`, 0 for none.
    static LAST_ERROR: RefCell<(CString, c_int)> = RefCell::default();
}

fn set_last_error(message: &str, kind: c_int) {
    LAST_ERROR.with_borrow_mut(|last| *last = (c_string(message), kind));
}

/// Without any NUL bytes, which C would take for the end.
fn c_string(text: &str) -> CString {
    CString::new(text.replace('\0', "")).unwrap_or_default()
}

/// Runs `f`; on an error or a panic, records the message and returns `failure`.
fn guard<T>(failure: T, f: impl FnOnce() -> Result<T>) -> T {
    // Whatever a panic interrupts is either dropped or, like the thread pool, built to survive it.
    let (message, kind) = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => {
            set_last_error("", 0);
            return value;
        }
        Ok(Err(error)) => (format!("bokbok: {error}"), error.kind()),
        Err(panic) => {
            let detail = panic.downcast_ref::<String>().map(String::as_str);
            let detail = detail.or_else(|| panic.downcast_ref::<&str>().copied()).unwrap_or("unknown");
            let error = Error::new(format!("internal error: {detail}"));
            (format!("bokbok: {error}"), error.kind())
        }
    };
    set_last_error(&message, kind);
    failure
}

fn null() -> Error {
    Error::new("null argument")
}

unsafe fn text<'a>(pointer: *const c_char) -> Result<&'a CStr> {
    check!(!pointer.is_null(), "null argument");
    // SAFETY: not null, and a C string by the header's contract.
    Ok(unsafe { CStr::from_ptr(pointer) })
}

unsafe fn path<'a>(pointer: *const c_char) -> Result<&'a str> {
    // SAFETY: passed on to the caller.
    unsafe { text(pointer) }?.to_str().map_err(|_| Error::new("path is not UTF-8"))
}

unsafe fn slice<'a, T>(pointer: *const T, len: c_int) -> Result<&'a [T]> {
    let len = usize::try_from(len).map_err(|_| Error::new("negative length"))?;
    if len == 0 {
        return Ok(&[]);
    }
    check!(!pointer.is_null(), "null argument");
    // SAFETY: not null, and `len` elements long by the header's contract.
    Ok(unsafe { std::slice::from_raw_parts(pointer, len) })
}

unsafe fn chunk<'a>(tokens: *const i32, count: c_int, style: *const f32) -> Result<Chunk<'a>> {
    // SAFETY: `style` points to STYLE_LEN floats by the header's contract; passed on for `tokens`.
    let (tokens, style) = unsafe { (slice(tokens, count)?, style.cast::<[f32; STYLE_LEN]>().as_ref()) };
    Ok(Chunk { tokens, style: style.ok_or_else(null)? })
}

fn into_handle<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}

unsafe fn free<T>(handle: *mut T) {
    if !handle.is_null() {
        // SAFETY: made by `into_handle`, and freed once by the header's contract.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Writes a length and returns a pointer to the data; null for null handles and empty data.
unsafe fn export<T, N>(data: Option<&[T]>, count: *mut N) -> *const T
where
    N: TryFrom<usize> + Default,
{
    let data = data.unwrap_or_default();
    if !count.is_null() {
        // Written without looking: C variables passed here are usually uninitialised.
        // SAFETY: not null, so valid for writes by the header's contract.
        unsafe { count.write(N::try_from(data.len()).unwrap_or_default()) };
    }
    if data.is_empty() {
        ptr::null()
    } else {
        data.as_ptr()
    }
}

#[no_mangle]
pub extern "C" fn bb_last_error() -> *const c_char {
    LAST_ERROR.with_borrow(|(message, _)| message.as_ptr())
}

#[no_mangle]
pub extern "C" fn bb_last_error_kind() -> c_int {
    LAST_ERROR.with_borrow(|&(_, kind)| kind)
}

// ---- text to speech ----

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
pub unsafe extern "C" fn bb_tts_set_accelerator(tts: *mut BbTts, accelerator: c_int) -> c_int {
    let mut in_use = -1;
    guard((), || {
        // SAFETY: by the header's contract.
        let tts = unsafe { tts.as_mut() }.ok_or_else(null)?;
        let wanted = accelerator_from(accelerator)?;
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
        synthesizer.set_profiling(option("BB_PROFILE").is_some());
        Ok(into_handle(BbCtx {
            busy: Cell::new(false),
            synthesizer,
            audio: Audio::default(),
            profile: CString::default(),
        }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_free(ctx: *mut BbCtx) {
    // SAFETY: by the header's contract.
    unsafe { free(ctx) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_pin(ctx: *mut BbCtx, cpus: *const c_int, n: c_int) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let (ctx, cpus) = unsafe { (enter(ctx)?, slice(cpus, n)?) };
        // Numbers no system accepts stand in for negative ones, so that they fail exactly where pinning exists.
        let cpus: Vec<usize> = cpus.iter().map(|&cpu| usize::try_from(cpu).unwrap_or(usize::MAX)).collect();
        ctx.synthesizer.pin(&cpus)?;
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_trim(ctx: *mut BbCtx) {
    guard((), || {
        // SAFETY: by the header's contract.
        unsafe { enter(ctx) }?.synthesizer.trim();
        Ok(())
    });
}

#[no_mangle]
pub unsafe extern "C" fn bb_peak_scratch_bytes(ctx: *const BbCtx) -> usize {
    // SAFETY: by the header's contract, here and below.
    guard(0, || Ok(unsafe { enter(ctx.cast_mut()) }?.synthesizer.peak_bytes()))
}

#[no_mangle]
pub unsafe extern "C" fn bb_profile(ctx: *const BbCtx) -> *const c_char {
    guard(c"".as_ptr(), || {
        let ctx = ctx.cast_mut();
        // SAFETY: by the header's contract.
        let entered = unsafe { enter(ctx) }?;
        let stages = entered.synthesizer.stage_times().iter();
        let profile = c_string(&stages.map(|(stage, ms)| format!("{stage}={ms:.3};")).collect::<String>());
        // SAFETY: as above; only this function touches the field, and it does not run twice at once.
        Ok(unsafe {
            (*ctx).profile = profile;
            (*ctx).profile.as_ptr()
        })
    })
}

// ---- options ----

fn precision(mode: c_int) -> Result<Precision> {
    match mode {
        0 => Ok(Precision::Exact),
        1 => Ok(Precision::HalfVocoder),
        2 => Ok(Precision::Fastest),
        _ => Err(Error::new("unknown precision mode")),
    }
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
pub unsafe extern "C" fn bb_ctx_get_precision(ctx: *const BbCtx) -> c_int {
    // SAFETY: by the header's contract.
    guard(-1, || Ok(unsafe { enter(ctx.cast_mut()) }?.synthesizer.precision() as c_int))
}

fn accelerator_from(number: c_int) -> Result<Accelerator> {
    match number {
        0 => Ok(Accelerator::Cpu),
        1 => Ok(Accelerator::Gpu),
        _ => Err(Error::new("unknown accelerator")),
    }
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_set_accelerator(ctx: *mut BbCtx, accelerator: c_int) -> c_int {
    let mut in_use = -1;
    guard((), || {
        // SAFETY: by the header's contract.
        let ctx = unsafe { enter(ctx) }?;
        let wanted = accelerator_from(accelerator)?;
        in_use = Accelerator::Cpu as c_int;
        ctx.synthesizer.set_accelerator(wanted)?;
        in_use = wanted as c_int;
        Ok(())
    });
    in_use
}

#[no_mangle]
pub unsafe extern "C" fn bb_ctx_get_accelerator(ctx: *const BbCtx) -> c_int {
    // SAFETY: by the header's contract.
    guard(-1, || Ok(unsafe { enter(ctx.cast_mut()) }?.synthesizer.accelerator() as c_int))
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
pub unsafe extern "C" fn bb_voices_count(voices: *const BbVoices) -> c_int {
    // SAFETY: by the header's contract.
    unsafe { voices.as_ref() }.map_or(0, |voices| voices.names.len() as c_int)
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

// ---- English front end ----

#[no_mangle]
pub unsafe extern "C" fn bb_frontend_load(ktf_path: *const c_char) -> *mut BbFrontend {
    guard(ptr::null_mut(), || {
        // SAFETY: by the header's contract.
        let frontend = Frontend::load(unsafe { path(ktf_path) }?)?;
        Ok(into_handle(BbFrontend { frontend, text: CString::default(), phonemes: Vec::new(), tokens: Vec::new() }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_frontend_free(frontend: *mut BbFrontend) {
    // SAFETY: by the header's contract.
    unsafe { free(frontend) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_frontend_set_model(frontend: *mut BbFrontend, model: *const BbModel) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let (frontend, model) = unsafe { (frontend.as_mut().ok_or_else(null)?, model.as_ref().ok_or_else(null)?) };
        frontend.frontend.set_model(&model.0);
        Ok(0)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_frontend_run(frontend: *mut BbFrontend, utf8_text: *const c_char) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let (frontend, input) = unsafe { (frontend.as_mut().ok_or_else(null)?, text(utf8_text)?) };
        frontend.text = CString::default();
        frontend.phonemes.clear();
        frontend.tokens.clear();
        let FeResult { text, chunks, tokens, .. } = frontend.frontend.run(input.to_bytes())?;
        frontend.text = c_string(&text);
        frontend.phonemes = chunks.iter().map(|chunk| c_string(chunk)).collect();
        frontend.tokens = tokens;
        Ok(frontend.tokens.len() as c_int)
    })
}

#[no_mangle]
pub unsafe extern "C" fn bb_frontend_tokens(
    frontend: *const BbFrontend,
    chunk: c_int,
    n_tokens: *mut c_int,
) -> *const i32 {
    // SAFETY: by the header's contract.
    let frontend = unsafe { frontend.as_ref() };
    let tokens = frontend.and_then(|frontend| frontend.tokens.get(usize::try_from(chunk).ok()?));
    // SAFETY: by the header's contract.
    unsafe { export(tokens.map(Vec::as_slice), n_tokens) }
}

#[no_mangle]
pub unsafe extern "C" fn bb_frontend_phonemes(frontend: *const BbFrontend, chunk: c_int) -> *const c_char {
    // SAFETY: by the header's contract.
    let frontend = unsafe { frontend.as_ref() };
    let phonemes = frontend.and_then(|frontend| frontend.phonemes.get(usize::try_from(chunk).ok()?));
    phonemes.map_or(ptr::null(), |phonemes| phonemes.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn bb_frontend_text(frontend: *const BbFrontend) -> *const c_char {
    // SAFETY: by the header's contract.
    unsafe { frontend.as_ref() }.map_or(ptr::null(), |frontend| frontend.text.as_ptr())
}

// ---- hooks for reference/library.py. Not in the header, since they are not for apps ----

/// Uses this sine noise, `[samples][9]`, for the next `bb_synthesize` only, which fails if the length does not match.
/// The values are copied.
#[cfg(feature = "probes")]
#[no_mangle]
pub unsafe extern "C" fn bb_set_noise(ctx: *mut BbCtx, noise: *const f32, n: i64) -> c_int {
    guard(-1, || {
        // SAFETY: by the header's contract.
        let ctx = unsafe { enter(ctx) }?;
        let n = usize::try_from(n).ok().filter(|&n| n > 0).ok_or_else(|| Error::new("bad noise length"))?;
        check!(!noise.is_null(), "null argument");
        // SAFETY: the caller passes `n` values.
        ctx.synthesizer.set_test_noise(unsafe { std::slice::from_raw_parts(noise, n) }.to_vec());
        Ok(0)
    })
}

/// Calls back at every stage of the network with its output, in PyTorch's layout. No function may be called on `ctx`
/// from there.
#[cfg(feature = "probes")]
#[no_mangle]
pub unsafe extern "C" fn bb_set_dump(ctx: *mut BbCtx, callback: Option<DumpCallback>, user: *mut c_void) -> c_int {
    /// The caller's pointer, which it gets back on the thread that calls `bb_synthesize`.
    struct User(*mut c_void);
    // SAFETY: only passed back to the caller, never used here.
    unsafe impl Send for User {}

    guard(-1, || {
        // SAFETY: by the header's contract.
        let ctx = unsafe { enter(ctx) }?;
        let user = User(user);
        ctx.synthesizer.set_observer(callback.map(|callback| -> crate::model::Observer {
            Box::new(move |stage, values, shape| {
                let user = &user;
                let (stage, shape) = (c_string(stage), shape.iter().map(|&n| n as i64).collect::<Vec<_>>());
                // SAFETY: the callback is the caller's; everything passed lives until it returns.
                unsafe { callback(user.0, stage.as_ptr(), values.as_ptr(), shape.len() as c_int, shape.as_ptr()) }
            })
        }));
        Ok(0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::models_with;

    /// What it takes to open pico.
    const PICO: [&str; 3] = ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"];

    fn last_error() -> String {
        // SAFETY: always a valid C string.
        unsafe { CStr::from_ptr(bb_last_error()) }.to_string_lossy().into_owned()
    }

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
            assert_eq!(bb_voices_count(ptr::null()), 0);
            assert!(bb_tts_open(ptr::null(), 2).is_null());
            assert_eq!(bb_tts_next(ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1);
            assert_eq!(bb_tts_start(ptr::null_mut(), c"Hi.".as_ptr(), ptr::null(), 1.0), -1);
            bb_tts_free(ptr::null_mut());
            bb_model_free(ptr::null_mut());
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
        // SAFETY: null is allowed everywhere; the engine is alive until freed.
        unsafe {
            assert_eq!((bb_tts_set_accelerator(ptr::null_mut(), 1), bb_tts_get_accelerator(ptr::null())), (-1, -1));
            assert_eq!((bb_ctx_set_accelerator(ptr::null_mut(), 1), bb_ctx_get_accelerator(ptr::null())), (-1, -1));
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

    #[test]
    fn a_panic_becomes_an_error() {
        assert_eq!(guard(-1, || panic!("broken invariant")), -1);
        assert_eq!(last_error(), "bokbok: internal error: broken invariant");
        assert_eq!(bb_last_error_kind(), 1);
    }

    /// The numbers of `bokbok.h`, which the packages for Swift and Kotlin rely on.
    #[test]
    fn errors_have_a_kind() {
        let kind = |error| {
            assert_eq!(guard(-1, || Err(error)), -1);
            bb_last_error_kind()
        };
        let source = std::io::Error::from_raw_os_error(24);
        assert_eq!(kind(Error::File { path: "nano.ktw".into(), source }), 2);
        assert_eq!(kind(Error::new("not a KTW1 file").in_file("nano.ktw".as_ref())), 3);
        assert_eq!(kind(Error::UnknownVoice("nobody".into())), 4);
        assert_eq!(kind(Error::InvalidSpeed(9.0)), 5);
        assert_eq!(kind(Error::TooLong), 6);
        assert_eq!(kind(Error::new("null argument")), 1);
        assert_eq!(guard(-1, || Ok(3)), 3);
        assert_eq!(bb_last_error_kind(), 0);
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
                assert_eq!(bb_ctx_get_precision(ctx), -1);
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
                assert_eq!((bb_ctx_set_precision(ctx, mode), bb_ctx_get_precision(ctx)), (in_effect, in_effect));
            }
            assert_eq!(bb_ctx_set_precision(ctx, 3), -1);
            assert_eq!(bb_ctx_set_precision(ctx, 0), 0);
            let (tokens, count, style) = (tokens.as_ptr(), tokens.len() as c_int, style.as_ptr());
            assert_eq!(bb_synthesize_batch(ctx, 1, &tokens, &count, &style, 1.0, Some(on_audio), ctx.cast()), 1);
            assert_eq!(bb_ctx_get_precision(ctx), 0, "usable again after the batch");
            bb_ctx_free(ctx);
            bb_model_free(model);
        }
    }
}
