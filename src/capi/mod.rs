//! The C API for Kotlin, Swift and everything else: `bokbok.h` declares the simple one, which most apps need, and
//! `bokbok_lowlevel.h` the parts behind it. `bokbok_chatterbox.h` is for Chatterbox Nano.
//!
//! Every function here checks its pointers for null and reports errors through `bb_last_error`. No panic
//! crosses the boundary. What cannot be checked is the caller's side of the contract, which the headers spell
//! out: handles must come from this library and still be alive, and a handle must not be used from two threads
//! at once.
//!
//! New contexts take options from the environment, for tests and measurements: `BB_PRECISION=fp16` or `fast`,
//! `BB_ACCELERATOR=gpu`, and `BB_PIPELINE=0` or `1` to forbid or force overlapped batches.
#[cfg(feature = "chatterbox")]
mod chatterbox;
mod lowlevel;
#[cfg(feature = "probes")]
mod probes;
mod speaking;
mod tts;

use crate::accel::Accelerator;
use crate::check;
use crate::error::{Error, Result};
use crate::synthesizer::Precision;
use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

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

fn precision(mode: c_int) -> Result<Precision> {
    match mode {
        0 => Ok(Precision::Exact),
        1 => Ok(Precision::HalfVocoder),
        2 => Ok(Precision::Fastest),
        _ => Err(Error::new("unknown precision mode")),
    }
}

fn accelerator(number: c_int) -> Result<Accelerator> {
    match number {
        0 => Ok(Accelerator::Cpu),
        1 => Ok(Accelerator::Gpu),
        _ => Err(Error::new("unknown accelerator")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What it takes to open pico.
    pub const PICO: [&str; 3] = ["pico.ktw", "pico_en.ktv", "en_frontend.ktf"];

    pub fn last_error() -> String {
        // SAFETY: always a valid C string.
        unsafe { CStr::from_ptr(bb_last_error()) }.to_string_lossy().into_owned()
    }

    /// The packages for Swift and Kotlin take these from the header.
    #[test]
    fn the_header_has_the_numbers_of_the_library() {
        let header =
            include_str!("../../include/bokbok.h").to_owned() + include_str!("../../include/bokbok_lowlevel.h");
        let number = |name: &str| -> f32 {
            let line =
                header.lines().find_map(|line| line.strip_prefix("#define ")?.strip_prefix(name)?.strip_prefix(' '));
            let value = line.and_then(|line| line.split_whitespace().next()).unwrap_or_else(|| panic!("no {name}"));
            value.trim_end_matches('f').parse().unwrap()
        };
        assert_eq!(number("BB_SAMPLE_RATE"), crate::SAMPLE_RATE as f32);
        assert_eq!(number("BB_SPEED_MIN")..=number("BB_SPEED_MAX"), crate::SPEEDS);
        assert_eq!(number("BB_STYLE_DIM"), crate::STYLE_LEN as f32);
        assert_eq!(number("BB_MAX_FRAMES"), crate::MAX_FRAMES as f32);
        for (name, mode) in [
            ("BB_PRECISION_FP32", Precision::Exact),
            ("BB_PRECISION_FP16_VOCODER", Precision::HalfVocoder),
            ("BB_PRECISION_FAST", Precision::Fastest),
        ] {
            assert_eq!(precision(number(name) as c_int).unwrap(), mode);
        }
        for (name, wanted) in [("BB_ACCELERATOR_CPU", Accelerator::Cpu), ("BB_ACCELERATOR_GPU", Accelerator::Gpu)] {
            assert_eq!(accelerator(number(name) as c_int).unwrap(), wanted);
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
        assert_eq!(kind(Error::UnusableRecording("too short".into())), 7);
        assert_eq!(kind(Error::new("null argument")), 1);
        assert_eq!(guard(-1, || Ok(3)), 3);
        assert_eq!(bb_last_error_kind(), 0);
    }
}
