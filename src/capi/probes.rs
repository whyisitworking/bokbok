//! Hooks for `reference/library.py`. In no header, since they are not for apps.
use super::lowlevel::{enter, BbCtx};
use super::{c_string, guard};
use crate::check;
use crate::error::Error;
use std::ffi::{c_char, c_int, c_void};

type DumpCallback =
    unsafe extern "C" fn(user: *mut c_void, stage: *const c_char, data: *const f32, ndim: c_int, shape: *const i64);

/// Uses this sine noise, `[samples][9]`, for the next `bb_synthesize` only, which fails if the length does not match.
/// The values are copied.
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
        ctx.synthesizer.set_observer(callback.map(|callback| -> crate::runtime::Observer {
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
