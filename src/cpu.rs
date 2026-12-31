//! What the CPU can do, found at run time so that one binary runs on every 64-bit phone.
use std::sync::OnceLock;

/// Half-precision arithmetic (ARMv8.2 FEAT_FP16).
pub fn has_fp16() -> bool {
    detect().fp16
}

/// Int8 dot products (ARMv8.2 FEAT_DotProd).
#[cfg(feature = "chatterbox")]
pub fn has_dotprod() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

/// Int8 matrix multiplication (ARMv8.6 FEAT_I8MM).
pub fn has_i8mm() -> bool {
    detect().i8mm
}

#[derive(Clone, Copy)]
struct Features {
    fp16: bool,
    i8mm: bool,
}

fn detect() -> Features {
    static FEATURES: OnceLock<Features> = OnceLock::new();
    *FEATURES.get_or_init(|| Features {
        fp16: std::arch::is_aarch64_feature_detected!("fp16"),
        i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
    })
}

/// Restricts the calling thread to one CPU. Returns false if the system refuses.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn pin_current_thread(cpu: usize) -> bool {
    extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }
    let mut mask = [0u64; 16];
    let Some(word) = mask.get_mut(cpu / 64) else { return false };
    *word = 1 << (cpu % 64);
    // SAFETY: `mask` is a valid 1024-bit CPU set, and pid 0 means the calling thread.
    unsafe { sched_setaffinity(0, size_of_val(&mask), mask.as_ptr()) == 0 }
}

/// Restricts the calling thread to one CPU: not available on this system, so there is nothing to refuse.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn pin_current_thread(_cpu: usize) -> bool {
    true
}
