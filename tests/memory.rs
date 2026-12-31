//! What repeated opening and closing leaves behind. In a process of its own, since the system counts for all of it.
//! Needs the converted models, see `testing.rs`.
#![cfg(target_os = "macos")]
use bokbok::{Accelerator, BokbokTts, Precision};
use std::ffi::c_int;
use testing::models_with;

#[path = "../src/testing.rs"]
mod testing;

unsafe extern "C" {
    /// Of libproc, which every program on macOS has.
    fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut [u64; 12]) -> c_int;
}

/// What counts against an app's memory limit, in MB.
fn footprint() -> u64 {
    let mut usage = [0; 12];
    // SAFETY: flavor 0 fills in a `rusage_info_v0`, which has this size: a UUID, then 64-bit numbers.
    assert_eq!(unsafe { proc_pid_rusage(std::process::id() as c_int, 0, &mut usage) }, 0);
    usage[9] / 1_000_000 // `ri_phys_footprint`
}

/// Copies of the weights that grow as they are made leave their old buffers with the system's allocator. It then
/// kept some 10 MB more with every engine.
#[test]
fn opening_again_and_again_levels_off() {
    // Kokoro has far more weights in the vocoder.
    ["nano", "kokoro"].into_iter().for_each(levels_off_with);
}

fn levels_off_with(name: &str) {
    let files = [&format!("{name}.ktw"), &format!("{name}_en.ktv"), "en_frontend.ktf"];
    let Some(models) = models_with(&files) else { return };
    let model = models.join(name);
    let levels_off = |precision, accelerator| {
        let builder = || BokbokTts::builder().precision(precision).cpu_fallback(true).accelerator(accelerator);
        let footprint_after = |rounds| {
            (0..rounds).for_each(|_| drop(builder().open(&model).unwrap().synthesize("Hello there.").unwrap()));
            footprint()
        };
        let (early, late) = (footprint_after(5), footprint_after(35));
        assert!(late < early + 80, "{name}, {accelerator:?}: {early} MB after 5 engines, {late} MB after 40");
    };
    levels_off(Precision::Exact, Accelerator::Cpu);
    let tts = BokbokTts::builder().cpu_fallback(true).accelerator(Accelerator::Gpu).open(&model).unwrap();
    if tts.accelerator() == Accelerator::Gpu {
        levels_off(Precision::Fastest, Accelerator::Gpu);
    }
}
