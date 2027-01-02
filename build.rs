//! Works out which GPU backend this build has, if any, and tells the code: `cfg(metal)` or `cfg(vulkan)`, never both, and
//! with either of them `cfg(gpu)`.
use std::env;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(gpu, metal, vulkan)");
    let has = |feature| env::var_os(feature).is_some();
    // The system that the library is for. `cfg!` would tell the one that it is built on.
    let is_for_apple = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|system| system == "macos" || system == "ios");
    let backend = if has("CARGO_FEATURE_METAL") && is_for_apple {
        "metal"
    } else if has("CARGO_FEATURE_VULKAN") {
        "vulkan"
    } else {
        return;
    };
    println!("cargo::rustc-cfg=gpu");
    println!("cargo::rustc-cfg={backend}");
}
