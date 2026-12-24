//! Where tests find the converted models.
use std::path::PathBuf;

/// The folder of the models, if it has these files: `BB_MODELS`, or else `engine/models`.
///
/// Without them, a test has nothing to test and passes. Set `BB_REQUIRE_MODELS` or `BB_REQUIRE_GPU` to have it fail.
pub fn models_with(files: &[&str]) -> Option<PathBuf> {
    let default = || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/models");
    let folder = std::env::var_os("BB_MODELS").map_or_else(default, PathBuf::from);
    let missing: Vec<_> = files.iter().filter(|file| !folder.join(file).exists()).collect();
    if missing.is_empty() {
        return Some(folder);
    }
    let required = ["BB_REQUIRE_MODELS", "BB_REQUIRE_GPU"].iter().any(|name| std::env::var_os(name).is_some());
    assert!(!required, "no {missing:?} in {}", folder.display());
    eprintln!("skipped: no {missing:?} in {}", folder.display());
    None
}
