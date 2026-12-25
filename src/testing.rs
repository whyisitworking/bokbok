//! Where tests find the converted models.
use std::path::PathBuf;

/// The folder of the models, `BB_MODELS` or else `models`, which must have these files.
///
/// With `BB_SKIP_MODELS`, a test without its files gets `None` and passes without testing anything.
pub fn models_with(files: &[&str]) -> Option<PathBuf> {
    let default = || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    let folder = std::env::var_os("BB_MODELS").map_or_else(default, PathBuf::from);
    let missing: Vec<_> = files.iter().filter(|file| !folder.join(file).exists()).collect();
    if missing.is_empty() {
        return Some(folder);
    }
    assert!(
        std::env::var_os("BB_SKIP_MODELS").is_some(),
        "no {missing:?} in {}: run scripts/fetch-models.sh, or set BB_SKIP_MODELS=1 to skip such tests",
        folder.display()
    );
    eprintln!("skipped: no {missing:?} in {}", folder.display());
    None
}
