//! Backends against the CPU, on made-up inputs of every awkward size; and what happens when one fails.
//!
//! The first kind needs a GPU and the crate feature `vulkan` or, on a Mac, `metal`, and all need the converted
//! models, see `testing.rs`. Without a GPU, tests pass without testing anything, unless `BB_REQUIRE_GPU` is set.
mod failures;
#[cfg(gpu)]
mod gpu;

use super::*;
use crate::model::{Model, STYLE_LEN};
use crate::testing::models_with;
use std::sync::Arc;
#[cfg(gpu)]
use std::sync::{PoisonError, RwLock, RwLockReadGuard};

/// Held by every test that uses the GPU. The longest text keeps it busy for so long that others would give up waiting,
/// so its test takes the GPU for itself.
#[cfg(gpu)]
static GPU: RwLock<()> = RwLock::new(());

#[cfg(gpu)]
pub(crate) fn share_gpu() -> RwLockReadGuard<'static, ()> {
    GPU.read().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(gpu)]
#[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
pub(crate) fn alone_on_gpu() -> std::sync::RwLockWriteGuard<'static, ()> {
    GPU.write().unwrap_or_else(PoisonError::into_inner)
}

pub(super) fn model(name: &str) -> Option<Arc<Model>> {
    Some(Arc::new(Model::load(models_with(&[name])?.join(name)).unwrap()))
}

#[cfg(not(gpu))]
#[test]
fn a_build_without_gpu_support_says_so() {
    let Some(model) = model("pico.ktw") else { return };
    let mut synthesizer = crate::Synthesizer::new(model, 1).unwrap();
    let error = synthesizer.set_accelerator(Accelerator::Gpu).unwrap_err().to_string();
    assert!(error.contains("vulkan"), "{error}");
    assert_eq!(synthesizer.accelerator(), Accelerator::Cpu);
    let chunk = crate::Chunk { tokens: &[0, 50, 83, 54, 0], style: &[0.05; crate::STYLE_LEN] };
    let refused = synthesizer.synthesize(chunk, 1.0);
    assert!(matches!(refused, Err(crate::Error::Accelerator(_))));
    synthesizer.set_cpu_fallback(true);
    synthesizer.synthesize(chunk, 1.0).unwrap();
}
