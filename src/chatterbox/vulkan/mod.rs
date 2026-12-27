//! The sound part on a GPU, through Vulkan. The shaders are in `src/accel/vulkan/shaders/chatterbox`, and what they have
//! in common is in `flow.glsl` there.
#![allow(dead_code)]
mod decoder;
mod kernels;
mod vocoder;

use super::decoder::FRAMES;
use std::time::Duration;

/// Frames of a piece that there must be room for, the voice's clip included: 28 seconds.
const ROOM: usize = 1400;

/// How long to wait for the GPU, once for each submission of a piece of so many frames. It may be busy drawing.
fn patience(frames: usize) -> Duration {
    const TOKENS_PER_SECOND: usize = 25;
    Duration::from_secs(10) + Duration::from_secs_f64(frames as f64 / (2 * FRAMES * TOKENS_PER_SECOND) as f64)
}
