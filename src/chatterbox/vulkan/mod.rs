//! The sound part on a GPU, through Vulkan. The shaders are in `src/accel/vulkan/shaders/chatterbox`, and what they have
//! in common is in `flow.glsl` there.
#![cfg_attr(not(test), allow(dead_code))]
mod kernels;
