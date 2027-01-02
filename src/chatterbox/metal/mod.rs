//! The sound part on the GPU of Apple devices, through Metal. Its own kernels are in `src/accel/metal/chatterbox.metal`; the
//! convolutions are those of the other models, in `vocoder.metal`.
mod kernels;
