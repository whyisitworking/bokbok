//! The sound part on the GPU of Apple devices, through Metal. Its own kernels are in `src/accel/metal/chatterbox.metal`; the
//! convolutions are those of the other models, in `vocoder.metal`.
mod decoder;
mod kernels;
mod vocoder;

/// Frames of a piece that there must be room for, the voice's clip included: 28 seconds.
const ROOM: usize = 1400;
