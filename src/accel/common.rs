//! What the GPU backends share.
use crate::model::{ConvLayer, ResidualBlock, SnakeBlock, SnakeConv, Stage, VocoderCore};
use std::time::Duration;

/// Of the last stage.
pub const STEPS_PER_SECOND: usize = 4800;
/// Working memory for texts up to this many time steps (of the last stage, 30 s) is kept for the next one.
pub const KEEP_STEPS: usize = 30 * STEPS_PER_SECOND;

/// For whatever else the GPU is busy with, which may have to end first. A piece of 31 s from another engine keeps an
/// Adreno 830 for 1.3 s with the larger models, and for up to 3 s when it is hot: this is enough for three of those, or
/// for one on a GPU a third as fast. Giving up too early costs more than waiting: the CPU then does all the rest, at a
/// quarter of the speed. If the driver notices a hang and resets the GPU, the wait ends sooner.
const OTHERS: Duration = Duration::from_secs(10);

/// How long to wait for a text before the CPU does it instead: about a tenth of the time that speaking it takes, and
/// [`OTHERS`].
pub fn patience(steps: usize) -> Duration {
    OTHERS + Duration::from_secs_f64(steps as f64 / STEPS_PER_SECOND as f64 / 10.0)
}

/// Like [`patience`], for a text model and this many tokens.
pub fn text_patience(tokens: usize) -> Duration {
    OTHERS + tokens as u32 * Duration::from_millis(5)
}

pub fn blocks(stage: &Stage) -> impl Iterator<Item = &SnakeBlock> {
    [&stage.excitation_block].into_iter().chain(&stage.blocks)
}

/// A block's convolutions with their dilations, in the order they run.
pub fn layers(block: &SnakeBlock) -> impl Iterator<Item = (&SnakeConv, usize)> {
    block.rounds.iter().flat_map(|round| [(&round.dilated, round.dilation), (&round.plain, 1)])
}

/// What a [`ResidualBlock`] multiplies the sum of its two branches by. Here it is part of their weights.
pub const RESIDUAL_SCALE: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Of the decoder, in the order they run.
pub fn residual_blocks(core: &VocoderCore) -> impl Iterator<Item = &ResidualBlock> {
    [&core.decoder.encode].into_iter().chain(&core.decoder.decode)
}

pub fn residual_convs(block: &ResidualBlock) -> impl Iterator<Item = &ConvLayer> {
    [&block.conv1, &block.conv2].into_iter().chain(&block.shortcut)
}

/// The convolutions of a stage that every backend does in half precision.
pub fn big_convs(stage: &Stage) -> impl Iterator<Item = &ConvLayer> {
    blocks(stage).flat_map(layers).map(|(layer, _)| &layer.conv).chain(&stage.upsample.phases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hang_holds_nobody_up_for_long() {
        assert_eq!(patience(0), Duration::from_secs(10), "also what the self-test may take");
        assert_eq!(patience(20 * STEPS_PER_SECOND), Duration::from_secs(12));
    }
}
