//! What the GPU backends share.
use crate::model::{ConvLayer, SnakeBlock, SnakeConv, Stage};
use std::time::Duration;

/// Of the last stage.
pub const STEPS_PER_SECOND: usize = 4800;
/// Working memory for texts up to this many time steps (of the last stage, 30 s) is kept for the next one.
pub const KEEP_STEPS: usize = 30 * STEPS_PER_SECOND;

/// How long to wait for a text before the CPU does it instead. A GPU this slow would be of no use, and nobody
/// should wait longer than necessary if it hangs.
pub fn patience(steps: usize) -> Duration {
    Duration::from_secs(1) + Duration::from_secs_f64(steps as f64 / STEPS_PER_SECOND as f64 / 10.0)
}

/// Like [`patience`], for a text model: about a tenth of the time that speaking this many tokens takes, and a second for
/// whatever else the GPU is busy with.
pub fn text_patience(tokens: usize) -> Duration {
    Duration::from_secs(1) + tokens as u32 * Duration::from_millis(5)
}

pub fn blocks(stage: &Stage) -> impl Iterator<Item = &SnakeBlock> {
    [&stage.excitation_block].into_iter().chain(&stage.blocks)
}

/// A block's convolutions with their dilations, in the order they run.
pub fn layers(block: &SnakeBlock) -> impl Iterator<Item = (&SnakeConv, usize)> {
    block.rounds.iter().flat_map(|round| [(&round.dilated, round.dilation), (&round.plain, 1)])
}

/// The convolutions that every backend does in half precision.
pub fn big_convs(stage: &Stage) -> impl Iterator<Item = &ConvLayer> {
    blocks(stage).flat_map(layers).map(|(layer, _)| &layer.conv).chain(&stage.upsample.phases)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hang_holds_nobody_up_for_long() {
        assert_eq!(patience(0), Duration::from_secs(1), "also what the self-test may take");
        assert_eq!(patience(20 * STEPS_PER_SECOND), Duration::from_secs(3));
    }
}
