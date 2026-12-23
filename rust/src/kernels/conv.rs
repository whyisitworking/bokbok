//! What all convolutions share: geometry, the epilogue fused into the output loop, and the tiling driver.
//!
//! ```text
//! y[o, t] = scale(sum over taps k and inputs i of  w[o, i, k] * x[i, t + k * dilation - pad]  + bias[o] + residual[o, t])
//! ```
//!
//! The driver cuts the output into tiles of [`ROWS`] channels by `W` time steps, small enough for a tile's sums
//! to stay in registers, and groups tiles into parallel tasks. A [`TileKernel`] computes the sums of one tile;
//! everything else happens here once, whatever the number format.
use super::moments::Moments;
use crate::pool::ThreadPool;
use crate::tensor::{SharedTensor, Tensor, PAD};
use std::ops::Range;
use std::sync::OnceLock;

/// Output channels per tile, and the interleaving of all packed weights.
pub(super) const ROWS: usize = 8;

/// Time steps per parallel task: enough work to be worth handing out, little enough to stay in cache.
const TASK_STEPS: usize = 192;

/// What is added to the output of a convolution.
#[derive(Clone, Copy, Default)]
pub(crate) enum Residual<'a> {
    #[default]
    None,
    Add(&'a Tensor),
    /// The previous contents of the output tensor: `y += conv(x)`.
    InPlace,
}

/// The last step of a convolution. PyTorch code uses both forms, and they round differently.
#[derive(Clone, Copy, Default)]
pub(crate) enum Scale {
    #[default]
    One,
    Times(f32),
    Over(f32),
}

/// What happens to the sums on their way to the output.
#[derive(Clone, Copy, Default)]
pub(crate) struct Epilogue<'a> {
    pub residual: Residual<'a>,
    pub scale: Scale,
}

/// A 1-D convolution with stride 1. One tap and no padding make it a linear layer over channels.
#[derive(Clone, Copy)]
pub(crate) struct Conv<'a, W> {
    pub weights: W,
    pub dilation: usize,
    /// Zeros taken to precede the input.
    pub pad: usize,
    pub epilogue: Epilogue<'a>,
}

impl<'a, W> Conv<'a, W> {
    /// A linear layer, or the start of a convolution to refine with the methods below.
    pub fn new(weights: W) -> Self {
        Self { weights, dilation: 1, pad: 0, epilogue: Epilogue::default() }
    }

    pub fn pad(self, pad: usize) -> Self {
        Self { pad, ..self }
    }

    pub fn dilation(self, dilation: usize) -> Self {
        Self { dilation, ..self }
    }

    pub fn residual(mut self, residual: Residual<'a>) -> Self {
        self.epilogue.residual = residual;
        self
    }

    pub fn scale(mut self, scale: Scale) -> Self {
        self.epilogue.scale = scale;
        self
    }
}

/// Computes the sums of one tile, before bias, residual and scale.
pub(super) trait TileKernel<const W: usize>: Sync {
    /// State held for the duration of a task, for example a floating-point mode.
    type TaskGuard;

    fn enter_task(&self) -> Self::TaskGuard;

    /// Sums for output channels `ROWS * block ..` and time steps `time .. time + W`. Those of steps past the end of the
    /// output are unspecified.
    fn sums(&self, block: usize, time: usize) -> [[f32; W]; ROWS];
}

/// Checks that a tile kernel may read `width` steps at a time, past both ends of the input, without leaving the
/// halos. The kernels' memory safety rests on this.
pub(super) fn assert_reads_stay_in_halo(
    input_len: usize,
    output_len: usize,
    taps: usize,
    dilation: usize,
    pad: usize,
    width: usize,
) {
    let reach = (taps - 1) * dilation;
    assert!(
        pad <= PAD && output_len.next_multiple_of(width) + reach <= input_len + PAD + pad,
        "convolution leaves the halo"
    );
}

/// Where the sums go.
pub(super) struct Output<'a> {
    pub bias: Option<&'a [f32]>,
    pub epilogue: Epilogue<'a>,
    /// Collect the output's [`Moments`] on the way, which saves the next normalisation a pass over it.
    pub collect_moments: bool,
}

impl Output<'_> {
    /// Fills `y` tile by tile, in parallel.
    pub fn compute<const W: usize>(
        &self,
        pool: &mut ThreadPool,
        kernel: &impl TileKernel<W>,
        y: &mut Tensor,
    ) -> Option<Moments> {
        let (channels, len) = (y.channels(), y.len());
        if let Residual::Add(residual) = self.epilogue.residual {
            assert!(residual.channels() == channels && residual.len() >= len, "residual shape");
        }
        let plan = Plan::new(channels.div_ceil(ROWS), len.div_ceil(W), TASK_STEPS / W, pool.threads());
        // One slot per task, added up in task order: the sum must not depend on which task finished first.
        let partial: Vec<OnceLock<Moments>> = (0..plan.tasks()).map(|_| OnceLock::new()).collect();
        let shared = y.shared();
        pool.for_each(plan.tasks(), |task| {
            let _guard = kernel.enter_task();
            let mut moments = self.collect_moments.then(|| Moments::zero(channels, len));
            let (blocks, tiles) = plan.task(task);
            for block in blocks {
                for time in tiles.clone().map(|tile| tile * W) {
                    let sums = kernel.sums(block, time);
                    // SAFETY: the plan gives each (block, tile) pair to exactly one task.
                    unsafe { self.store(&sums, block, time, &shared, moments.as_mut()) };
                }
            }
            if let Some(moments) = moments {
                let _ = partial[task].set(moments);
            }
        });
        self.collect_moments.then(|| {
            let mut total = Moments::zero(channels, len);
            partial.into_iter().filter_map(OnceLock::into_inner).for_each(|part| total.add(&part));
            total
        })
    }

    /// Applies the epilogue to one tile and writes it.
    ///
    /// # Safety
    /// Nobody else may be accessing this tile of `y`.
    #[inline(always)]
    unsafe fn store<const W: usize>(
        &self,
        sums: &[[f32; W]; ROWS],
        block: usize,
        time: usize,
        y: &SharedTensor,
        mut moments: Option<&mut Moments>,
    ) {
        let steps = time..y.len().min(time + W);
        let channels = block * ROWS..y.channels().min((block + 1) * ROWS);
        for (sums, c) in sums.iter().zip(channels) {
            // SAFETY: passed on to the caller.
            let out = unsafe { y.slice_mut(c, steps.clone()) };
            let bias = self.bias.map_or(0.0, |bias| bias[c]);
            match self.epilogue.residual {
                Residual::None => out.iter_mut().zip(sums).for_each(|(y, s)| *y = s + bias),
                Residual::InPlace => out.iter_mut().zip(sums).for_each(|(y, s)| *y += s + bias),
                Residual::Add(residual) => {
                    let residual = &residual.row(c)[steps.clone()];
                    out.iter_mut().zip(sums).zip(residual).for_each(|((y, s), r)| *y = (s + bias) + r);
                }
            }
            self.epilogue.scale.apply(out);
            if let Some(moments) = moments.as_deref_mut() {
                moments.add_samples(c, out);
            }
        }
    }
}

impl Scale {
    pub(super) fn apply(self, row: &mut [f32]) {
        match self {
            Self::One => {}
            Self::Times(factor) => row.iter_mut().for_each(|y| *y *= factor),
            Self::Over(divisor) => row.iter_mut().for_each(|y| *y /= divisor),
        }
    }
}

/// How the tiles of one output are divided between tasks: groups of channel blocks by spans of time tiles.
struct Plan {
    blocks: usize,
    tiles: usize,
    blocks_per_task: usize,
    tiles_per_task: usize,
}

impl Plan {
    /// Splits along time first, and across channels too when that alone gives fewer than four tasks a thread.
    fn new(blocks: usize, tiles: usize, max_tiles_per_task: usize, threads: usize) -> Self {
        let wanted = 4 * threads;
        let tiles_per_task = tiles.clamp(1, max_tiles_per_task);
        let spans = tiles.div_ceil(tiles_per_task);
        let mut blocks_per_task = blocks.max(1);
        if spans < wanted {
            blocks_per_task = (blocks * spans / wanted).max(1);
            if spans * blocks.div_ceil(blocks_per_task) < wanted {
                blocks_per_task = blocks_per_task.min(2);
            }
        }
        Self { blocks, tiles, blocks_per_task, tiles_per_task }
    }

    fn spans(&self) -> usize {
        self.tiles.div_ceil(self.tiles_per_task)
    }

    fn tasks(&self) -> usize {
        self.blocks.div_ceil(self.blocks_per_task) * self.spans()
    }

    fn task(&self, index: usize) -> (Range<usize>, Range<usize>) {
        let part = |i: usize, size: usize, all: usize| i * size..all.min((i + 1) * size);
        (
            part(index / self.spans(), self.blocks_per_task, self.blocks),
            part(index % self.spans(), self.tiles_per_task, self.tiles),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_covers_every_tile_exactly_once() {
        for (blocks, tiles, threads) in [(1, 1, 1), (288, 9, 4), (6, 4000, 8), (96, 1, 64), (3, 17, 2), (0, 5, 2)] {
            let plan = Plan::new(blocks, tiles, 16, threads);
            let mut hits = vec![0; blocks * tiles];
            for task in 0..plan.tasks() {
                let (blocks, columns) = plan.task(task);
                for block in blocks {
                    columns.clone().for_each(|tile| hits[block * tiles + tile] += 1);
                }
            }
            assert!(hits.iter().all(|&h| h == 1), "{blocks} blocks, {tiles} tiles, {threads} threads");
        }
    }
}
