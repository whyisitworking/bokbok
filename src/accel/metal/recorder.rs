//! The steps of one run of the vocoder core.
use super::device::{Buffer, Dispatch, Grid, Push};
use super::{rows, GpuBlock, GpuConv, GpuDecoder, GpuResidualBlock, GpuStage, Lane, MetalVocoder, Work, ROWS, TILE};
use crate::model::{CoreInputs, ResidualBlock, OUTPUT_SLOPE, UPSAMPLE_SLOPE};

/// Lists the steps of one run. The dispatches of a step run at the same time.
pub struct Recorder<'a> {
    core: &'a MetalVocoder,
    work: &'a Work,
    steps: Vec<Vec<Dispatch<'a>>>,
}

impl<'a> Recorder<'a> {
    pub fn record(core: &'a MetalVocoder, work: &'a Work, inputs: &CoreInputs) -> Vec<Vec<Dispatch<'a>>> {
        let mut recorder = Self { core, work, steps: Vec::new() };
        let [first, second] = &core.plan.stages;
        let (frames, steps) = (inputs.decoder.front.len(), inputs.excitation.len());
        recorder.decoder(frames);
        let input_len = 2 * frames;
        let len = input_len * first.upsample.len();
        let features = vec![&work.features; work.lanes.len()];
        recorder.stage(first, &features, input_len, (&work.coarse, inputs.coarse.len()), len, false);
        let streams: Vec<_> = work.lanes.iter().map(|lane| &lane.stream).collect();
        recorder.stage(second, &streams, len, (&work.excitation, steps), steps, true);
        recorder.output(steps);
        recorder.steps
    }

    /// See [`crate::model::VocoderCore::decoder`]. From [`Work::front`] and [`Work::relay`] to [`Work::features`].
    fn decoder(&mut self, frames: usize) {
        let (work, blocks) = (self.work, &self.core.plan.decoder.blocks);
        let mut from = &work.front;
        for (i, block) in blocks.iter().enumerate() {
            let (to, width) = match blocks.get(i + 1) {
                Some(next) => (&work.relay[i % 2], next.conv1.shape.inputs),
                None => (&work.features, block.conv2.shape.outputs),
            };
            self.residual_block(block, from, (to, width), frames);
            from = to;
        }
    }

    /// See [`ResidualBlock`]. `len` is that of the input, and `to` comes with its channels.
    fn residual_block(
        &mut self,
        block: &'a GpuResidualBlock,
        from: &'a Buffer,
        (to, width): (&'a Buffer, usize),
        len: usize,
    ) {
        let core = self.core;
        let (own, other) = (Resources::of(&self.work.lanes[0]), &self.work.lanes[1]);
        let GpuDecoder { identity, repeat, .. } = core.plan.decoder;
        let (inputs, outputs) = (block.conv1.shape.inputs, block.conv1.shape.outputs);
        let output_len = if block.upsample.is_some() { 2 * len } else { len };
        let same = |conv: &GpuConv| Push { pad: (conv.shape.taps / 2) as i32, ..push(output_len) };
        let into_result = |conv| Push { width: width as i32, ..same(conv) };

        self.steps.push(vec![self.moments(from, own, inputs, len)]);
        self.steps.push(vec![self.affine(block.norm1, own, inputs, len)]);
        // The shortcut takes the other lane, so that both branches can run at the same time.
        let doubled = block.upsample.map(|_| repeat);
        self.steps.push(vec![
            self.leaky(from, (own.affine, 0), block.upsample, own.activated, inputs, output_len, ResidualBlock::SLOPE),
            self.leaky(from, (&core.params, identity), doubled, &other.activated, inputs, output_len, 1.0),
        ]);
        self.steps.push(vec![
            self.conv(&block.conv1, own.activated, own.middle, same(&block.conv1)),
            self.conv(&block.shortcut, &other.activated, to, into_result(&block.shortcut)),
        ]);
        self.steps.push(vec![self.moments(own.middle, own, outputs, output_len)]);
        self.steps.push(vec![self.affine(block.norm2, own, outputs, output_len)]);
        let affine = (own.affine, 0);
        let slope = ResidualBlock::SLOPE;
        self.steps.push(vec![self.leaky(own.middle, affine, None, own.activated, outputs, output_len, slope)]);
        let push = Push { flag: 1, ..into_result(&block.conv2) };
        self.steps.push(vec![self.conv(&block.conv2, own.activated, to, push)]);
    }

    /// `double` is where the weights for doubling the time axis are, if that is to happen. `len` is that of the output.
    #[expect(clippy::too_many_arguments, reason = "all of them differ between the calls")]
    fn leaky(
        &self,
        from: &'a Buffer,
        affine: (&'a Buffer, usize),
        double: Option<usize>,
        to: &'a Buffer,
        channels: usize,
        len: usize,
        slope: f32,
    ) -> Dispatch<'a> {
        let kernels = &self.core.kernels;
        let mut bindings = vec![(from, 0), affine];
        bindings.extend(double.map(|weights| (&self.core.params, weights)));
        bindings.push((to, 0));
        Dispatch {
            kernel: if double.is_some() { &kernels.leaky_double } else { &kernels.leaky },
            bindings,
            push: Push { scale: slope, ..push(len) },
            grid: Grid::Invocations([channels / 4, rows(len)]),
        }
    }

    /// Of a signal, into the lane's own buffer for them.
    fn moments(&self, from: &'a Buffer, own: Resources<'a>, channels: usize, len: usize) -> Dispatch<'a> {
        let groups = len.div_ceil(ROWS);
        Dispatch {
            kernel: &self.core.kernels.moments,
            bindings: vec![(from, 0), (own.moments, 0)],
            push: Push { groups: groups as i32, ..push(len) },
            grid: Grid::Invocations([channels / 4, groups]),
        }
    }

    /// Folds the lane's moments, of a signal of this length, with the parameters at this offset.
    fn affine(&self, params: usize, own: Resources<'a>, channels: usize, len: usize) -> Dispatch<'a> {
        Dispatch {
            kernel: &self.core.kernels.affine,
            bindings: vec![(&self.core.params, params), (own.moments, 0), (own.affine, 0)],
            push: Push { groups: len.div_ceil(ROWS) as i32, ..push(len) },
            grid: Grid::Invocations([channels / 4, 1]),
        }
    }

    /// See [`Stage`](crate::model::Stage). `from` has as many buffers as there are streams, and the input is
    /// their average.
    fn stage(
        &mut self,
        stage: &'a GpuStage,
        from: &[&'a Buffer],
        input_len: usize,
        (excitation, excitation_len): (&'a Buffer, usize),
        len: usize,
        mirror: bool,
    ) {
        let lanes = &self.work.lanes;
        let (lane, other) = (&lanes[0], &lanes[1]);
        let channels = stage.channels;
        // Into half precision. The excitation is the average of itself, and a slope of one leaves it alone.
        self.steps.push(vec![
            self.average(from, &lane.activated, stage.upsample[0].shape.inputs, input_len, UPSAMPLE_SLOPE),
            self.average(
                &vec![excitation; lanes.len()],
                &other.activated,
                stage.excitation.shape.inputs,
                excitation_len,
                1.0,
            ),
        ]);

        // Each phase of the upsampling writes every `rate`-th step, for one more step of the input than there is: the
        // second half of its last filter. Padding moves the first few into the halo.
        let rate = stage.upsample.len();
        let phases = stage.upsample.iter().enumerate().map(|(phase, conv)| {
            let shift = phase as i32 - (rate / 2) as i32;
            let push = Push { len: input_len as i32 + 1, pad: 1, dilation: 1, stride: rate as i32, shift, ..push(0) };
            self.conv(conv, &lane.activated, &other.middle, push)
        });
        let excitation = self.conv(&stage.excitation, &other.activated, &lane.stream, push(len));
        let step = phases.chain([excitation]).collect();
        self.steps.push(step);
        // Leaves the upsampled signal alone, which is in the other lane's middle.
        let borrowed = Resources { activated: &other.activated, ..Resources::of(lane) };
        self.blocks(&[(&stage.excitation_block, borrowed)], channels, len);
        self.steps.push(vec![Dispatch {
            kernel: &self.core.kernels.add,
            bindings: vec![(&other.middle, 0), (&lane.stream, 0), (&other.stream, 0)],
            push: Push { flag: mirror.into(), ..push(len) },
            grid: Grid::Invocations([channels / 4, len]),
        }]);
        let copies = lanes[2..].iter().map(|copy| Dispatch {
            kernel: &self.core.kernels.copy,
            bindings: vec![(&lane.stream, 0), (&copy.stream, 0)],
            push: push(len),
            grid: Grid::Invocations([channels / 4, len]),
        });
        let copies: Vec<_> = copies.collect();
        if !copies.is_empty() {
            self.steps.push(copies);
        }
        let all: Vec<_> = stage.blocks.iter().zip(lanes.iter().map(Resources::of)).collect();
        self.blocks(&all, channels, len);
    }

    /// The last convolution, from the streams to the spectrum.
    fn output(&mut self, len: usize) {
        let (work, conv) = (self.work, &self.core.plan.spectrum);
        let activated = &work.lanes[0].activated;
        let streams: Vec<_> = work.lanes.iter().map(|lane| &lane.stream).collect();
        self.steps.push(vec![self.average(&streams, activated, conv.shape.inputs, len, OUTPUT_SLOPE)]);
        let push = Push { pad: (conv.shape.taps / 2) as i32, ..push(len) };
        self.steps.push(vec![self.conv(conv, activated, &work.spectrum, push)]);
    }

    /// See [`SnakeBlock`](crate::model::SnakeBlock). Works in place, on all the given blocks at the same time.
    fn blocks(&mut self, blocks: &[(&'a GpuBlock, Resources<'a>)], channels: usize, len: usize) {
        let kernels = &self.core.kernels;
        let push = push(len);
        let layers = blocks.iter().map(|(block, _)| block.layers.len()).max().unwrap_or(0);
        for i in 0..layers {
            let residual = i % 2 == 1;
            let running = || blocks.iter().filter_map(|(block, own)| Some((block.layers.get(i)?, own)));
            let from = |own: &Resources<'a>| if residual { own.middle } else { own.stream };
            let to = |own: &Resources<'a>| if residual { own.stream } else { own.middle };
            let moments = running().map(|(_, own)| self.moments(from(own), *own, channels, len));
            let affine = running().map(|((conv, _), own)| self.affine(conv.params, *own, channels, len));
            let snake = running().map(|((conv, _), own)| Dispatch {
                kernel: &kernels.snake,
                bindings: vec![(from(own), 0), (&self.core.params, conv.params), (own.affine, 0), (own.activated, 0)],
                push,
                grid: Grid::Invocations([channels / 4, rows(len)]),
            });
            let convs = running().map(|((conv, dilation), own)| {
                let reach = (conv.shape.taps - 1) * dilation;
                let push = Push { dilation: *dilation as i32, pad: (reach / 2) as i32, flag: residual.into(), ..push };
                self.conv(conv, own.activated, to(own), push)
            });
            let steps = [moments.collect(), affine.collect(), snake.collect(), convs.collect()];
            self.steps.extend(steps);
        }
    }

    fn average(&self, from: &[&'a Buffer], to: &'a Buffer, channels: usize, len: usize, slope: f32) -> Dispatch<'a> {
        Dispatch {
            kernel: &self.core.kernels.average,
            // The kernel has room for three, and does not look at the last if there are only two.
            bindings: vec![(from[0], 0), (from[1], 0), (from[from.len() - 1], 0), (to, 0)],
            push: Push { scale: slope, ..push(len) },
            grid: Grid::Invocations([channels / 4, rows(len)]),
        }
    }

    /// The output has no channels but the convolution's, unless `push` says so.
    fn conv(&self, conv: &GpuConv, from: &'a Buffer, to: &'a Buffer, push: Push) -> Dispatch<'a> {
        let core = self.core;
        let width = if push.width == 0 { conv.shape.outputs as i32 } else { push.width };
        let push = Push { width, ..push };
        let tiles = (push.len as usize).div_ceil(TILE);
        Dispatch {
            kernel: &core.kernels.convs[conv.kernel].1,
            bindings: vec![(from, 0), (&core.weights, conv.weights), (&core.params, conv.params), (to, 0)],
            push,
            grid: Grid::SimdGroups(tiles * conv.shape.outputs / conv.shape.width()),
        }
    }
}

/// A [`Lane`]'s buffers, or some of another's.
#[derive(Clone, Copy)]
struct Resources<'a> {
    stream: &'a Buffer,
    middle: &'a Buffer,
    activated: &'a Buffer,
    moments: &'a Buffer,
    affine: &'a Buffer,
}

impl<'a> Resources<'a> {
    fn of(lane: &'a Lane) -> Self {
        let Lane { stream, middle, activated, moments, affine } = lane;
        Self { stream, middle, activated, moments, affine }
    }
}

fn push(len: usize) -> Push {
    Push { len: len as i32, dilation: 1, stride: 1, ..Push::default() }
}

#[cfg(test)]
pub mod tests {
    use super::super::{Shape, Sizes, HALO};
    use super::*;
    use crate::accel::job::VocoderJob;
    use crate::accel::self_test::made_up_inputs;
    use crate::accel::tests::model;
    use crate::runtime::Runtime;
    use std::collections::HashSet;
    use std::ptr::from_ref;

    /// The bytes of its first buffers that a dispatch reads, and those of the next ones that it writes, both from the
    /// offset it binds them at. Says the same as the kernels, because Metal's own checks miss the matrix products.
    fn extents(backend: &MetalVocoder, dispatch: &Dispatch) -> (Vec<usize>, Vec<usize>) {
        let kernels = &backend.kernels;
        let push = dispatch.push;
        let row = |t: i32| usize::try_from(HALO as i32 + t).expect("a step before the halo");
        match dispatch.grid {
            Grid::SimdGroups(groups) => {
                let (shape, _) = kernels.convs.iter().find(|(_, k)| std::ptr::eq(k, dispatch.kernel)).unwrap();
                let Shape { inputs, outputs, taps } = *shape;
                let parts = outputs / shape.width();
                let steps = (groups / parts * TILE) as i32;
                assert!(groups % parts == 0 && steps >= push.len, "{shape:?}: {push:?}");
                let _ = (row(-push.pad), row(push.shift));
                let read = row(steps - 1 - push.pad + (taps as i32 - 1) * push.dilation) + 1;
                let width = push.width as usize;
                assert!(width >= outputs);
                let written = width * row(push.shift + (steps - 1) * push.stride) + outputs;
                (vec![2 * inputs * read, 2 * taps * inputs * outputs, 4 * outputs], vec![4 * written])
            }
            Grid::Invocations([fours, count]) => {
                // Those that make the input of a convolution write its halos too.
                let makes_halos = [&kernels.snake, &kernels.leaky, &kernels.leaky_double, &kernels.average];
                let makes_halos = makes_halos.into_iter().any(|kernel| std::ptr::eq(dispatch.kernel, kernel));
                assert!(!makes_halos || count == rows(push.len as usize), "{push:?}");
                let signal = 16 * fours * row(push.len);
                let is = |kernel| std::ptr::eq(dispatch.kernel, kernel);
                if is(&kernels.moments) {
                    assert_eq!(count, push.groups as usize);
                    (vec![signal], vec![32 * fours * count])
                } else if is(&kernels.affine) {
                    (vec![64 * fours, 32 * fours * push.groups as usize], vec![32 * fours])
                } else if is(&kernels.snake) {
                    (vec![signal, 64 * fours, 32 * fours], vec![8 * fours * count])
                } else if is(&kernels.leaky) {
                    (vec![signal, 32 * fours], vec![8 * fours * count])
                } else if is(&kernels.leaky_double) {
                    let half = 16 * fours * row(push.len / 2);
                    (vec![half, 32 * fours, 64 * fours], vec![8 * fours * count])
                } else if is(&kernels.add) {
                    assert_eq!(count, push.len as usize);
                    (vec![signal], vec![signal; 2])
                } else if is(&kernels.copy) {
                    assert_eq!(count, push.len as usize);
                    (vec![signal], vec![signal])
                } else {
                    assert!(is(&kernels.average));
                    (vec![signal; 3], vec![8 * fours * count])
                }
            }
        }
    }

    /// Checks that every dispatch stays inside its buffers, and that none writes what another of its step uses.
    pub fn assert_steps_are_sound(
        steps: &[Vec<Dispatch>],
        extents: impl Fn(&Dispatch) -> (Vec<usize>, Vec<usize>),
        label: &str,
    ) {
        for step in steps {
            let (mut read, mut written, mut rows) = (HashSet::new(), HashSet::new(), HashSet::new());
            for dispatch in step {
                let (reads, writes) = extents(dispatch);
                assert_eq!(reads.len() + writes.len(), dispatch.bindings.len());
                let sizes = reads.iter().chain(&writes);
                for (i, ((buffer, offset), bytes)) in dispatch.bindings.iter().zip(sizes).enumerate() {
                    let over = (offset + bytes).saturating_sub(buffer.size());
                    assert_eq!(over, 0, "{label}, buffer {i}: {:?}", dispatch.push);
                    let buffer = from_ref::<Buffer>(buffer);
                    if i < reads.len() {
                        read.insert(buffer);
                        continue;
                    }
                    // Only the phases of an upsampling share an output, and take turns there.
                    let Push { shift, stride, .. } = dispatch.push;
                    assert!(rows.insert((buffer, shift.rem_euclid(stride))), "{label}: two write the same rows");
                    assert!(written.insert(buffer) || stride > 1, "{label}: two write the same buffer");
                }
            }
            assert!(read.is_disjoint(&written), "{label}: read and written in one step");
        }
    }

    #[test]
    fn nothing_reaches_past_a_buffer_or_races() {
        for name in ["nano.ktw", "pico.ktw", "mini.ktw"] {
            let Some(model) = model(name) else { return };
            let core = model.vocoder_core();
            let Ok(backend) = MetalVocoder::new(core) else {
                assert!(std::env::var_os("BB_REQUIRE_GPU").is_none());
                return;
            };
            let rt = &mut Runtime::new(1).unwrap();
            for frames in (1..=70).chain([127, 128, 129, 700]) {
                let inputs = made_up_inputs(rt, core, frames, 3);
                let sizes = Sizes::new(&backend.plan, &inputs);
                let work = Work::new(&backend.gpu, &sizes).unwrap();
                let steps = Recorder::record(&backend, &work, &inputs);
                assert_steps_are_sound(&steps, |d| extents(&backend, d), &format!("{name}, {frames} frames"));
            }
        }
    }
}
