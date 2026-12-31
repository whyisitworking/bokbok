//! Every kind of step against the CPU, on made-up numbers.
use super::super::super::attention::attend as attend_on_cpu;
use super::super::super::language::tests::closeness;
use super::super::super::layers::{Context, Past};
use super::super::super::sampling::Random;
use super::*;
use crate::accel::tests::share_gpu;
use crate::kernels::{gelu_exact, layer_norm, mish, silu};
use crate::tensor::Scratch;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

const LENGTHS: [usize; 9] = [1, 2, 3, 4, 5, 63, 64, 65, 257];
const PATIENCE: Duration = Duration::from_secs(20);

struct Bench {
    device: Device,
    rt: Runtime,
    random: Random,
}

impl Bench {
    /// None without a GPU, unless `BB_REQUIRE_GPU` is set.
    fn new() -> Option<Self> {
        let device = Device::open();
        assert!(device.is_ok() || std::env::var_os("BB_REQUIRE_GPU").is_none());
        let device = device.inspect_err(|error| eprintln!("skipped: {error}")).ok()?;
        Some(Self { device, rt: Runtime::new(4).unwrap(), random: Random::new(7, 0) })
    }

    fn numbers(&mut self, count: usize, scale: f32) -> Vec<f32> {
        let mut all = vec![0.0; count];
        self.random.normal(&mut all);
        all.iter_mut().for_each(|x| *x *= scale);
        all
    }

    /// Numbers that halves hold exactly, so that both sides start from the same.
    fn tensor(&mut self, channels: usize, len: usize, scale: f32) -> Tensor {
        let numbers = rounded(&self.numbers(channels * len, scale));
        Tensor::from_rows(&self.rt.scratch, channels, len, |c, row| row.copy_from_slice(&numbers[c * len..][..len]))
    }

    fn halves(&mut self, x: &Tensor, stride: usize) -> Buffer {
        let size = 8 * x.channels().div_ceil(4) * stride;
        let mut buffer = self.device.gpu.buffer(size, Placement::Upload, true).unwrap();
        write(&mut self.rt, x, &mut buffer, 0, stride);
        buffer
    }

    fn singles(&self, x: &Tensor, stride: usize) -> Buffer {
        let mut buffer = self.room(x.channels(), stride, false);
        let all = buffer.singles_mut();
        all.fill(0.0);
        for (c, row) in x.rows().enumerate() {
            row.iter().enumerate().for_each(|(t, x)| all[4 * (c / 4 * stride + t) + c % 4] = *x);
        }
        buffer
    }

    /// For results.
    fn room(&self, channels: usize, stride: usize, halves: bool) -> Buffer {
        let size = if halves { 8 } else { 16 } * channels.div_ceil(4) * stride;
        self.device.gpu.buffer(size, Placement::Readback, halves).unwrap()
    }

    /// Runs the steps, and compares with what the CPU made.
    fn check(&self, steps: &[Dispatch], what: &str, limit: f64, read: impl FnOnce() -> Vec<f32>, expected: &Tensor) {
        self.device.run(steps, PATIENCE).unwrap();
        let actual = read();
        let expected: Vec<f32> = expected.rows().flatten().copied().collect();
        assert!(actual.iter().all(|x| x.is_finite()), "{what}: not finite");
        let closeness = closeness(&expected, &actual);
        assert!(closeness > limit, "{what}: {closeness:.1} dB");
    }
}

fn rounded(x: &[f32]) -> Vec<f32> {
    let (mut halves, mut back) = (vec![0; x.len()], vec![0.0; x.len()]);
    half::from_singles(x, &mut halves);
    half::to_singles(&halves, &mut back);
    back
}

/// `[channels][len]` of a buffer whose groups are `stride` apart.
fn values(buffer: &Buffer, halves: bool, [channels, len]: [usize; 2], stride: usize) -> Vec<f32> {
    let bits = buffer.for_tests();
    let mut all = vec![0.0; bits.len() / if halves { 1 } else { 2 }];
    if halves {
        half::to_singles(&bits, &mut all);
    } else {
        all.iter_mut().zip(bits.as_chunks::<2>().0).for_each(|(x, [low, high])| {
            *x = f32::from_bits(u32::from(*low) | u32::from(*high) << 16);
        });
    }
    (0..channels).flat_map(|c| (0..len).map(move |t| 4 * (c / 4 * stride + t) + c % 4)).map(|at| all[at]).collect()
}

/// `y[o][t] = bias[o] + sum of weights[o][i][tap] * x[i][t + tap - back]`, where `x` has `tail` before it.
fn convolve(
    rt: &Runtime,
    w: &[f32],
    bias: &[f32],
    x: &Tensor,
    tail: Option<&Tensor>,
    taps: usize,
    back: usize,
) -> Tensor {
    let at = |i: usize, t: isize| match (usize::try_from(t), tail) {
        (Ok(t), _) => x.row(i).get(t).copied().unwrap_or(0.0),
        (Err(_), Some(tail)) => tail.row(i)[(back as isize + t) as usize],
        (Err(_), None) => 0.0,
    };
    Tensor::from_rows(&rt.scratch, bias.len(), x.len(), |o, row| {
        for (t, y) in row.iter_mut().enumerate() {
            let mut sum = f64::from(bias[o]);
            for i in 0..x.channels() {
                for tap in 0..taps {
                    let weight = w[(o * x.channels() + i) * taps + tap];
                    sum += f64::from(weight) * f64::from(at(i, (t + tap) as isize - back as isize));
                }
            }
            *y = sum as f32;
        }
    })
}

#[test]
fn linear_layers_match() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new() else { return };
    let shape = [80, 128, 1];
    let (weights, bias) = (rounded(&b.numbers(80 * 128, 0.1)), b.numbers(80, 1.0));
    let layer = GpuLayer::new(&b.device, &weights, Some(&bias), shape).unwrap();
    for len in LENGTHS {
        let (axis, x, before) = (Axis::new(len), b.tensor(128, len, 1.0), b.tensor(80, len, 1.0));
        let input = b.halves(&x, axis.stride);
        for (active, name) in [(Active::None, "none"), (Active::Gelu, "gelu"), (Active::Silu, "silu")] {
            let mut expected = convolve(&b.rt, &weights, &bias, &x, None, 1, 0);
            match active {
                Active::None => (),
                Active::Gelu => gelu_exact(&mut b.rt.pool, &mut expected),
                Active::Silu => silu(&mut b.rt.pool, &mut expected),
            }
            let y = b.room(80, axis.stride, true);
            let steps = [linear(&b.device.kernels, &input, &layer, active, &y, axis)];
            let read = || values(&y, true, [80, len], axis.stride);
            b.check(&steps, &format!("{len} steps, {name}"), 50.0, read, &expected);
        }
        for add in [false, true] {
            let mut expected = convolve(&b.rt, &weights, &bias, &x, None, 1, 0);
            if add {
                expected
                    .rows_mut()
                    .zip(before.rows())
                    .for_each(|(y, x)| y.iter_mut().zip(x).for_each(|(y, x)| *y += x));
            }
            let y = b.singles(&before, axis.stride);
            let steps = [linear_add(&b.device.kernels, &input, &layer, &y, axis, add)];
            let read = || values(&y, false, [80, len], axis.stride);
            b.check(&steps, &format!("{len} steps, add {add}"), 50.0, read, &expected);
        }
    }
}

#[test]
fn causal_convolutions_match() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new() else { return };
    for taps in TAPS {
        let (weights, bias) = (rounded(&b.numbers(24 * 16 * taps, 0.2)), b.numbers(24, 1.0));
        let layer = GpuLayer::new(&b.device, &weights, Some(&bias), [24, 16, taps]).unwrap();
        for len in LENGTHS {
            let (axis, x, before) = (Axis::new(len), b.tensor(16, len, 1.0), b.tensor(24, len, 1.0));
            let input = b.halves(&x, axis.stride);
            // With zeros before it, with the end of a clip, and looking ahead.
            for (back, has_tail, add) in [(taps - 1, false, false), (taps - 1, true, true), (0, false, false)] {
                let tail = b.tensor(16, taps - 1, 1.0);
                let tail = has_tail.then_some(&tail);
                let mut expected = convolve(&b.rt, &weights, &bias, &x, tail, taps, back);
                if add {
                    let rows = expected.rows_mut().zip(before.rows());
                    rows.for_each(|(y, x)| y.iter_mut().zip(x).for_each(|(y, x)| *y += x));
                }
                let tail = tail.map(|tail| b.halves(tail, back));
                let y = b.singles(&before, axis.stride);
                let steps = [causal(&b.device.kernels, &input, &layer, tail.as_ref(), &y, axis, back, add)];
                let what = format!("{taps} taps, {len} steps, {back} back, tail {has_tail}");
                b.check(&steps, &what, 50.0, || values(&y, false, [24, len], axis.stride), &expected);
            }
        }
    }
}

#[test]
fn norms_match() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new() else { return };
    let (gain, offset, extra) = (b.numbers(64, 1.0), b.numbers(64, 0.5), b.numbers(64, 1.0));
    let extra_buffer = b.device.channels(&extra).unwrap();
    for least in [1e-5, 1e-12] {
        let own = GpuNorm::new(&b.device, &gain, &offset, least).unwrap();
        for len in LENGTHS {
            // Also numbers whose squares halves could not hold, and ones for which `least` counts.
            for scale in [0.003, 1.0, 200.0] {
                let (axis, x) = (Axis::new(len), b.tensor(64, len, scale));
                let input = b.singles(&x, axis.stride);
                for (kind, mishes, halves) in [
                    (NormKind::Halves, false, true),
                    (NormKind::Singles, false, false),
                    (NormKind::MishHalves, true, true),
                    (NormKind::MishSingles, true, false),
                ] {
                    for with_extra in [false, true] {
                        let mut expected =
                            Tensor::from_rows(&b.rt.scratch, 64, len, |c, y| y.copy_from_slice(x.row(c)));
                        layer_norm(&mut b.rt.pool, &mut expected, Some((&gain, &offset)), least);
                        if mishes {
                            mish(&mut b.rt.pool, &mut expected);
                        }
                        if with_extra {
                            expected.rows_mut().zip(&extra).for_each(|(y, x)| y.iter_mut().for_each(|y| *y += x));
                        }
                        let y = b.room(64, axis.stride, halves);
                        let added = with_extra.then_some(&extra_buffer);
                        let steps = [norm(&b.device.kernels, &input, &own, kind, added, &y, axis)];
                        let what = format!("{len} steps, scale {scale}, least {least}, mish {mishes}, halves {halves}");
                        b.check(&steps, &what, 50.0, || values(&y, halves, [64, len], axis.stride), &expected);
                    }
                }
            }
        }
    }
}

#[test]
fn copies_match() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new() else { return };
    for len in LENGTHS {
        let (axis, x) = (Axis::new(len), b.tensor(32, len, 1.0));
        let (singles, halves) = (b.singles(&x, axis.stride), b.halves(&x, axis.stride));
        let twice = Axis::new(2 * len);
        let kernels = &b.device.kernels;
        let whole = |axis: Axis, slope, twice| Stretch { groups: 8, len: axis.len, padded: axis.stride, twice, slope };
        let read = |y: &Buffer, axis: Axis| values(y, true, [32, axis.stride], axis.stride);
        let expected = |axis: Axis, f: &dyn Fn(&[f32], usize) -> f32| -> Vec<f32> {
            let steps = |c: usize| (0..axis.stride).map(move |t| (c, t));
            (0..32).flat_map(steps).map(|(c, t)| if t < axis.len { f(x.row(c), t) } else { 0.0 }).collect()
        };

        let y = b.room(32, axis.stride, true);
        b.device
            .run(&[halve(kernels, (&singles, axis.group(0)), (&y, axis.group(0)), whole(axis, 1.0, false))], PATIENCE)
            .unwrap();
        assert_eq!(read(&y, axis), expected(axis, &|row, t| row[t]), "{len} steps");

        let y = b.room(32, twice.stride, true);
        b.device
            .run(&[halve(kernels, (&singles, axis.group(0)), (&y, twice.group(0)), whole(twice, 1.0, true))], PATIENCE)
            .unwrap();
        assert_eq!(read(&y, twice), expected(twice, &|row, t| row[t / 2]), "{len} steps, twice");

        let y = b.room(32, axis.stride, true);
        b.device
            .run(&[halve(kernels, (&singles, axis.group(0)), (&y, axis.group(0)), whole(axis, 0.01, false))], PATIENCE)
            .unwrap();
        let leaky = expected(axis, &|row, t| if row[t] < 0.0 { 0.01 * row[t] } else { row[t] });
        assert!(closeness(&leaky, &read(&y, axis)) > 50.0, "{len} steps, leaky");

        // The last step of groups 3 and 4, to step 2 of groups 1 and 2.
        let mut y = b.room(12, 5, true);
        y.halves_mut().fill(0);
        let from = Place { step: len - 1, group: 3, stride: axis.stride };
        let what = Stretch { groups: 2, len: 1, padded: 1, twice: false, slope: 1.0 };
        b.device
            .run(&[copy(kernels, (&halves, from), (&y, Place { step: 2, group: 1, stride: 5 }), what)], PATIENCE)
            .unwrap();
        for (at, y) in values(&y, true, [12, 5], 5).into_iter().enumerate() {
            let (c, t) = (at / 5, at % 5);
            assert_eq!(y, if c >= 4 && t == 2 { x.row(8 + c)[len - 1] } else { 0.0 }, "{len} steps: {c}, {t}");
        }
    }
}

/// Queries, keys and values for `len` steps after a clip, of which the last `len` go to the GPU as new ones.
fn check_attention(b: &mut Bench, clip: usize, len: usize, scale: f32, relative: bool) {
    let axis = Axis::new(len);
    let all = b.tensor(3 * WIDTH, clip + len, scale);
    // What fills up the last four steps must not count, however large.
    let rest = b.tensor(3 * WIDTH, axis.stride, 3.0 * scale);
    let new = Tensor::from_rows(&b.rt.scratch, 3 * WIDTH, axis.stride, |c, row| {
        row.copy_from_slice(rest.row(c));
        row[..len].copy_from_slice(&all.row(c)[clip..]);
    });
    let reach = (clip + len).next_multiple_of(4) + 4;
    let table = b.tensor(WIDTH, 2 * reach + 1, 1.0);
    let biases = [rounded(&b.numbers(WIDTH, 0.5)), rounded(&b.numbers(WIDTH, 0.5))];
    let distances = Relative { distances: &table, reach, biases: [&biases[0], &biases[1]] };
    let mut cx = Context { rt: &mut b.rt, past: Past::None, halves: false };
    // The CPU gets the clip as part of the input, and its result for the new steps is the same.
    let whole = attend_on_cpu(&mut cx, &all, relative.then_some(&distances));
    let expected = Tensor::from_rows(&Scratch::new(), WIDTH, len, |c, row| row.copy_from_slice(&whole.row(c)[clip..]));
    let projected = b.halves(&new, axis.stride);
    let stored = (clip > 0).then(|| {
        let kept = Tensor::from_rows(&b.rt.scratch, 2 * WIDTH, clip, |c, row| {
            row.copy_from_slice(&all.row(WIDTH + c)[..clip]);
        });
        b.halves(&kept, clip)
    });
    let on_gpu = Distances::new(&b.device, &mut b.rt, &distances).unwrap();
    let mut room = AttentionRoom::new(&b.device, axis.stride, clip + axis.stride).unwrap();
    room.context = b.room(WIDTH, axis.stride, true);
    let heads = Heads { clip, keys: clip + len };
    let stored = stored.as_ref().unwrap_or(&projected);
    let steps = attend(&b.device.kernels, &projected, stored, relative.then_some(&on_gpu), &room, axis, heads);
    let what = format!("{len} steps after {clip}, scale {scale}, relative {relative}");
    b.check(&steps, &what, 50.0, || values(&room.context, true, [WIDTH, len], axis.stride), &expected);
}

#[test]
fn attention_matches() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new() else { return };
    for clip in [0, 4, 8, 180, 488] {
        for len in [1, 4, 5, 63, 130, 700] {
            for relative in [false, true] {
                check_attention(&mut b, clip, len, 1.0, relative);
            }
        }
    }
}

/// Queries and keys so large that the scores reach from -60 to 60 and more: only a few keys count then.
#[test]
fn far_apart_scores_do_not_overflow() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new() else { return };
    for relative in [false, true] {
        check_attention(&mut b, 8, 130, 4.0, relative);
    }
}

/// What each kind of step costs, if that is asked for.
#[derive(Default)]
pub struct Costs(pub Option<RefCell<BTreeMap<String, Cost>>>);

#[derive(Clone, Copy, Default)]
pub struct Cost {
    pub steps: usize,
    pub seconds: f64,
    /// Multiplications with an addition.
    pub products: f64,
}

impl Kernels {
    pub fn name(&self, kernel: &Kernel) -> String {
        let same = |other: &&Kernel| std::ptr::eq(kernel, *other);
        let kinds: [(&str, Vec<&Kernel>); 8] = [
            ("linear", self.linear.iter().chain([&self.linear_add]).collect()),
            ("causal convolution", self.causal.iter().collect()),
            ("norm", self.norm.iter().collect()),
            ("copy", vec![&self.copy, &self.copy_halves]),
            ("scores", vec![&self.scores]),
            ("scores with distances", vec![&self.scores_relative]),
            ("softmax", vec![&self.softmax]),
            ("context", vec![&self.context]),
        ];
        kinds.iter().find(|(_, kernels)| kernels.iter().any(same)).expect("a known kernel").0.to_owned()
    }
}

impl Device {
    /// Runs the steps kind by kind, those of each kind together, and adds up the times. That spoils what is in the
    /// buffers, but not the time it takes.
    pub fn measure(&self, steps: &[Dispatch], patience: Duration, name: impl Fn(&Kernel) -> String) -> Result<()> {
        let Some(costs) = &self.costs.0 else { return Ok(()) };
        let mut kinds: BTreeMap<String, Vec<Dispatch>> = BTreeMap::new();
        for step in steps {
            let bindings = step.bindings.iter().map(|binding| match binding {
                Binding::Texels(x) => Binding::Texels(x),
                AllTexels(x) => AllTexels(x),
                Binding::Storage(x, range) => Binding::Storage(x, range.clone()),
                AllStorage(x) => AllStorage(x),
            });
            let copy = Dispatch { bindings: bindings.collect(), ..*step };
            kinds.entry(name(step.kernel)).or_default().push(copy);
        }
        for (name, steps) in kinds {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let start = Instant::now();
                for part in steps.chunks(MAX_DISPATCHES as usize) {
                    self.gpu.submit(part, patience)?;
                }
                self.gpu.wait()?;
                best = best.min(start.elapsed().as_secs_f64());
            }
            let products = |step: &Dispatch| 16.0 * step.products as f64 * f64::from(step.push.len * step.push.outputs);
            let mut costs = costs.borrow_mut();
            let cost = costs.entry(name).or_default();
            cost.steps += steps.len();
            cost.seconds += best;
            cost.products += steps.iter().map(products).sum::<f64>();
        }
        Ok(())
    }
}
