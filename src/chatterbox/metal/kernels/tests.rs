//! Every kind of step against the CPU, on made-up numbers; and where the kernels read and write.
use super::super::super::attention::attend as attend_on_cpu;
use super::super::super::language::tests::closeness;
use super::super::super::layers::{Context, Past};
use super::super::super::sampling::Random;
use super::*;
use crate::accel::metal::device::Grid;
use crate::accel::tests::share_gpu;
use crate::kernels::{gelu_exact, layer_norm, mish, silu};
use crate::tensor::Scratch;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::ptr::from_ref;
use std::time::Instant;

const LENGTHS: [usize; 9] = [1, 2, 3, 4, 5, 63, 64, 65, 257];
const PATIENCE: Duration = Duration::from_secs(20);
/// The convolutions have these many taps.
const TAPS: [usize; 3] = [3, 4, 5];

struct Bench {
    device: Device,
    rt: Runtime,
    random: Random,
}

impl Device {
    /// None without a GPU, unless `BB_REQUIRE_GPU` is set.
    fn for_tests(convs: &[Shape], linears: &[(Shape, Active)]) -> Option<Self> {
        let device = Gpu::open().and_then(|gpu| Self::with(gpu, convs, linears));
        assert!(device.is_ok() || std::env::var_os("BB_REQUIRE_GPU").is_none());
        device.inspect_err(|error| eprintln!("skipped: {error}")).ok()
    }

    pub fn open() -> Result<Self> {
        Self::new(Gpu::open()?)
    }
}

impl Bench {
    /// With kernels for layers of this size, `[outputs, inputs, taps]`.
    fn new(layers: &[[usize; 3]]) -> Option<Self> {
        let convs: Vec<_> = layers.iter().map(|size| shape(*size)).collect();
        let linears: Vec<_> = convs
            .iter()
            .filter(|shape| shape.taps == 1)
            .flat_map(|shape| [Active::None, Active::Gelu, Active::Silu].map(|active| (*shape, active)))
            .collect();
        let device = Device::for_tests(&convs, &linears)?;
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

    fn halves(&mut self, x: &Tensor, axis: Axis) -> Buffer {
        let mut buffer = self.device.halves(x.channels(), axis.stride).unwrap();
        write_halves(&mut self.rt, x, &mut buffer);
        buffer
    }

    /// Without halos.
    fn bare_halves(&self, x: &Tensor) -> Buffer {
        let mut buffer = self.device.bare_halves(x.channels(), x.len()).unwrap();
        for (c, row) in x.rows().enumerate() {
            let to = buffer.halves_mut()[c..].iter_mut().step_by(x.channels());
            to.zip(row).for_each(|(to, x)| *to = half::from_f32(*x));
        }
        buffer
    }

    fn singles(&mut self, x: &Tensor, axis: Axis) -> Buffer {
        let mut buffer = self.device.singles(x.channels(), axis.stride).unwrap();
        write(&mut self.rt, x, &mut buffer);
        buffer
    }

    fn run(&self, steps: &[Vec<Dispatch>]) {
        self.device.run(steps, PATIENCE).unwrap();
    }
}

/// Compares with what the CPU made.
fn compare(what: &str, limit: f64, actual: &[f32], expected: &Tensor) {
    let expected: Vec<f32> = expected.rows().flatten().copied().collect();
    assert!(actual.iter().all(|x| x.is_finite()), "{what}: not finite");
    let closeness = closeness(&expected, actual);
    assert!(closeness > limit, "{what}: {closeness:.1} dB");
}

fn rounded(x: &[f32]) -> Vec<f32> {
    let (mut halves, mut back) = (vec![0; x.len()], vec![0.0; x.len()]);
    half::from_singles(x, &mut halves);
    half::to_singles(&halves, &mut back);
    back
}

/// `[channels][len]` of a buffer with halos.
fn values(buffer: &mut Buffer, halves: bool, [channels, len]: [usize; 2]) -> Vec<f32> {
    let all = if halves {
        let bits = buffer.halves_mut();
        let mut all = vec![0.0; bits.len()];
        half::to_singles(bits, &mut all);
        all
    } else {
        buffer.singles().to_vec()
    };
    (0..channels).flat_map(|c| (0..len).map(move |t| (HALO + t) * padded(channels) + c)).map(|at| all[at]).collect()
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

fn add_to(y: &mut Tensor, x: &Tensor) {
    y.rows_mut().zip(x.rows()).for_each(|(y, x)| y.iter_mut().zip(x).for_each(|(y, x)| *y += x));
}

#[test]
fn linear_layers_match() {
    let _gpu = share_gpu();
    let size = [80, 128, 1];
    let Some(mut b) = Bench::new(&[size]) else { return };
    let (weights, bias) = (rounded(&b.numbers(80 * 128, 0.1)), b.numbers(80, 1.0));
    let layer = GpuLayer::new(&b.device, &weights, Some(&bias), size).unwrap();
    for len in LENGTHS {
        let (axis, x, before) = (Axis::new(len), b.tensor(128, len, 1.0), b.tensor(80, len, 1.0));
        let input = b.halves(&x, axis);
        for (active, name) in [(Active::None, "none"), (Active::Gelu, "gelu"), (Active::Silu, "silu")] {
            let mut expected = convolve(&b.rt, &weights, &bias, &x, None, 1, 0);
            match active {
                Active::None => (),
                Active::Gelu => gelu_exact(&mut b.rt.pool, &mut expected),
                Active::Silu => silu(&mut b.rt.pool, &mut expected),
            }
            let mut y = b.device.halves(80, axis.stride).unwrap();
            b.run(&[vec![linear(&b.device.kernels, &input, &layer, active, &y, axis)]]);
            compare(&format!("{len} steps, {name}"), 50.0, &values(&mut y, true, [80, len]), &expected);
        }
        for add in [false, true] {
            let mut expected = convolve(&b.rt, &weights, &bias, &x, None, 1, 0);
            if add {
                add_to(&mut expected, &before);
            }
            let mut y = b.singles(&before, axis);
            b.run(&[vec![linear_add(&b.device.kernels, &input, &layer, &y, axis, add)]]);
            compare(&format!("{len} steps, add {add}"), 50.0, &values(&mut y, false, [80, len]), &expected);
        }
    }
}

#[test]
fn causal_convolutions_match() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new(&TAPS.map(|taps| [24, 16, taps])) else { return };
    for taps in TAPS {
        let (weights, bias) = (rounded(&b.numbers(24 * 16 * taps, 0.2)), b.numbers(24, 1.0));
        let layer = GpuLayer::new(&b.device, &weights, Some(&bias), [24, 16, taps]).unwrap();
        for len in LENGTHS {
            let (axis, x, before) = (Axis::new(len), b.tensor(16, len, 1.0), b.tensor(24, len, 1.0));
            // The same one for all, so that each has to do away with what the last one put in front.
            let input = b.halves(&x, axis);
            // With zeros before it, with the end of a clip, and looking ahead.
            for (back, has_tail, add) in [(taps - 1, true, true), (taps - 1, false, false), (0, false, false)] {
                let tail = b.tensor(16, taps - 1, 1.0);
                let tail = has_tail.then_some(&tail);
                let mut expected = convolve(&b.rt, &weights, &bias, &x, tail, taps, back);
                if add {
                    add_to(&mut expected, &before);
                }
                let tail = tail.map(|tail| b.bare_halves(tail));
                let mut y = b.singles(&before, axis);
                let kernels = &b.device.kernels;
                let mut steps = vec![vec![causal(kernels, &input, &layer, &y, axis, back, add)]];
                if back > 0 {
                    steps.insert(0, vec![front(kernels, tail.as_ref(), &input, &layer)]);
                }
                b.run(&steps);
                let what = format!("{taps} taps, {len} steps, {back} back, tail {has_tail}");
                compare(&what, 50.0, &values(&mut y, false, [24, len]), &expected);
            }
        }
    }
}

#[test]
fn norms_match() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new(&[]) else { return };
    // The last of these is not a multiple of four times the SIMD width.
    for channels in [64, 256, 336] {
        let (gain, offset, extra) = (b.numbers(channels, 1.0), b.numbers(channels, 0.5), b.numbers(channels, 1.0));
        let extra_buffer = b.device.channels(&extra).unwrap();
        for least in [1e-5, 1e-12] {
            let own = GpuNorm::new(&b.device, &gain, &offset, least).unwrap();
            for len in LENGTHS {
                // Also numbers whose squares halves could not hold, and ones for which `least` counts.
                for scale in [0.003, 1.0, 200.0] {
                    let (axis, x) = (Axis::new(len), b.tensor(channels, len, scale));
                    let input = b.singles(&x, axis);
                    for (kind, mishes, halves) in [
                        (NormKind::Halves, false, true),
                        (NormKind::Singles, false, false),
                        (NormKind::MishHalves, true, true),
                        (NormKind::MishSingles, true, false),
                    ] {
                        for with_extra in [false, true] {
                            let mut expected =
                                Tensor::from_rows(&b.rt.scratch, channels, len, |c, y| y.copy_from_slice(x.row(c)));
                            layer_norm(&mut b.rt.pool, &mut expected, Some((&gain, &offset)), least);
                            if mishes {
                                mish(&mut b.rt.pool, &mut expected);
                            }
                            if with_extra {
                                let rows = expected.rows_mut().zip(&extra);
                                rows.for_each(|(y, x)| y.iter_mut().for_each(|y| *y += x));
                            }
                            let room = if halves { Device::halves } else { Device::singles };
                            let mut y = room(&b.device, channels, axis.stride).unwrap();
                            let added = with_extra.then_some(&extra_buffer);
                            b.run(&[vec![norm(&b.device.kernels, &input, &own, kind, added, &y, axis)]]);
                            let what = format!(
                                "{channels} channels, {len} steps, scale {scale}, least {least}, mish {mishes}, halves {halves}"
                            );
                            compare(&what, 50.0, &values(&mut y, halves, [channels, len]), &expected);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn copies_match() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new(&[]) else { return };
    for len in LENGTHS {
        let (axis, x) = (Axis::new(len), b.tensor(32, len, 1.0));
        let (singles, halves) = (b.singles(&x, axis), b.halves(&x, axis));
        let twice = Axis::new(2 * len);
        let kernels = &b.device.kernels;
        let whole =
            |axis: Axis, slope, twice| Stretch { channels: 32, len: axis.len, padded: axis.stride, twice, slope };
        let start = Place::inside(0, 0, 32);
        let expected = |axis: Axis, f: &dyn Fn(&[f32], usize) -> f32| -> Vec<f32> {
            let steps = |c: usize| (0..axis.stride).map(move |t| (c, t));
            (0..32).flat_map(steps).map(|(c, t)| if t < axis.len { f(x.row(c), t) } else { 0.0 }).collect()
        };
        let halved = |axis: Axis, slope, doubles| {
            let mut y = b.device.halves(32, axis.stride).unwrap();
            y.halves_mut().fill(0x3c00);
            b.run(&[vec![halve(kernels, (&singles, start), (&y, start), whole(axis, slope, doubles))]]);
            values(&mut y, true, [32, axis.stride])
        };
        assert_eq!(halved(axis, 1.0, false), expected(axis, &|row, t| row[t]), "{len} steps");
        assert_eq!(halved(twice, 1.0, true), expected(twice, &|row, t| row[t / 2]), "{len} steps, twice");
        let leaky = expected(axis, &|row, t| if row[t] < 0.0 { 0.01 * row[t] } else { row[t] });
        assert!(closeness(&leaky, &halved(axis, 0.01, false)) > 50.0, "{len} steps, leaky");

        // The last step of channels 12 to 19, to step 2 of channels 4 to 11.
        let mut y = b.device.halves(16, 5).unwrap();
        let from = Place::inside(len as isize - 1, 12, 32);
        let what = Stretch { channels: 8, len: 1, padded: 1, twice: false, slope: 1.0 };
        b.run(&[vec![copy(kernels, (&halves, from), (&y, Place::inside(2, 4, 16)), what)]]);
        for (at, y) in values(&mut y, true, [16, 5]).into_iter().enumerate() {
            let (c, t) = (at / 5, at % 5);
            let is_copied = (4..12).contains(&c) && t == 2;
            assert_eq!(y, if is_copied { x.row(8 + c)[len - 1] } else { 0.0 }, "{len} steps: {c}, {t}");
        }
    }
}

/// Queries, keys and values for `len` steps after a clip, of which the last `len` go to the GPU as new ones.
fn check_attention(b: &mut Bench, clip: usize, len: usize, scale: f32, relative: bool) {
    let axis = Axis::new(len);
    let all = b.tensor(3 * WIDTH, clip + len, scale);
    // What fills up the last steps must not count, however large.
    let rest = b.tensor(3 * WIDTH, axis.stride, 3.0 * scale);
    let new = Tensor::from_rows(&b.rt.scratch, 3 * WIDTH, axis.stride, |c, row| {
        row.copy_from_slice(rest.row(c));
        row[..len].copy_from_slice(&all.row(c)[clip..]);
    });
    let reach = clip + axis.stride + KEYS;
    let table = b.tensor(WIDTH, 2 * reach + 1, 1.0);
    let biases = [rounded(&b.numbers(WIDTH, 0.5)), rounded(&b.numbers(WIDTH, 0.5))];
    let distances = Relative { distances: &table, reach, biases: [&biases[0], &biases[1]] };
    let mut cx = Context { rt: &mut b.rt, past: Past::None, halves: false };
    // The CPU gets the clip as part of the input, and its result for the new steps is the same.
    let whole = attend_on_cpu(&mut cx, &all, relative.then_some(&distances));
    let expected = Tensor::from_rows(&Scratch::new(), WIDTH, len, |c, row| row.copy_from_slice(&whole.row(c)[clip..]));
    let projected = b.halves(&new, axis);
    let stored = (clip > 0).then(|| {
        let kept = Tensor::from_rows(&b.rt.scratch, 2 * WIDTH, clip.next_multiple_of(KEYS), |c, row| {
            row.copy_from_slice(&rest.row(c)[..1].repeat(row.len()));
            row[..clip].copy_from_slice(&all.row(WIDTH + c)[..clip]);
        });
        b.bare_halves(&kept)
    });
    let on_gpu = Distances::new(&b.device, &mut b.rt, &distances).unwrap();
    let mut room = AttentionRoom::new(&b.device, axis.stride, clip + len).unwrap();
    let heads = Heads { clip, keys: clip + len };
    let stored = stored.as_ref().unwrap_or(&projected);
    b.run(&[vec![attend(&b.device.kernels, &projected, stored, relative.then_some(&on_gpu), &room, axis, heads)]]);
    let what = format!("{len} steps after {clip}, scale {scale}, relative {relative}");
    compare(&what, 50.0, &values(&mut room.context, true, [WIDTH, len]), &expected);
}

#[test]
fn attention_matches() {
    let _gpu = share_gpu();
    let Some(mut b) = Bench::new(&[]) else { return };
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
    let Some(mut b) = Bench::new(&[]) else { return };
    for relative in [false, true] {
        check_attention(&mut b, 8, 130, 4.0, relative);
    }
}

/// A part of a buffer that a dispatch uses, in bytes from the start of the buffer. Where the output of a convolution leaves
/// steps out, `rows` says which it writes: every so many, from this one on.
struct Extent {
    bytes: Range<usize>,
    rows: Option<(i32, i32)>,
}

/// What a dispatch reads from its first buffers, and what it writes to the next ones. Says the same as the kernels,
/// because Metal's own checks miss the matrix products.
fn extents(kernels: &Kernels, dispatch: &Dispatch) -> (Vec<Range<usize>>, Vec<Extent>) {
    let p = dispatch.push;
    let is = |kernel: &Kernel| std::ptr::eq(dispatch.kernel, kernel);
    let at = |i: i32| usize::try_from(i).expect("a place before the buffer");
    let row = |t: i32| at(HALO as i32 + t);
    let written = |bytes: Range<usize>| Extent { bytes, rows: None };
    match dispatch.grid {
        Grid::SimdGroups(groups) => {
            let convs = kernels.convs.iter().chain(&kernels.exact);
            let conv = convs.clone().find(|(_, kernel)| is(kernel)).map(|(shape, _)| (*shape, false));
            let size = if kernels.exact.iter().any(|(_, kernel)| is(kernel)) { 4 } else { 2 };
            let linear = kernels.linears.iter().find(|(_, kernel)| is(kernel)).map(|((shape, _), _)| (*shape, true));
            if let Some((Shape { inputs, outputs, taps }, to_halves)) = conv.or(linear) {
                let parts = outputs / shape([outputs, inputs, taps]).width();
                let steps = (groups / parts * TILE) as i32;
                assert!(groups % parts == 0 && steps >= p.len && p.len > 0, "{p:?}");
                let weights = [0..size * taps * inputs * outputs, 0..4 * outputs];
                if to_halves {
                    let input = 2 * inputs * HALO..2 * inputs * row(steps);
                    let [weights, bias] = weights;
                    let output = written(2 * outputs * HALO..2 * outputs * row(steps));
                    return (vec![input, weights, bias], vec![output]);
                }
                let last = steps - 1 - p.pad + (taps as i32 - 1) * p.dilation;
                let input = size * inputs * row(-p.pad)..size * inputs * row(last + 1);
                let (first, last) = (row(p.shift), row(p.shift + (steps - 1) * p.stride));
                assert_eq!(at(p.width), outputs);
                let output = 4 * outputs * first..4 * outputs * (last + 1);
                let rows = (p.stride > 1).then_some((p.shift.rem_euclid(p.stride), p.stride));
                let [weights, bias] = weights;
                return (vec![input, weights, bias], vec![Extent { bytes: output, rows }]);
            }
            if let Some(kind) = kernels.norms.iter().position(is) {
                let (channels, size) = (at(p.width), if kind % 2 == 0 { 2 } else { 4 });
                let inside = |size: usize| size * channels * HALO..size * channels * (HALO + groups);
                let reads = vec![inside(4), 0..4 * channels, 0..4 * channels, 0..4 * channels];
                return (reads, vec![written(inside(size))]);
            }
            let relative = kernels.attend.iter().position(is).expect("a known kernel") == 1;
            let (stride, seen, clip) = (at(p.stride), at(p.len), at(p.start));
            assert!(groups == stride / TILE * HEADS && stride.is_multiple_of(KEYS) && seen <= clip + stride);
            let before = clip.next_multiple_of(KEYS);
            let scores = groups * TILE * (before + stride);
            let mut reads = vec![6 * WIDTH * HALO..6 * WIDTH * (HALO + stride), 0..4 * WIDTH * before];
            if relative {
                let (reach, tile) = (at(p.input_width), TILE - 1);
                let first = reach.checked_sub(clip + stride - TILE + tile).expect("a distance before the table");
                let last = reach - clip - tile + (tile + seen).next_multiple_of(KEYS);
                reads.extend([2 * WIDTH * first..2 * WIDTH * last, 0..8 * WIDTH]);
            } else {
                // Bound, but not used.
                reads.extend([0..0, 0..0]);
            }
            let context = 2 * WIDTH * HALO..2 * WIDTH * (HALO + stride);
            (reads, vec![written(0..4 * scores), written(0..2 * scores), written(context)])
        }
        Grid::Invocations([fours, count]) => {
            let signal = |size: usize, len: usize| size * 4 * fours * HALO..size * 4 * fours * (HALO + len);
            let len = at(p.len);
            if is(&kernels.halve) || is(&kernels.copy) {
                let size = if is(&kernels.halve) { 4 } else { 2 };
                let steps = if p.flag != 0 { len.div_ceil(2) } else { len };
                assert!(count >= len && count > 0);
                // From the first number to the last, whatever lies between the rows.
                let over = |first: i32, width: i32, steps: usize| match steps {
                    0 => 0..0,
                    _ => at(first)..at(first) + (steps - 1) * at(width) + 4 * fours,
                };
                let (from, to) = (over(p.start, p.input_width, steps), over(p.shift, p.width, count));
                let input = size * from.start..size * from.end;
                (vec![input], vec![written(2 * to.start..2 * to.end)])
            } else if is(&kernels.snake) {
                assert_eq!(count, len + 2 * HALO);
                let params = vec![signal(4, len), 0..32 * fours, 0..32 * fours];
                (params, vec![written(0..8 * fours * count)])
            } else if is(&kernels.average) {
                assert_eq!(count, len + 2 * HALO);
                (vec![signal(4, len); 3], vec![written(0..8 * fours * count)])
            } else if is(&kernels.average_singles) {
                assert_eq!(count, len + 2 * HALO);
                (vec![signal(4, len); 3], vec![written(0..16 * fours * count)])
            } else if is(&kernels.add) {
                assert_eq!(count, len);
                (vec![signal(4, len)], vec![written(signal(4, len)), written(signal(4, len))])
            } else if is(&kernels.duplicate) {
                assert_eq!(count, len);
                (vec![signal(4, len)], vec![written(signal(4, len))])
            } else {
                assert!(is(&kernels.repeat) && count == len);
                let input = 0..8 * fours * at(p.groups);
                (vec![input], vec![written(signal(4, len))])
            }
        }
    }
}

/// Checks that every dispatch stays inside its buffers, and that none writes what another of its step uses.
/// [`Device::submit`] does this with all that any test runs.
pub fn assert_steps_are_sound(kernels: &Kernels, steps: &[Vec<Dispatch>]) {
    let overlap = |a: &Range<usize>, b: &Range<usize>| a.start < b.end && b.start < a.end;
    for step in steps {
        let mut read: Vec<(*const Buffer, Range<usize>)> = Vec::new();
        let mut written: Vec<(*const Buffer, Extent)> = Vec::new();
        for dispatch in step {
            let (reads, writes) = extents(kernels, dispatch);
            assert_eq!(reads.len() + writes.len(), dispatch.bindings.len());
            let name = kernels.name(dispatch.kernel);
            let bytes = reads.iter().chain(writes.iter().map(|extent| &extent.bytes));
            for (i, ((buffer, offset), bytes)) in dispatch.bindings.iter().zip(bytes).enumerate() {
                assert_eq!(*offset, 0);
                assert!(bytes.end <= buffer.size(), "{name}, buffer {i}: {bytes:?} of {}", buffer.size());
            }
            let buffers = || dispatch.bindings.iter().map(|(buffer, _)| from_ref::<Buffer>(buffer));
            read.extend(buffers().zip(reads.clone()));
            for (buffer, extent) in buffers().skip(reads.len()).zip(writes) {
                for (other, another) in &written {
                    let takes_turns =
                        matches!((extent.rows, another.rows), (Some(a), Some(b)) if a.1 == b.1 && a.0 != b.0);
                    let clash = *other == buffer && overlap(&extent.bytes, &another.bytes) && !takes_turns;
                    assert!(!clash, "{name}: two write the same");
                }
                written.push((buffer, extent));
            }
        }
        for (buffer, bytes) in &read {
            let clash = written.iter().any(|(other, extent)| other == buffer && overlap(bytes, &extent.bytes));
            assert!(!clash, "read and written in one step");
        }
    }
}

/// That the check above would find something.
#[test]
fn a_step_that_reaches_too_far_is_found() {
    let Some(b) = Bench::new(&[[16, 16, 3]]) else { return };
    let layer = GpuLayer::new(&b.device, &[0.0; 16 * 16 * 3], None, [16, 16, 3]).unwrap();
    let (axis, kernels) = (Axis::new(40), &b.device.kernels);
    let [x, y] = [b.device.halves(16, 64).unwrap(), b.device.singles(16, 64).unwrap()];
    // The convolution writes 48 steps after the halo.
    let [short_x, short_y] =
        [b.device.bare_halves(16, 64).unwrap(), b.device.gpu.buffer(4 * 16 * (HALO + 47)).unwrap()];
    let conv = |x, y| causal(kernels, x, &layer, y, axis, 2, false);
    let is_found = |steps: &[Vec<Dispatch>]| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| assert_steps_are_sound(kernels, steps))).is_err()
    };
    let before = || front(kernels, None, &x, &layer);
    assert!(!is_found(&[vec![before()], vec![conv(&x, &y)]]));
    assert!(is_found(&[vec![conv(&short_x, &y)]]) && is_found(&[vec![conv(&x, &short_y)]]));
    assert!(is_found(&[vec![before(), conv(&x, &y)]]), "one reads what the other writes");
    assert!(is_found(&[vec![conv(&x, &y), conv(&x, &y)]]), "both write the same");
}

/// What each kind of step costs, if that is asked for.
#[derive(Default)]
pub struct Costs(pub Option<RefCell<BTreeMap<String, Cost>>>);

#[derive(Clone, Copy, Default)]
pub struct Cost {
    pub steps: usize,
    pub seconds: f64,
}

impl Kernels {
    pub fn name(&self, kernel: &Kernel) -> String {
        let is = |other: &Kernel| std::ptr::eq(kernel, other);
        let size = |Shape { inputs, outputs, taps }: Shape| format!("{inputs} to {outputs}, {taps} taps");
        if let Some((shape, _)) = self.convs.iter().chain(&self.exact).find(|(_, kernel)| is(kernel)) {
            return format!("conv, {}", size(*shape));
        }
        if let Some(((shape, _), _)) = self.linears.iter().find(|(_, kernel)| is(kernel)) {
            return format!("linear, {}", size(*shape));
        }
        let others: [(&str, &[Kernel]); 10] = [
            ("norm", &self.norms),
            ("attention", &self.attend[..1]),
            ("attention with distances", &self.attend[1..]),
            ("copy", std::slice::from_ref(&self.halve)),
            ("copy", std::slice::from_ref(&self.copy)),
            ("snake", std::slice::from_ref(&self.snake)),
            ("average", std::slice::from_ref(&self.average)),
            ("average", std::slice::from_ref(&self.average_singles)),
            ("add", std::slice::from_ref(&self.add)),
            ("add", std::slice::from_ref(&self.duplicate)),
        ];
        let known = others.iter().find(|(_, kernels)| kernels.iter().any(is));
        known.map_or("stored noise", |(name, _)| name).to_owned()
    }
}

impl Device {
    /// Runs the steps kind by kind, those of each kind together, and adds up the times. That spoils what is in the
    /// buffers, but not the time it takes.
    pub fn measure(&self, steps: &[Vec<Dispatch>], patience: Duration) -> Result<()> {
        let Some(costs) = &self.costs.0 else { return Ok(()) };
        let mut kinds: BTreeMap<String, Vec<Vec<Dispatch>>> = BTreeMap::new();
        for step in steps.iter().flatten() {
            let copy = Dispatch { bindings: step.bindings.clone(), ..*step };
            kinds.entry(self.kernels.name(step.kernel)).or_default().push(vec![copy]);
        }
        for (name, steps) in kinds {
            let mut best = f64::MAX;
            for _ in 0..4 {
                let start = Instant::now();
                self.gpu.submit(&steps, patience)?;
                self.gpu.wait()?;
                best = best.min(start.elapsed().as_secs_f64());
            }
            let mut costs = costs.borrow_mut();
            let cost = costs.entry(name).or_default();
            cost.steps += steps.len();
            cost.seconds += best;
        }
        Ok(())
    }
}
