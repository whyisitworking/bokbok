//! Perth, Resemble's watermark: a mark that is hard to hear, and that their detector finds.
//!
//! The original changes the loudness of the frequencies below 2 kHz, in frames of 64 ms, but at 32 kHz: it converts the
//! sound there and back. The same frames and frequencies exist at 24 kHz, so nothing is converted here, and only what the
//! mark changes is added to the sound.
use super::fft::{Complex, Fft, LANES, POINTS};
use super::layers::Layer;
use crate::error::Result;
use crate::kernels::{leaky_relu, Residual};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use crate::weights::Weights;
use std::f32::consts::{LN_10, PI};

/// Samples between frames.
const HOP: usize = 240;
const BINS: usize = POINTS / 2 + 1;
/// Frequencies that the mark changes.
const MARKED: usize = 128;
const HIDDEN: usize = 256;
/// Every transform takes two frames for each lane, one as the real and one as the imaginary part.
const FRAMES: usize = 2 * LANES;
/// Decibels from the lowest level, 0 for the network, to the highest, 1.
const RANGE: f32 = 195.0;
const LOWEST: f32 = -180.0;
/// The original's transform has 2048 points, so its numbers are larger.
const LOUDER: f32 = 2048.0 / POINTS as f32;
/// Quieter frames stay as they are, compared with the loudest.
const QUIET: f32 = 0.05;

pub(super) struct Watermark {
    layers: Vec<Layer>,
    fft: Fft,
    /// A periodic Hann window.
    window: [f32; POINTS],
}

impl Watermark {
    pub fn new(weights: &Weights) -> Result<Self> {
        let shapes =
            [[HIDDEN, MARKED, 1]].into_iter().chain([[HIDDEN, HIDDEN, 7]; 5]).chain([[MARKED, HIDDEN, 1]]).enumerate();
        let layers =
            shapes.map(|(i, shape)| Layer::new(weights, &format!("perth.{i}"), shape)).collect::<Result<_>>()?;
        let window = std::array::from_fn(|n| 0.5 - 0.5 * (2.0 * PI * n as f32 / POINTS as f32).cos());
        Ok(Self { layers, fft: Fft::new(), window })
    }

    /// Marks a sound, which keeps its length.
    pub fn mark(&self, rt: &mut Runtime, samples: &mut [f32]) {
        if samples.is_empty() {
            return;
        }
        // A frame at the least.
        let len = samples.len().max(POINTS);
        let frames = len / HOP + 1;
        let [mut level, mut re, mut im] = std::array::from_fn(|_| Tensor::new(&rt.scratch, MARKED, frames));
        let mut totals = vec![0.0; frames];
        {
            let sound: &[f32] = samples;
            let parts =
                level.column_groups_mut(FRAMES).zip(re.column_groups_mut(FRAMES)).zip(im.column_groups_mut(FRAMES));
            let mut groups: Vec<_> = parts.zip(totals.chunks_mut(FRAMES)).collect();
            rt.pool.for_each_mut(&mut groups, |group, (((level, re), im), totals)| {
                let [mut level, mut re, mut im] = [level, re, im].map(|part| part.rows_mut().collect::<Vec<_>>());
                self.analyze(sound, len, group * FRAMES, |frame, bin, value, height| {
                    totals[frame] += height;
                    if bin < MARKED {
                        level[bin][frame] = height;
                        [re[bin][frame], im[bin][frame]] = value;
                    }
                });
            });
        }
        let gains = self.gains(rt, level, &totals);
        for (part, gains) in re.rows_mut().chain(im.rows_mut()).zip(gains.rows().chain(gains.rows())) {
            part.iter_mut().zip(gains).for_each(|(x, gain)| *x *= gain);
        }
        self.add(rt, &re, &im, len, samples);
        rt.stage_done("watermark");
    }

    /// Calls `take` with frame, frequency, value and level, for the frames from `first` on.
    fn analyze(&self, sound: &[f32], len: usize, first: usize, mut take: impl FnMut(usize, usize, [f32; 2], f32)) {
        let frames = FRAMES.min(len / HOP + 1 - first);
        // The sound is mirrored at its ends.
        let sample = |i: usize| {
            let position = i.abs_diff(POINTS / 2);
            let position = if position < len { position } else { 2 * (len - 1) - position };
            sound.get(position).copied().unwrap_or(0.0)
        };
        let mut x = Vec::with_capacity(POINTS);
        for (n, weight) in self.window.iter().enumerate() {
            let at = |frame: usize| if frame < frames { weight * sample((first + frame) * HOP + n) } else { 0.0 };
            x.push(Complex { re: std::array::from_fn(at), im: std::array::from_fn(|lane| at(LANES + lane)) });
        }
        self.fft.transform(&mut x, &mut vec![Complex::default(); POINTS]);
        for bin in 0..BINS {
            let (a, b) = (x[bin], x[(POINTS - bin) % POINTS]);
            for frame in 0..frames {
                let lane = frame % LANES;
                let value = if frame < LANES {
                    [a.re[lane] + b.re[lane], a.im[lane] - b.im[lane]]
                } else {
                    [a.im[lane] + b.im[lane], b.re[lane] - a.re[lane]]
                };
                let [re, im] = value.map(|x| 0.5 * x);
                let power = (re * re + im * im) * (LOUDER * LOUDER);
                take(frame, bin, [re, im], (10.0 * power.max(1e-18).log10() - LOWEST) / RANGE);
            }
        }
    }

    /// What of the sound to add to it: 0 changes nothing.
    fn gains(&self, rt: &mut Runtime, level: Tensor, totals: &[f32]) -> Tensor {
        let mut x = level;
        for (i, layer) in self.layers.iter().enumerate() {
            if i > 0 {
                leaky_relu(&mut rt.pool, &mut x, 0.01);
            }
            let mut y = Tensor::new(&rt.scratch, layer.shape()[0], x.len());
            layer.run(rt, &x, &mut y, 1, layer.taps() / 2, Residual::None);
            x = y;
        }
        let quiet = QUIET * totals.iter().copied().fold(0.0, f32::max);
        rt.pool.for_each_row(&mut x, |_, row| {
            for (x, total) in row.iter_mut().zip(totals) {
                *x = if *total > quiet { (*x * (RANGE / 20.0 * LN_10)).exp_m1() } else { 0.0 };
            }
        });
        x
    }

    /// Adds the sound of a spectrum that has only the lowest frequencies.
    fn add(&self, rt: &mut Runtime, re: &Tensor, im: &Tensor, len: usize, samples: &mut [f32]) {
        let frames = re.len();
        let mut sum = vec![0.0; len + POINTS];
        let mut squares = vec![0.0; len + POINTS];
        // As many at a time as there are threads to compute them, since all of them would be six times the sound.
        let mut parts = vec![Vec::new(); rt.pool.threads()];
        for first in (0..frames).step_by(FRAMES * parts.len()) {
            rt.pool.for_each_mut(&mut parts, |i, part| *part = self.synthesize(re, im, first + i * FRAMES));
            for (part, first) in parts.iter().zip((first..frames).step_by(FRAMES)) {
                for frame in 0..FRAMES.min(frames - first) {
                    let start = (first + frame) * HOP;
                    let lane = frame % LANES;
                    let places = sum[start..start + POINTS].iter_mut().zip(&mut squares[start..start + POINTS]);
                    for (((sum, square), weight), x) in places.zip(&self.window).zip(part) {
                        // The inverse transform has real and imaginary part the other way round.
                        *sum += weight * if frame < LANES { x.im[lane] } else { x.re[lane] };
                        *square += weight * weight;
                    }
                }
            }
        }
        let places = sum[POINTS / 2..].iter().zip(&squares[POINTS / 2..]);
        for (sample, (sum, square)) in samples.iter_mut().zip(places) {
            *sample = (*sample + sum / (square * POINTS as f32)).clamp(-1.0, 1.0);
        }
    }

    fn synthesize(&self, re: &Tensor, im: &Tensor, first: usize) -> Vec<Complex> {
        let frames = re.len();
        let mut x = vec![Complex::default(); POINTS];
        if first >= frames {
            return x;
        }
        for bin in 0..MARKED {
            let (re, im) = (re.row(bin), im.row(bin));
            for lane in 0..LANES {
                let at = |row: &[f32], frame: usize| row.get(first + frame).copied().unwrap_or(0.0);
                let [a, b] = [lane, LANES + lane].map(|frame| [at(re, frame), at(im, frame)]);
                // The sum of the first and `i` times the second, with its parts swapped for the inverse transform.
                (x[bin].im[lane], x[bin].re[lane]) = (a[0] - b[1], a[1] + b[0]);
                if bin > 0 {
                    let mirrored = &mut x[POINTS - bin];
                    (mirrored.im[lane], mirrored.re[lane]) = (a[0] + b[1], b[0] - a[1]);
                }
            }
        }
        self.fft.transform(&mut x, &mut vec![Complex::default(); POINTS]);
        x
    }
}

#[cfg(test)]
mod tests {
    use super::super::language::tests::{closeness, floats, golden};
    use super::super::tests::model;
    use super::*;

    fn load(file: &str) -> (Runtime, Watermark) {
        (Runtime::new(4).unwrap(), Watermark::new(&Weights::open(model(file)).unwrap()).unwrap())
    }

    fn difference(after: &[f32], before: &[f32]) -> Vec<f32> {
        after.iter().zip(before).map(|(a, b)| a - b).collect()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn marks_as_pytorch_does() {
        let golden = golden();
        for name in ["medium", "short"] {
            let sound = floats(&golden, &format!("{name}.sound"));
            let expected = difference(&floats(&golden, &format!("{name}.marked")), &sound);
            for (file, limit) in [("chatterbox_nano_fp32.ktw", 60.0), ("chatterbox_nano.ktw", 40.0)] {
                let (mut rt, watermark) = load(file);
                let mut marked = sound.clone();
                watermark.mark(&mut rt, &mut marked);
                let closeness = closeness(&expected, &difference(&marked, &sound));
                println!("{name}, {file}: {closeness:.1} dB");
                assert!(closeness > limit, "{name}, {file}: {closeness} dB");
            }
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn leaves_everything_above_2_khz_alone() {
        let (mut rt, watermark) = load("chatterbox_nano.ktw");
        let sound = floats(&golden(), "medium.sound");
        let mut marked = sound.clone();
        watermark.mark(&mut rt, &mut marked);
        let change = difference(&marked, &sound);
        let mut power = [0.0f64; 2];
        for first in (0..change.len() / HOP + 1).step_by(FRAMES) {
            watermark.analyze(&change, change.len(), first, |_, bin, [re, im], _| {
                let bin_width = 24_000.0 / POINTS as f32;
                power[usize::from(bin as f32 * bin_width > 2200.0)] += f64::from(re * re + im * im);
            });
        }
        assert!(power[0] > 1e4 * power[1] && power[0] > 0.0, "{power:?}");
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn marks_any_length() {
        let (mut rt, watermark) = load("chatterbox_nano.ktw");
        let sound = floats(&golden(), "medium.sound");
        for len in [0, 1, 239, 240, 769, 1535, 1536, 1537, 10_001] {
            for silent in [false, true] {
                let mut marked = if silent { vec![0.0; len] } else { sound[20_000..20_000 + len].to_vec() };
                watermark.mark(&mut rt, &mut marked);
                assert!(marked.len() == len && marked.iter().all(|x| x.abs() <= 1.0), "{len}");
                assert!(!silent || marked.iter().all(|x| *x == 0.0), "{len}");
            }
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_change_in_threads_changes_nothing() {
        let sound = floats(&golden(), "medium.sound");
        let (_, watermark) = load("chatterbox_nano.ktw");
        let [one, four] = [1, 4].map(|threads| {
            let mut marked = sound.clone();
            watermark.mark(&mut Runtime::new(threads).unwrap(), &mut marked);
            marked
        });
        assert!(one == four);
    }

    #[test]
    #[ignore = "prints times"]
    fn speed_of_the_watermark() {
        let (mut rt, watermark) = load("chatterbox_nano.ktw");
        let sound = floats(&golden(), "medium.sound");
        let times = (0..20).map(|_| {
            let mut marked = sound.clone();
            let start = std::time::Instant::now();
            watermark.mark(&mut rt, &mut marked);
            start.elapsed().as_secs_f64() * 1000.0
        });
        let best = times.fold(f64::INFINITY, f64::min);
        println!("{best:.1} ms for {:.1} s", sound.len() as f64 / 24_000.0);
    }
}
