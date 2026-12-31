//! A fast Fourier transform of 1536 points, eight at a time.
use std::f64::consts::PI;
use std::ops::{Add, Sub};

pub(super) const POINTS: usize = 1536;
/// Transforms side by side.
pub(super) const LANES: usize = 8;

/// A complex number of each transform.
#[derive(Clone, Copy, Default)]
pub(super) struct Complex {
    pub re: [f32; LANES],
    pub im: [f32; LANES],
}

impl Add for Complex {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let sum = |a: [f32; LANES], b: [f32; LANES]| std::array::from_fn(|i| a[i] + b[i]);
        Self { re: sum(self.re, other.re), im: sum(self.im, other.im) }
    }
}

impl Sub for Complex {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        let difference = |a: [f32; LANES], b: [f32; LANES]| std::array::from_fn(|i| a[i] - b[i]);
        Self { re: difference(self.re, other.re), im: difference(self.im, other.im) }
    }
}

impl Complex {
    fn times(self, [re, im]: [f32; 2]) -> Self {
        Self {
            re: std::array::from_fn(|i| self.re[i] * re - self.im[i] * im),
            im: std::array::from_fn(|i| self.re[i] * im + self.im[i] * re),
        }
    }

    /// Times `-i`.
    fn turned(self) -> Self {
        Self { re: self.im, im: self.re.map(|x| -x) }
    }

    /// Real and imaginary part change places. Doing so before and after a transform makes it the inverse one, times
    /// [`POINTS`].
    #[cfg(test)]
    fn swapped(self) -> Self {
        Self { re: self.im, im: self.re }
    }
}

pub(super) struct Fft {
    /// `exp(-2 pi i k / POINTS)`
    turns: Vec<[f32; 2]>,
}

impl Fft {
    pub fn new() -> Self {
        let turn = |k: usize| {
            let (sin, cos) = (-2.0 * PI * k as f64 / POINTS as f64).sin_cos();
            [cos as f32, sin as f32]
        };
        Self { turns: (0..POINTS).map(turn).collect() }
    }

    /// Transforms `x`, with `spare` to work in. Both have [`POINTS`] elements.
    pub fn transform(&self, x: &mut Vec<Complex>, spare: &mut Vec<Complex>) {
        assert!(x.len() == POINTS && spare.len() == POINTS);
        let mut stride = 1;
        for _ in 0..4 {
            self.pass(x, spare, stride, four);
            std::mem::swap(x, spare);
            stride *= 4;
        }
        self.pass(x, spare, stride, two);
        self.pass(spare, x, 2 * stride, three);
    }

    /// One step of Stockham's method, which leaves the results in order: `N` numbers at a time.
    fn pass<const N: usize>(
        &self,
        x: &[Complex],
        y: &mut [Complex],
        stride: usize,
        f: impl Fn([Complex; N]) -> [Complex; N],
    ) {
        let groups = POINTS / (stride * N);
        for group in 0..groups {
            let turns: [_; N] = std::array::from_fn(|r| self.turns[group * r * stride]);
            for q in 0..stride {
                let parts = f(std::array::from_fn(|j| x[q + stride * (group + groups * j)]));
                for (r, part) in parts.into_iter().enumerate() {
                    y[q + stride * (N * group + r)] = part.times(turns[r]);
                }
            }
        }
    }
}

fn two([a, b]: [Complex; 2]) -> [Complex; 2] {
    [a + b, a - b]
}

fn three([a, b, c]: [Complex; 3]) -> [Complex; 3] {
    const HALF_ROOT: f32 = 0.866_025_4; // sqrt(3) / 2
    let (sum, turned) = (b + c, (b - c).turned().times([HALF_ROOT, 0.0]));
    let middle = a - sum.times([0.5, 0.0]);
    [a + sum, middle + turned, middle - turned]
}

fn four([a, b, c, d]: [Complex; 4]) -> [Complex; 4] {
    let ([even, odd], [others, turned]) = (two([a, c]), two([b, d]));
    let turned = turned.turned();
    [even + others, odd + turned, even - others, odd - turned]
}

#[cfg(test)]
mod tests {
    use super::super::sampling::Random;
    use super::*;

    fn signal() -> Vec<Complex> {
        let mut random = Random::new(1, 0);
        let mut lanes = || std::array::from_fn(|_| random.uniform() - 0.5);
        (0..POINTS).map(|_| Complex { re: lanes(), im: lanes() }).collect()
    }

    /// In dB.
    fn closeness(expected: &[Complex], actual: &[Complex]) -> f64 {
        let flat = |x: &[Complex]| x.iter().flat_map(|x| [x.re, x.im]).flatten().map(f64::from).collect::<Vec<_>>();
        let (expected, actual) = (flat(expected), flat(actual));
        let noise: f64 = expected.iter().zip(&actual).map(|(e, a)| (e - a).powi(2)).sum();
        10.0 * (expected.iter().map(|e| e * e).sum::<f64>() / noise).log10()
    }

    #[test]
    fn fft_matches_the_plain_sum() {
        let (fft, x) = (Fft::new(), signal());
        let expected: Vec<_> = (0..POINTS)
            .map(|k| {
                let mut sums = [[0.0; LANES]; 2];
                for (n, x) in x.iter().enumerate() {
                    let (sin, cos) = (-2.0 * PI * (k * n % POINTS) as f64 / POINTS as f64).sin_cos();
                    for lane in 0..LANES {
                        let (re, im) = (f64::from(x.re[lane]), f64::from(x.im[lane]));
                        sums[0][lane] += re * cos - im * sin;
                        sums[1][lane] += re * sin + im * cos;
                    }
                }
                let [re, im] = sums.map(|sums| sums.map(|x| x as f32));
                Complex { re, im }
            })
            .collect();
        let (mut actual, mut spare) = (x, vec![Complex::default(); POINTS]);
        fft.transform(&mut actual, &mut spare);
        let closeness = closeness(&expected, &actual);
        assert!(closeness > 100.0, "{closeness} dB");
    }

    #[test]
    fn forward_then_inverse_gives_the_input() {
        let (fft, x) = (Fft::new(), signal());
        let (mut y, mut spare) = (x.clone(), vec![Complex::default(); POINTS]);
        for _ in 0..2 {
            fft.transform(&mut y, &mut spare);
            y.iter_mut().for_each(|y| *y = y.swapped());
        }
        y.iter_mut().for_each(|y| *y = y.times([1.0 / POINTS as f32, 0.0]));
        let closeness = closeness(&x, &y);
        assert!(closeness > 100.0, "{closeness} dB");
    }
}
