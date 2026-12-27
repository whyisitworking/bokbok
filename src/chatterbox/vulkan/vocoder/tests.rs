use super::super::super::language::tests::{closeness, floats, golden, CASES};
use super::super::super::sampling::Random;
use super::super::super::sound::tests::load;
use super::super::super::sound::Networks;
use super::*;
use crate::accel::tests::share_gpu;

struct Bench {
    device: Device,
    rt: Runtime,
    own: Networks,
    gpu: GpuVocoder,
}

impl Bench {
    fn new() -> Self {
        let (mut rt, own, _) = load();
        let device = Device::open().unwrap();
        let gpu = GpuVocoder::new(&device, &mut rt, &own.vocoder).unwrap();
        Self { device, rt, own, gpu }
    }

    fn run(&mut self, mel: &Tensor, source: Source) -> Vec<f32> {
        let Self { device, rt, own, gpu } = self;
        gpu.start(rt, device, &own.vocoder, mel, source).unwrap();
        flat(&gpu.finish(rt, device, &own.vocoder, mel, source).unwrap())
    }

    /// A spectrogram that speech could have, from a saved one, and its excitation.
    fn piece(&mut self, frames: usize) -> (Tensor, Vec<f32>) {
        let whole = floats(&golden(), "long.mel.original");
        let len = whole.len() / BANDS;
        let mel = Tensor::from_rows(&self.rt.scratch, BANDS, frames, |c, row| {
            row.iter_mut().enumerate().for_each(|(t, x)| *x = whole[c * len + (100 + t) % len]);
        });
        let excitation = self.own.vocoder.excitation(&mut self.rt, &vec![0.0; frames], &mut Random::new(5, 0));
        (mel, excitation)
    }
}

fn flat(x: &Tensor) -> Vec<f32> {
    x.rows().flatten().copied().collect()
}

fn saved(rt: &Runtime, golden: &Weights, case: &str) -> (Tensor, Vec<f32>) {
    let mel = floats(golden, &format!("{case}.mel.original"));
    let len = mel.len() / BANDS;
    let mel = Tensor::from_rows(&rt.scratch, BANDS, len, |c, row| row.copy_from_slice(&mel[c * len..][..len]));
    (mel, floats(golden, &format!("{case}.excitation")))
}

#[test]
fn windows_cover_a_piece_once() {
    for frames in 1..=1400 {
        let all = windows(frames);
        assert!(all.iter().all(|w| w.all.len() <= WINDOW && !w.own.is_empty()));
        for w in &all {
            assert!(w.all.start == w.own.start.saturating_sub(EDGE) && w.all.end == (w.own.end + EDGE).min(frames));
        }
        assert_eq!((all[0].own.start, all[all.len() - 1].own.end), (0, frames));
        assert!(all.windows(2).all(|pair| pair[0].own.end == pair[1].own.start));
        assert_eq!(all.len() == 1, frames <= WINDOW);
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn spectrum_matches_pytorch() {
    let _gpu = share_gpu();
    let (mut b, golden) = (Bench::new(), golden());
    for case in CASES {
        let (mel, excitation) = saved(&b.rt, &golden, case);
        let spectrum = b.run(&mel, Source::Fresh(&excitation));
        let closeness = closeness(&floats(&golden, &format!("{case}.spectrum")), &spectrum);
        println!("{case}: {closeness:.1} dB");
        assert!(closeness > 50.0, "{case}: {closeness:.1} dB");
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn windows_leave_no_seam() {
    let _gpu = share_gpu();
    let (mut b, golden) = (Bench::new(), golden());
    let (mel, excitation) = saved(&b.rt, &golden, "long");
    assert!(mel.len() > 2 * WINDOW);
    for source in [Source::Fresh(&excitation), Source::Stored(201)] {
        let parts = b.run(&mel, source);
        let Bench { device, rt, own, gpu } = &mut b;
        let whole = [Window { own: 0..mel.len(), all: 0..mel.len() }];
        gpu.trim();
        gpu.start_windows(rt, device, &own.vocoder, &mel, source, &whole).unwrap();
        let whole = flat(&gpu.finish_windows(rt, device, &own.vocoder, &mel, source, &whole).unwrap());
        gpu.trim();
        let closeness = closeness(&whole, &parts);
        println!("in windows: {closeness:.1} dB");
        assert!(closeness > 90.0, "{closeness:.1} dB");
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn every_length_works() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    for frames in [1, 2, 3, 299, 300, 301, 893] {
        let (mel, excitation) = b.piece(frames);
        let expected = flat(&b.own.vocoder.spectrum(&mut b.rt, &mel, &excitation));
        let closeness = closeness(&expected, &b.run(&mel, Source::Fresh(&excitation)));
        println!("{frames} frames: {closeness:.1} dB");
        assert!(closeness > 45.0, "{frames} frames: {closeness:.1} dB");
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn a_long_piece_needs_no_more_memory() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    let [short, long] = [WINDOW, 893].map(|frames| b.piece(frames).0);
    let first = b.run(&short, Source::Stored(3));
    let bytes = b.gpu.work_bytes();
    println!("weights {:.1} MB, working memory {:.1} MB", b.gpu.weight_bytes() as f64 / 1e6, bytes as f64 / 1e6);
    b.run(&long, Source::Stored(3));
    assert_eq!(b.gpu.work_bytes(), bytes);
    // And what came before changes nothing.
    assert_eq!(b.run(&short, Source::Stored(3)), first);
    b.gpu.trim();
    assert_eq!(b.gpu.work_bytes(), 0);
}

/// Compared where the blocks add it, since the finished sound would hide much. Without the ends, where the blocks have
/// nothing before or after.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn stored_noise_is_what_the_blocks_make() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    let Bench { device, rt, own, gpu } = &mut b;
    let frames = 100;
    for start in [0, 201] {
        let excitation = own.vocoder.looped(rt, start, frames);
        let steering = own.vocoder.steering(rt, &excitation, 0..frames);
        let expected = gpu.excitation_blocks(rt, device, &steering).unwrap();
        let stored = gpu.stored(rt, device, start, frames).unwrap();
        for (i, (expected, stored)) in expected.iter().zip(&stored).enumerate() {
            let edge = EDGE * rate(i);
            let inside = |x: &Tensor| x.rows().flat_map(|row| row[edge..row.len() - edge].to_vec()).collect::<Vec<_>>();
            let closeness = closeness(&inside(expected), &inside(stored));
            println!("from {start}, stage {i}: {closeness:.1} dB");
            assert!(closeness > 65.0, "from {start}, stage {i}: {closeness:.1} dB");
        }
    }
}

/// The step from the last frame to the first is like any other.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn the_loop_has_no_seam() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    let Bench { device, rt, gpu, .. } = &mut b;
    for (i, noise) in gpu.stored(rt, device, LOOP - 50, 100).unwrap().iter().enumerate() {
        let size = |t: usize| noise.rows().map(|row| f64::from(row[t] - row[t - 1]).powi(2)).sum::<f64>().sqrt();
        let seam = 50 * rate(i);
        let around: Vec<_> = (seam - 200..seam + 200).filter(|t| *t != seam).map(size).collect();
        let most = around.iter().copied().fold(0.0, f64::max);
        println!("stage {i}: {:.3} at the seam, up to {most:.3} around it", size(seam));
        assert!(size(seam) <= most, "stage {i}");
    }
}

/// The same excitation by both ways: computed for the piece, or kept.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn stored_noise_sounds_like_computed_noise() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    let mel = b.piece(400).0;
    let excitation = b.own.vocoder.looped(&mut b.rt, 100, 400);
    let expected = b.run(&mel, Source::Fresh(&excitation));
    let stored = b.run(&mel, Source::Stored(100));
    let bins = 2 * BINS;
    let edge = EDGE * rate(2);
    let inside = |x: &[f32]| -> Vec<f32> {
        x.chunks_exact(x.len() / bins).flat_map(|row| row[edge..row.len() - edge].to_vec()).collect()
    };
    let closeness = closeness(&inside(&expected), &inside(&stored));
    println!("{closeness:.1} dB");
    assert!(closeness > 50.0, "{closeness:.1} dB");
}
