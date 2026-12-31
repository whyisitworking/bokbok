use super::super::super::decoder::tests::{flat, saved, METHODS};
use super::super::super::language::tests::{closeness, floats, golden, CASES};
use super::super::super::sampling::Random;
use super::super::super::tests::model;
use super::super::super::voice::Voices;
use super::*;
use crate::accel::tests::share_gpu;
use crate::weights::Weights;

struct Bench {
    device: Device,
    rt: Runtime,
    own: Decoder,
    gpu: GpuDecoder,
    voice: Voice,
}

impl Bench {
    fn new() -> Self {
        let (device, mut rt) = (Device::open().unwrap(), Runtime::new(4).unwrap());
        let own = Decoder::new(&Weights::open(model("chatterbox_nano.ktw")).unwrap()).unwrap();
        let gpu = GpuDecoder::new(&device, &mut rt, &own).unwrap();
        let voice = Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("original").unwrap();
        Self { device, rt, own, gpu, voice }
    }

    fn clip(&mut self, method: Method, noise: &Tensor) -> GpuClip {
        self.gpu.clip(&mut self.rt, &self.device, &self.own, &self.voice, method, noise).unwrap()
    }

    fn run(&mut self, clip: Option<&GpuClip>, tokens: &[u32], method: Method, noise: &Tensor) -> Vec<f32> {
        let Self { device, rt, own, gpu, voice } = self;
        flat(&gpu.run(rt, device, own, voice, clip, tokens, method, noise).unwrap())
    }

    /// Made-up speech tokens and their noise.
    fn babble(&mut self, count: usize) -> (Vec<u32>, Tensor) {
        let mut random = Random::new(3, count as u64);
        let tokens = (0..count).map(|_| (random.uniform() * 6000.0) as u32).collect();
        let noise = self.own.noise(&self.rt, &self.voice, count, &mut random);
        (tokens, noise)
    }

    /// The clip cut to so many tokens.
    fn cut(&mut self, tokens: usize) {
        let all = FRAMES * self.voice.clip.len();
        let rows = self.voice.clip_mel.chunks_exact(all).flat_map(|row| &row[..FRAMES * tokens]);
        self.voice.clip_mel = rows.copied().collect();
        self.voice.clip.truncate(tokens);
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn all_methods_match_pytorch() {
    let _gpu = share_gpu();
    let (mut b, golden) = (Bench::new(), golden());
    for case in CASES {
        let (tokens, noise) = saved(&golden, case);
        for (method, name) in METHODS {
            let clip = method.prepares().then(|| b.clip(method, &noise));
            let mel = b.run(clip.as_ref(), &tokens, method, &noise);
            let closeness = closeness(&floats(&golden, &format!("{case}.{name}")), &mel);
            println!("{case}, {name}: {closeness:.1} dB");
            assert!(closeness > 55.0, "{case}, {name}: {closeness:.1} dB");
        }
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn every_length_works() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    // With a short clip, so that the CPU is done soon.
    b.cut(13);
    for count in [1, 2, 3, 4, 5, 63, 64, 65] {
        let (tokens, noise) = b.babble(count);
        let expected = flat(&b.own.run(&mut b.rt, &b.voice, None, &tokens, Method::Original, &noise));
        let closeness = closeness(&expected, &b.run(None, &tokens, Method::Original, &noise));
        println!("{count} tokens: {closeness:.1} dB");
        assert!(closeness > 50.0, "{count} tokens: {closeness:.1} dB");
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn clips_of_every_length_match_the_cpu() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    let whole = b.voice.clone();
    for count in [10, 11, 12, 13, 187, 249, 250] {
        b.voice = whole.clone();
        b.cut(count);
        let (tokens, noise) = b.babble(30);
        for method in [Method::Fast, Method::Balanced] {
            let clip = b.own.clip(&mut b.rt, &b.voice, method);
            let expected = flat(&b.own.run(&mut b.rt, &b.voice, Some(&clip), &tokens, method, &noise));
            let clip = b.clip(method, &noise);
            let closeness = closeness(&expected, &b.run(Some(&clip), &tokens, method, &noise));
            println!("clip of {count} tokens, {method:?}: {closeness:.1} dB");
            assert!(closeness > 50.0, "clip of {count} tokens, {method:?}: {closeness:.1} dB");
        }
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn nothing_depends_on_what_came_before() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    let ((short, short_noise), (long, long_noise)) = (b.babble(40), b.babble(440));
    let clip = b.clip(Method::Fast, &short_noise);
    let mb = clip.bytes() as f64 / 1e6;
    assert!((55.0..70.0).contains(&mb), "the clip takes {mb:.1} MB");
    let both_steps = b.clip(Method::Balanced, &short_noise).bytes() as f64 / 1e6;
    assert!((100.0..130.0).contains(&both_steps), "the clip for two steps takes {both_steps:.1} MB");
    let first = b.run(Some(&clip), &short, Method::Fast, &short_noise);
    let small = b.gpu.work_bytes();
    b.run(Some(&clip), &long, Method::Fast, &long_noise);
    let large = b.gpu.work_bytes();
    // The same clip again, the same piece again, and in memory of the same size.
    let again = b.clip(Method::Fast, &short_noise);
    let second = b.run(Some(&again), &short, Method::Fast, &short_noise);
    assert_eq!(first, second);
    println!("clip {mb:.1} MB, weights {:.1} MB", b.gpu.weight_bytes() as f64 / 1e6);
    println!("working memory {:.1} MB, then {:.1} MB", small as f64 / 1e6, large as f64 / 1e6);
    assert!(large > small && b.gpu.work_bytes() == small, "{} bytes, not {small}", b.gpu.work_bytes());
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn too_long_a_piece_is_an_error() {
    let _gpu = share_gpu();
    let mut b = Bench::new();
    let (tokens, noise) = b.babble(ROOM / FRAMES - 249);
    let Bench { device, rt, own, gpu, voice } = &mut b;
    let error = gpu.run(rt, device, own, voice, None, &tokens, Method::Original, &noise).err().unwrap().to_string();
    assert_eq!(error, "1402 frames are too many for the GPU");
}
