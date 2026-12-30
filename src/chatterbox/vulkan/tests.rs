use super::super::decoder::tests::{saved, METHODS};
use super::super::excitation::FRAME;
use super::super::language::tests::{floats, golden, CASES};
use super::super::sound::tests::{babble, load};
use super::super::sound::{SelfTest, Sound};
use super::super::vocoder::tests::bands;
use super::super::vocoder::LOOP;
use super::kernels::tests::Cost;
use super::*;
use crate::accel::tests::{alone_on_gpu, share_gpu};
use crate::accel::vulkan::device::{Game, Gpu, GAME};
use crate::accel::Accelerator;
use std::cell::RefCell;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// With the GPU in use, and that GPU.
fn sound() -> (Runtime, Sound, Voice, Arc<Gpu>) {
    let (mut rt, networks, voice) = load();
    let backend = VulkanSound::open(&mut rt, &networks).unwrap();
    let gpu = Arc::clone(&backend.work.as_ref().unwrap().device.gpu);
    let mut sound = Sound::new(networks);
    sound.set_backend(Box::new(backend));
    (rt, sound, voice, gpu)
}

fn is_healthy(sound: &Sound) {
    assert_eq!((sound.accelerator(), sound.failure()), (Accelerator::Gpu, None));
}

/// How far apart two sounds are in dB, over the bands and time that can be heard: on average, and in 99% of them.
fn apart(expected: &[f32], found: &[f32]) -> (f64, f64) {
    let (ours, theirs) = (bands(found), bands(expected));
    assert_eq!(ours.len(), theirs.len());
    let loudest = theirs.iter().flatten().copied().fold(f64::MIN, f64::max);
    let heard = ours.iter().flatten().zip(theirs.iter().flatten()).filter(|(_, x)| **x > loudest - 60.0);
    let mut apart: Vec<_> = heard.map(|(a, b)| (a - b).abs()).collect();
    apart.sort_by(f64::total_cmp);
    (apart.iter().sum::<f64>() / apart.len() as f64, apart[apart.len() * 99 / 100])
}

/// The most that two sounds may be [`apart`] if one is the CPU's. Its path with halves is itself up to 0.1 dB from the
/// exact one, so that the two errors add up.
fn most_apart(own: &Networks) -> (f64, f64) {
    if own.decoder.halves {
        (0.2, 2.0)
    } else {
        (0.1, 1.0)
    }
}

/// From tokens to samples, with the same noise. Now and then a start in the noise makes much of a small error, whatever
/// the method. So several are averaged, and only what is far off counts alone.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn the_gpu_speaks_like_the_cpu() {
    const SEEDS: std::ops::Range<u64> = 4..7;
    let _gpu = share_gpu();
    let ((mut rt, own, voice), golden) = (load(), golden());
    let mut gpu = VulkanSound::open(&mut rt, &own).unwrap();
    let limit = most_apart(&own);
    for (method, _) in METHODS {
        if method.prepares() {
            gpu.prepare(&mut rt, &own, &voice, method).unwrap();
        }
        let clip = method.prepares().then(|| own.decoder.clip(&mut rt, &voice, method));
        let mut all: Vec<(f64, f64)> = Vec::new();
        for (case, seed) in CASES.into_iter().flat_map(|case| SEEDS.map(move |seed| (case, seed))) {
            let tokens = saved(&golden, case).0;
            let mut random = Random::new(seed, 0);
            let noise = own.decoder.noise(&rt, &voice, tokens.len(), &mut random);
            let excitation = own.vocoder.excitation(&mut rt, &vec![0.0; FRAMES * tokens.len()], &mut random);
            let mel = own.decoder.run(&mut rt, &voice, clip.as_ref(), &tokens, method, &noise);
            let spectrum = own.vocoder.spectrum(&mut rt, &mel, &excitation);
            let expected = own.vocoder.finish(&mut rt, spectrum);

            let mel = gpu.spectrogram(&mut rt, &own, &voice, &tokens, method, &noise).unwrap();
            let source = Source::Fresh(&excitation);
            gpu.start_spectrum(&mut rt, &own, &mel, source).unwrap();
            let spectrum = gpu.finish_spectrum(&mut rt, &own, &mel, source).unwrap();
            let (mean, most) = apart(&expected, &own.vocoder.finish(&mut rt, spectrum));
            println!("{case}, {method:?}, seed {seed}: {mean:.3} dB, 99% within {most:.2} dB");
            assert!(mean < 3.0 * limit.0 && most < 3.0 * limit.1, "{case}, {method:?}, seed {seed}: {mean:.3} dB");
            all.push((mean, most));
        }
        let average = |of: &[(f64, f64)]| {
            let (mean, most) = of.iter().fold((0.0, 0.0), |sum, x| (sum.0 + x.0, sum.1 + x.1));
            (mean / of.len() as f64, most / of.len() as f64)
        };
        // A single text may not hide behind the others.
        for (case, of) in CASES.iter().zip(all.chunks(SEEDS.count())) {
            let (mean, most) = average(of);
            println!("{case}, {method:?}: {mean:.3} dB, 99% within {most:.2} dB");
            assert!(mean < 1.5 * limit.0 && most < 1.5 * limit.1, "{case}, {method:?}: {mean:.3} dB, {most:.2} dB");
        }
        let (mean, most) = average(&all);
        println!("{method:?}: {mean:.3} dB, 99% within {most:.2} dB");
        assert!(mean < limit.0 && most < limit.1, "{method:?}: {mean:.3} dB, 99% within {most:.2} dB");
    }
}

/// Whatever the driver leaves out, the CPU speaks the piece, as if there had never been a GPU.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn lost_work_is_noticed() {
    let _gpu = share_gpu();
    let (mut rt, networks, voice) = load();
    // Two windows of the vocoder.
    let tokens = babble(160);
    let mut own = Sound::new(networks);
    let speak = |rt: &mut Runtime, sound: &mut Sound| sound.run(rt, &voice, &tokens, Method::Fast, Random::new(7, 0));
    let expected = speak(&mut rt, &mut own).0;
    drop(own);
    let (mut noticed, mut submissions) = (0, 0);
    // The last step of a submission leaves an invalid result only where something is read back. Elsewhere a whole part
    // is lost, and its end is missing.
    for last_step in [false, true] {
        for after in 0.. {
            let (mut rt, mut sound, voice, gpu) = sound();
            sound.prepare(&mut rt, &voice, Method::Fast);
            gpu.lose_after.store(after, Ordering::Relaxed);
            if last_step { &gpu.lost_steps } else { &gpu.lost_part }.store(1, Ordering::Relaxed);
            let (samples, by) = speak(&mut rt, &mut sound);
            if [&gpu.lost_steps, &gpu.lost_part].iter().any(|lost| lost.swap(0, Ordering::Relaxed) > 0) {
                // There were not so many.
                gpu.lose_after.store(0, Ordering::Relaxed);
                assert_eq!(by, Accelerator::Gpu);
                submissions = after;
                break;
            }
            let failure = sound.failure().unwrap_or("none").to_owned();
            println!("submission {after}, {}: {failure}", if last_step { "its last step" } else { "a part" });
            // What is read back comes with the last submission of the decoder and with those of the windows.
            if by == Accelerator::Cpu {
                assert!(failure.contains("not finite") || failure.contains("did not finish"), "{failure}");
                assert!(samples == expected, "submission {after}");
                noticed += 1;
            } else {
                assert!(last_step && after + 3 < submissions, "submission {after}: not noticed");
            }
        }
    }
    // All parts, and the last steps of the decoder and of two windows.
    assert!(noticed >= submissions + 3, "{noticed} of {submissions}");
}

struct Playing(Game);

impl std::ops::Deref for Playing {
    type Target = Game;
    fn deref(&self) -> &Game {
        &self.0
    }
}

impl Drop for Playing {
    fn drop(&mut self) {
        self.0.store(usize::MAX, Ordering::Relaxed);
        GAME.set(None);
    }
}

/// Beside a game that lets the GPU rest until it is told otherwise.
fn beside_a_game() -> Playing {
    let game = Game::new(usize::MAX.into());
    GAME.set(Some(Arc::clone(&game)));
    Playing(game)
}

/// A game that takes the GPU for itself changes neither the sound nor what makes it, wherever in a piece it begins.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn a_game_does_not_silence_the_gpu() {
    let _gpu = share_gpu();
    let game = beside_a_game();
    // Two windows of the vocoder.
    let tokens = babble(160);
    let speak = |rt: &mut Runtime, sound: &mut Sound, voice: &Voice| {
        sound.run(rt, voice, &tokens, Method::Balanced, Random::new(7, 0))
    };
    let (mut rt, mut calm, voice, _) = sound();
    let expected = speak(&mut rt, &mut calm, &voice);
    assert_eq!(expected.1, Accelerator::Gpu);
    drop(calm);
    for after in 0.. {
        let (mut rt, mut sound, voice, _) = sound();
        game.store(after, Ordering::Relaxed);
        let found = speak(&mut rt, &mut sound, &voice);
        is_healthy(&sound);
        assert!(found == expected, "after {after} submissions");
        if game.swap(usize::MAX, Ordering::Relaxed) > 0 {
            // There were not so many.
            assert!(after > 5, "{after}");
            break;
        }
        // It lasts, and so does the way out.
        game.store(0, Ordering::Relaxed);
        assert!(speak(&mut rt, &mut sound, &voice) == expected, "the piece after, {after}");
        game.store(usize::MAX, Ordering::Relaxed);
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn the_gpu_can_be_opened_beside_a_game() {
    let _gpu = share_gpu();
    // At once, or during the test of the GPU.
    for after in [0, 1, 4, 9] {
        let game = beside_a_game();
        game.store(after, Ordering::Relaxed);
        let (mut rt, networks, voice) = load();
        let mut sound = Sound::new(networks);
        sound.open(&mut rt, Accelerator::Gpu);
        is_healthy(&sound);
        assert_eq!(sound.run(&mut rt, &voice, &babble(20), Method::Fast, Random::new(7, 0)).1, Accelerator::Gpu);
    }
}

/// The memory of what was given up comes back too.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn after_a_game_the_priority_is_low_again() {
    let _gpu = share_gpu();
    // Before the piece, or in the middle of it.
    for after in [0, 3] {
        let game = beside_a_game();
        let (mut rt, networks, voice) = load();
        let mut gpu = VulkanSound::open(&mut rt, &networks).unwrap();
        gpu.prepare(&mut rt, &networks, &voice, Method::Balanced).unwrap();
        let tokens = babble(40);
        let noise = networks.decoder.noise(&rt, &voice, tokens.len(), &mut Random::new(7, 0));
        let speak = |gpu: &mut VulkanSound, rt: &mut Runtime| {
            let mel = gpu.spectrogram(rt, &networks, &voice, &tokens, Method::Balanced, &noise).unwrap();
            gpu.start_spectrum(rt, &networks, &mel, Source::Stored(0)).unwrap();
            let spectrum = gpu.finish_spectrum(rt, &networks, &mel, Source::Stored(0)).unwrap();
            let all = spectrum.rows().flatten().copied().collect::<Vec<_>>();
            all
        };
        let priority = |gpu: &VulkanSound| gpu.work.as_ref().unwrap().device.gpu.priority();
        let expected = speak(&mut gpu, &mut rt);
        gpu.rest(&mut rt, &networks, &voice);
        let calm = gpu.bytes();
        assert!(priority(&gpu) == Priority::Low && !gpu.hurries);

        game.store(after, Ordering::Relaxed);
        assert!(speak(&mut gpu, &mut rt) == expected);
        assert!(priority(&gpu) == Priority::Normal && gpu.stuck.len() == usize::from(after > 0));
        gpu.rest(&mut rt, &networks, &voice);
        assert!(priority(&gpu) == Priority::Normal && gpu.scout.is_some(), "the game goes on");

        game.store(usize::MAX, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(200));
        gpu.rest(&mut rt, &networks, &voice);
        assert!(priority(&gpu) == Priority::Low && gpu.stuck.is_empty() && gpu.scout.is_none());
        assert!(gpu.work.as_ref().unwrap().clip.is_some(), "the voice is ready");
        assert!(speak(&mut gpu, &mut rt) == expected);
        assert_eq!(gpu.bytes(), calm);

        // Whenever it gets in the way again, it takes longer to go back.
        let mut texts = Vec::new();
        for _ in 0..3 {
            game.store(3, Ordering::Relaxed);
            assert!(speak(&mut gpu, &mut rt) == expected);
            game.store(usize::MAX, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(200));
            texts.push((1..).find(|_| {
                gpu.rest(&mut rt, &networks, &voice);
                priority(&gpu) == Priority::Low
            }));
        }
        assert_eq!(texts, [Some(2), Some(4), Some(8)]);
        gpu.rest(&mut rt, &networks, &voice);
        assert_eq!(gpu.next_stay, 0, "a whole text went well");

        // As if there had been no memory to open it again.
        gpu.is_new = true;
        assert!(gpu.judged::<()>(Err(Error::new("no memory"))).is_err() && gpu.work.is_none());
        assert!(gpu.may_recover() && gpu.make_room(&voice, 40, Method::Balanced).is_ok());
        assert!(speak(&mut gpu, &mut rt) == expected);

        // A piece was finished, so that another error is no lack of memory.
        assert!(!gpu.may_recover());

        // What is stuck when it is dropped goes with the next one that is opened.
        gpu.rest(&mut rt, &networks, &voice);
        while gpu.hurries {
            gpu.rest(&mut rt, &networks, &voice);
        }
        game.store(3, Ordering::Relaxed);
        assert!(speak(&mut gpu, &mut rt) == expected);
        let stuck = Arc::downgrade(&gpu.stuck[0]);
        drop(gpu);
        assert_eq!(stuck.strong_count(), 1);
        game.store(usize::MAX, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(200));
        VulkanSound::open(&mut rt, &networks).unwrap();
        assert_eq!(stuck.strong_count(), 0);
    }
}

/// If normal priority gets no turn either, there is nothing left to try. The memory is not lost.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn a_gpu_that_fails_at_normal_priority_too_is_given_up() {
    let _gpu = share_gpu();
    let game = beside_a_game();
    let (mut rt, networks, voice) = load();
    let mut gpu = VulkanSound::open(&mut rt, &networks).unwrap();
    gpu.prepare(&mut rt, &networks, &voice, Method::Balanced).unwrap();
    gpu.hurry(&mut rt, &networks).unwrap();
    let second = Arc::clone(&gpu.work.as_ref().unwrap().device.gpu);
    second.lost_part.store(1, Ordering::Relaxed);
    let noise = networks.decoder.noise(&rt, &voice, 20, &mut Random::new(7, 0));
    assert!(gpu.spectrogram(&mut rt, &networks, &voice, &babble(20), Method::Balanced, &noise).is_err());
    assert!(second.has_failed() && !gpu.may_recover());
    let second = {
        let weak = Arc::downgrade(&second);
        drop(second);
        weak
    };
    drop((gpu, game));
    assert_eq!(second.strong_count(), 0);
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn a_piece_of_40_seconds_is_the_cpus_and_the_next_the_gpus() {
    let _gpu = share_gpu();
    let (mut rt, mut sound, voice, _) = sound();
    let mut run =
        |sound: &mut Sound, count| sound.run(&mut rt, &voice, &babble(count), Method::Balanced, Random::new(7, 0));
    let first = run(&mut sound, 40);
    let before = sound.accelerator_bytes();
    let long = run(&mut sound, 1000);
    assert_eq!((long.0.len(), long.1), (1000 * FRAMES * FRAME, Accelerator::Cpu));
    // The voice's clip is in memory only once.
    let given_back = (before - sound.accelerator_bytes()) as f64 / 1e6;
    assert!(given_back > 100.0, "{given_back:.1} MB");
    let last = run(&mut sound, 40);
    assert!(first == last && last.1 == Accelerator::Gpu);
    is_healthy(&sound);
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn everything_is_freed() {
    let _gpu = share_gpu();
    let (mut rt, mut sound, voice, gpu) = sound();
    sound.run(&mut rt, &voice, &babble(20), Method::Fast, Random::new(7, 0));
    is_healthy(&sound);
    let gpu = {
        let weak = Arc::downgrade(&gpu);
        drop(gpu);
        weak
    };
    assert!(gpu.strong_count() > 0 && sound.accelerator_bytes() > 300 << 20);
    sound.open(&mut rt, Accelerator::Cpu);
    assert_eq!((gpu.strong_count(), sound.accelerator_bytes()), (0, 0));
}

/// On NEON, the CPU's matrices and tables would take 185 MB.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn opening_leaves_nothing_on_the_cpu() {
    let _gpu = share_gpu();
    let (mut rt, networks, voice) = load();
    let mut sound = Sound::new(networks);
    sound.open(&mut rt, Accelerator::Gpu);
    is_healthy(&sound);
    // The language model, which has this runtime from now on, needs nothing of it.
    assert_eq!(rt.scratch.touched_bytes(), 0);
    for _ in 0..2 {
        assert!(sound.networks().vocoder.is_trimmed() && sound.networks().decoder.reach() == 0);
        let (_, by) = sound.run(&mut rt, &voice, &babble(20), Method::Fast, Random::new(7, 0));
        assert_eq!(by, Accelerator::Gpu);
    }
}

#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn the_methods_do_not_disturb_each_other() {
    let _gpu = share_gpu();
    let (mut rt, mut sound, voice, _) = sound();
    let mut run = |method| sound.run(&mut rt, &voice, &babble(30), method, Random::new(7, 0)).0;
    let first = METHODS.map(|(method, _)| run(method));
    assert!(first[0] != first[1] && first[1] != first[2] && first[2] != first[0]);
    // Each now follows another one than before.
    for i in [1, 0, 2, 1] {
        assert!(run(METHODS[i].0) == first[i], "{:?}", METHODS[i].0);
    }
    is_healthy(&sound);
}

/// As `sound::tests::a_voiced_piece_gets_its_tones_and_changes_no_other`, with a GPU. At both ends of a piece, stored
/// noise is another than computed noise, as it goes on there.
#[test]
#[ignore = "needs the files of reference/chatterbox"]
fn tones_and_stored_noise_are_those_of_the_cpu() {
    let _gpu = share_gpu();
    let (mut rt, mut sound, voice, _) = sound();
    let pitch = floats(&golden(), "voiced.pitch");
    sound.pitch = Some(pitch.clone());
    let (voiced, unvoiced) = (babble(125), babble(60));
    let mut results = Vec::new();
    for tokens in [&unvoiced, &voiced, &unvoiced] {
        let (samples, by) = sound.run(&mut rt, &voice, tokens, Method::Fast, Random::new(7, 0));
        assert_eq!(by, Accelerator::Gpu);
        let own = sound.networks();
        let mut random = Random::new(7, 0);
        let clip = own.decoder.clip(&mut rt, &voice, Method::Fast);
        let mel = own.decoder.spectrogram(&mut rt, &voice, Some(&clip), tokens, Method::Fast, &mut random);
        let excitation = if tokens.len() == voiced.len() {
            own.vocoder.excitation(&mut rt, &pitch, &mut random)
        } else {
            own.vocoder.looped(&mut rt, (random.uniform() * LOOP as f32) as usize, mel.len())
        };
        let spectrum = own.vocoder.spectrum(&mut rt, &mel, &excitation);
        let limit = most_apart(own);
        let ends = if tokens.len() == voiced.len() { 0 } else { SelfTest::EDGE * FRAME };
        let expected = own.vocoder.finish(&mut rt, spectrum);
        let inner = ends..samples.len() - ends;
        let (mean, most) = apart(&expected[inner.clone()], &samples[inner]);
        println!("{} tokens: {mean:.3} dB, 99% within {most:.2} dB", tokens.len());
        assert!(mean < limit.0 && most < limit.1, "{} tokens: {mean:.3} dB, 99% within {most:.2} dB", tokens.len());
        results.push(samples);
    }
    assert!(results[0] == results[2]);
    is_healthy(&sound);
}

#[test]
#[ignore = "prints times"]
fn speed_of_opening() {
    let _gpu = alone_on_gpu();
    let (mut rt, networks, voice) = load();
    let mut sound = Sound::new(networks);
    for _ in 0..3 {
        let start = std::time::Instant::now();
        sound.open(&mut rt, Accelerator::Gpu);
        let opened = start.elapsed();
        sound.prepare(&mut rt, &voice, Method::Fast);
        println!("opened in {opened:.0?}, voice in {:.0?}", start.elapsed() - opened);
        is_healthy(&sound);
    }
    drop(sound);
    let (mut rt, networks, voice) = load();
    let game = beside_a_game();
    let mut gpu = VulkanSound::open(&mut rt, &networks).unwrap();
    gpu.prepare(&mut rt, &networks, &voice, Method::Balanced).unwrap();
    for _ in 0..3 {
        let start = std::time::Instant::now();
        gpu.hurry(&mut rt, &networks).unwrap();
        let hurried = start.elapsed();
        gpu.rest(&mut rt, &networks, &voice);
        println!("to normal priority in {hurried:.0?}, back with the voice in {:.0?}", start.elapsed() - hurried);
        assert!(!gpu.hurries && game.load(Ordering::Relaxed) > 0);
    }
}

/// Of a sentence of 7.3 seconds, to compare with the trial's figures.
#[test]
#[ignore = "prints times"]
fn speed_of_a_sentence() {
    let _gpu = alone_on_gpu();
    let (mut rt, mut sound, voice, _) = sound();
    rt.set_profiling(true);
    for (method, _) in METHODS {
        let mut totals = Vec::new();
        for round in 0..12 {
            rt.start_profile();
            let start = std::time::Instant::now();
            sound.run(&mut rt, &voice, &babble(184), method, Random::new(round, 0));
            totals.push(start.elapsed().as_secs_f64() * 1000.0);
            rt.scratch.end_round();
        }
        is_healthy(&sound);
        let stages: Vec<_> = rt.stage_times().iter().map(|(name, ms)| format!("{name} {ms:.0}")).collect();
        totals.drain(..2);
        totals.sort_by(f64::total_cmp);
        println!("{method:?}: {:.0} ms, at best {:.0}; {}", totals[5], totals[0], stages.join(", "));
    }
}

/// Where the GPU's time goes, to find the bottleneck.
#[test]
#[ignore = "prints times"]
fn speed_of_every_kind_of_step() {
    let _gpu = alone_on_gpu();
    let (mut rt, own, voice) = load();
    let mut gpu = VulkanSound::open(&mut rt, &own).unwrap();
    for (method, _) in METHODS {
        if method.prepares() {
            gpu.prepare(&mut rt, &own, &voice, method).unwrap();
        }
        // The second run counts: in the first, the GPU has yet to get up to speed.
        for _ in 0..2 {
            gpu.work.as_mut().unwrap().device.costs.0 = Some(RefCell::default());
            let tokens = babble(184);
            let noise = own.decoder.noise(&rt, &voice, tokens.len(), &mut Random::new(7, 0));
            let mel = gpu.spectrogram(&mut rt, &own, &voice, &tokens, method, &noise).unwrap();
            gpu.start_spectrum(&mut rt, &own, &mel, Source::Stored(0)).unwrap();
            gpu.finish_spectrum(&mut rt, &own, &mel, Source::Stored(0)).unwrap();
            rt.scratch.end_round();
        }
        let mut costs: Vec<_> =
            gpu.work.as_mut().unwrap().device.costs.0.take().unwrap().into_inner().into_iter().collect();
        costs.sort_by(|a, b| b.1.seconds.total_cmp(&a.1.seconds));
        let all: f64 = costs.iter().map(|(_, cost)| cost.seconds).sum();
        println!("{method:?}: {:.1} ms for all kinds", all * 1e3);
        for (name, Cost { steps, seconds, products }) in costs {
            let (share, speed) = (100.0 * seconds / all, products / 1e9 / seconds);
            println!("  {name:34} {steps:4} steps {:6.2} ms {share:3.0}%  {speed:5.0} G products/s", seconds * 1e3);
        }
    }
}
