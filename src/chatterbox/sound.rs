//! From speech tokens to samples, on the GPU if there is one that works, or else on the CPU.
use super::decoder::{Clip, Decoder, Method, FRAMES};
use super::sampling::Random;
use super::vocoder::{is_voiced, Vocoder, LOOP};
use super::voice::Voice;
use crate::accel::Accelerator;
use crate::error::{check, Error, Result};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// After so many pieces in a row that the GPU had no memory for, it is not asked again.
const PATIENCE: usize = 3;

/// Encoder, decoder and vocoder on the CPU, with all weights.
pub(super) struct Networks {
    pub decoder: Decoder,
    pub vocoder: Vocoder,
}

impl Networks {
    /// Drops all that is made from the weights to be fast, and made again when needed.
    pub fn trim(&mut self) {
        self.decoder.trim();
        self.vocoder.trim();
    }
}

/// What [`Vocoder::spectrum`] gets besides the spectrogram.
#[derive(Clone, Copy)]
#[cfg_attr(not(any(test, vulkan)), allow(dead_code))]
pub(super) enum Source<'a> {
    /// This excitation.
    Fresh(&'a [f32]),
    /// [`Vocoder::looped`] from this frame on, which a backend can keep. Only for a piece without a pitch.
    Stored(usize),
}

/// The networks on other hardware. After an error it is not used any more, except where another meaning is given.
pub(super) trait Backend: Send {
    /// Whether there can be room for so many frames, the clip's included.
    fn takes(&self, frames: usize) -> bool;
    /// Gets the working memory for so many tokens after the voice's clip. An error means that there is none at the moment.
    fn make_room(&mut self, voice: &Voice, tokens: usize, method: Method) -> Result<()>;
    /// Computes the voice's clip for [`Method::Fast`] and keeps it instead of the last one. An error can mean that there
    /// is no memory at the moment.
    fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice) -> Result<()>;
    /// As [`Decoder::run`], with the clip that was prepared.
    fn spectrogram(
        &mut self,
        rt: &mut Runtime,
        networks: &Networks,
        voice: &Voice,
        tokens: &[u32],
        method: Method,
        noise: &Tensor,
    ) -> Result<Tensor>;
    /// Starts to compute [`Vocoder::spectrum`], instead of what was started before, if that is not finished. Until
    /// `finish_spectrum`, the caller may use the CPU.
    fn start_spectrum(&mut self, rt: &mut Runtime, networks: &Networks, mel: &Tensor, source: Source) -> Result<()>;
    /// `mel` and `source` are those of the start.
    fn finish_spectrum(
        &mut self,
        rt: &mut Runtime,
        networks: &Networks,
        mel: &Tensor,
        source: Source,
    ) -> Result<Tensor>;
    /// Everything it holds.
    fn bytes(&self) -> usize;
    /// Gives back the working memory.
    fn trim(&mut self);
}

pub(super) struct Sound {
    networks: Networks,
    backend: Option<Box<dyn Backend>>,
    /// Whether the backend has the clip of the voice in use.
    is_prepared: bool,
    /// Pieces in a row that it had no memory for.
    lacks: usize,
    /// Whether the last piece with this voice had a pitch.
    is_voiced: bool,
    /// In place of what the network finds, for pieces of just this length.
    #[cfg(test)]
    pub pitch: Option<Vec<f32>>,
    failure: Option<String>,
    /// The CPU's, of the voice in use.
    clip: Option<Clip>,
}

impl Sound {
    pub fn new(networks: Networks) -> Self {
        Self {
            networks,
            backend: None,
            is_prepared: false,
            lacks: 0,
            is_voiced: false,
            #[cfg(test)]
            pitch: None,
            failure: None,
            clip: None,
        }
    }

    /// Moves to `accelerator`. If that fails, everything stays on the CPU, and [`failure`](Self::failure) says why.
    pub fn open(&mut self, _rt: &mut Runtime, accelerator: Accelerator) {
        // The memory of the last one first.
        (self.backend, self.failure) = (None, None);
        self.forget();
        if accelerator != Accelerator::Cpu {
            self.failure = Some("this library was built without GPU support for Chatterbox Nano".to_owned());
        }
    }

    #[cfg(test)]
    pub fn set_backend(&mut self, backend: Box<dyn Backend>) {
        self.backend = Some(backend);
        self.is_prepared = false;
        self.networks.trim();
    }

    /// What is in use.
    pub fn accelerator(&self) -> Accelerator {
        if self.backend.is_some() {
            Accelerator::Gpu
        } else {
            Accelerator::Cpu
        }
    }

    /// Why the CPU has to do what the GPU was asked to do: what last went wrong there.
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// What the GPU holds.
    pub fn accelerator_bytes(&self) -> usize {
        self.backend.as_ref().map_or(0, |backend| backend.bytes())
    }

    #[cfg(test)]
    pub fn networks(&self) -> &Networks {
        &self.networks
    }

    /// Forgets the voice that was prepared.
    pub fn forget(&mut self) {
        (self.is_prepared, self.is_voiced, self.clip) = (false, false, None);
    }

    /// Computes what all pieces with this voice have in common, unless that is done.
    pub fn prepare(&mut self, rt: &mut Runtime, voice: &Voice, method: Method) {
        if method != Method::Fast {
            return;
        }
        if let (Some(backend), false) = (&mut self.backend, self.is_prepared) {
            let mut prepared = backend.prepare(rt, &self.networks, voice);
            if prepared.is_err() {
                backend.trim();
                prepared = backend.prepare(rt, &self.networks, voice);
            }
            self.is_prepared = self.or_give_up(prepared).is_some();
        }
        if self.backend.is_none() && self.clip.is_none() {
            self.clip = Some(self.networks.decoder.clip(rt, voice));
        }
    }

    /// The samples, and what computed them. The last three tokens should be silence.
    pub fn run(
        &mut self,
        rt: &mut Runtime,
        voice: &Voice,
        tokens: &[u32],
        method: Method,
        random: Random,
    ) -> (Vec<f32>, Accelerator) {
        self.prepare(rt, voice, method);
        if self.has_room(voice, tokens.len(), method) {
            let samples = self.accelerated(rt, voice, tokens, method, random.clone());
            if let Some(samples) = self.or_give_up(samples) {
                return (samples, Accelerator::Gpu);
            }
        }
        (self.on_the_cpu(rt, voice, tokens, method, random), Accelerator::Cpu)
    }

    fn has_room(&mut self, voice: &Voice, tokens: usize, method: Method) -> bool {
        let frames = FRAMES * (voice.clip.len() + tokens);
        let Some(backend) = self.backend.as_mut().filter(|backend| backend.takes(frames)) else { return false };
        let mut room = backend.make_room(voice, tokens, method);
        if room.is_err() {
            backend.trim();
            room = backend.make_room(voice, tokens, method);
        }
        let Err(error) = room else {
            self.lacks = 0;
            return true;
        };
        self.lacks += 1;
        if self.lacks == PATIENCE {
            self.or_give_up::<()>(Err(error));
        }
        false
    }

    fn accelerated(
        &mut self,
        rt: &mut Runtime,
        voice: &Voice,
        tokens: &[u32],
        method: Method,
        mut random: Random,
    ) -> Result<Vec<f32>> {
        let Self { networks, backend: Some(backend), .. } = self else { return Err(Error::new("there is no GPU")) };
        let noise = networks.decoder.noise(rt, voice, tokens.len(), &mut random);
        let mel = backend.spectrogram(rt, networks, voice, tokens, method, &noise)?;
        drop(noise);
        check!(is_finite(&mel), "the GPU made a spectrogram that is not finite");
        rt.stage_done("spectrogram");
        // From a copy, so that computed noise is the same as the CPU's.
        let stored = Source::Stored((random.clone().uniform() * LOOP as f32) as usize % LOOP);
        // The CPU looks for a pitch while the GPU is at work already, as most voices have none that counts. A voice that
        // had one probably has one again. This decides when things are done, but not what comes out.
        let expects_pitch = self.is_voiced;
        if !expects_pitch {
            backend.start_spectrum(rt, networks, &mel, stored)?;
        }
        let pitch = networks.vocoder.pitch(rt, &mel);
        #[cfg(test)]
        let pitch = self.pitch.clone().filter(|other| other.len() == pitch.len()).unwrap_or(pitch);
        self.is_voiced = is_voiced(&pitch);
        rt.stage_done("pitch");
        let excitation = if self.is_voiced { networks.vocoder.excitation(rt, &pitch, &mut random) } else { Vec::new() };
        let source = if self.is_voiced { Source::Fresh(&excitation) } else { stored };
        if self.is_voiced || expects_pitch {
            backend.start_spectrum(rt, networks, &mel, source)?;
        }
        let spectrum = backend.finish_spectrum(rt, networks, &mel, source)?;
        check!(is_finite(&spectrum), "the GPU made a sound that is not finite");
        Ok(networks.vocoder.finish(rt, spectrum))
    }

    /// With a GPU in use, only this piece is the CPU's. It then keeps nothing for the next one, as that would take 250 MB.
    fn on_the_cpu(
        &mut self,
        rt: &mut Runtime,
        voice: &Voice,
        tokens: &[u32],
        method: Method,
        mut random: Random,
    ) -> Vec<f32> {
        if let Some(backend) = &mut self.backend {
            backend.trim();
        }
        let Networks { decoder, vocoder } = &self.networks;
        if method == Method::Fast && self.clip.is_none() {
            self.clip = Some(decoder.clip(rt, voice));
        }
        let mel = decoder.spectrogram(rt, voice, self.clip.as_ref(), tokens, method, &mut random);
        let samples = vocoder.run(rt, &mel, &mut random);
        if self.backend.is_some() {
            self.clip = None;
            self.networks.trim();
        }
        samples
    }

    /// Passes a result on. After an error there is no GPU any more, only the reason.
    fn or_give_up<T>(&mut self, result: Result<T>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                (self.backend, self.is_prepared) = (None, false);
                self.failure = Some(error.to_string());
                None
            }
        }
    }
}

fn is_finite(tensor: &Tensor) -> bool {
    tensor.rows().flatten().all(|x| x.is_finite())
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::decoder::tests::saved;
    use super::super::excitation::FRAME;
    use super::super::language::tests::{floats, golden, CASES};
    use super::super::tests::model;
    use super::super::voice::{Voices, BANDS};
    use super::*;
    use crate::weights::Weights;
    use std::sync::{Arc, Mutex};

    const SEED: u64 = 7;

    pub fn load() -> (Runtime, Networks, Voice) {
        let weights = Weights::open(model("chatterbox_nano.ktw")).unwrap();
        let networks = Networks { decoder: Decoder::new(&weights).unwrap(), vocoder: Vocoder::new(&weights).unwrap() };
        let voice = Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("original").unwrap();
        (Runtime::new(4).unwrap(), networks, voice)
    }

    /// Tokens that mean nothing, but keep every part busy.
    pub fn babble(count: usize) -> Vec<u32> {
        (0..count as u32).map(|i| i * 37 % 6000).collect()
    }

    /// Computes on the CPU, and fails when told to.
    struct Pretender {
        clip: Option<Clip>,
        room: usize,
        /// The call that goes wrong, how often it does, and whether it then gives nonsense instead of an error.
        fails: (&'static str, usize, bool),
        calls: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Pretender {
        fn new(fails: (&'static str, usize, bool)) -> (Box<Self>, Arc<Mutex<Vec<&'static str>>>) {
            let calls = Arc::default();
            (Box::new(Self { clip: None, room: 1400, fails, calls: Arc::clone(&calls) }), calls)
        }

        fn goes_wrong(&mut self, call: &'static str) -> bool {
            self.calls.lock().unwrap().push(call);
            let wrong = self.fails.0 == call && self.fails.1 > 0;
            self.fails.1 -= usize::from(wrong);
            wrong
        }

        fn result(&mut self, call: &'static str, mut result: Tensor) -> Result<Tensor> {
            if self.goes_wrong(call) {
                check!(self.fails.2, "{call} failed");
                result.row_mut(3)[1] = f32::NAN;
            }
            Ok(result)
        }
    }

    impl Backend for Pretender {
        fn takes(&self, frames: usize) -> bool {
            frames <= self.room
        }

        fn make_room(&mut self, _: &Voice, _: usize, _: Method) -> Result<()> {
            check!(!self.goes_wrong("make_room"), "make_room failed");
            Ok(())
        }

        fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice) -> Result<()> {
            check!(!self.goes_wrong("prepare"), "prepare failed");
            self.clip = Some(networks.decoder.clip(rt, voice));
            Ok(())
        }

        fn spectrogram(
            &mut self,
            rt: &mut Runtime,
            networks: &Networks,
            voice: &Voice,
            tokens: &[u32],
            method: Method,
            noise: &Tensor,
        ) -> Result<Tensor> {
            let mel = networks.decoder.run(rt, voice, self.clip.as_ref(), tokens, method, noise);
            self.result("spectrogram", mel)
        }

        fn start_spectrum(&mut self, _: &mut Runtime, _: &Networks, _: &Tensor, source: Source) -> Result<()> {
            self.calls.lock().unwrap().push(if matches!(source, Source::Fresh(_)) { "fresh" } else { "stored" });
            check!(!self.goes_wrong("start_spectrum"), "start_spectrum failed");
            Ok(())
        }

        fn finish_spectrum(
            &mut self,
            rt: &mut Runtime,
            networks: &Networks,
            mel: &Tensor,
            source: Source,
        ) -> Result<Tensor> {
            let spectrum = match source {
                Source::Fresh(excitation) => networks.vocoder.spectrum(rt, mel, excitation),
                Source::Stored(start) => {
                    let excitation = networks.vocoder.looped(rt, start, mel.len());
                    networks.vocoder.spectrum(rt, mel, &excitation)
                }
            };
            self.result("finish_spectrum", spectrum)
        }

        fn bytes(&self) -> usize {
            0
        }

        fn trim(&mut self) {
            self.calls.lock().unwrap().push("trim");
        }
    }

    fn expected(rt: &mut Runtime, networks: &Networks, voice: &Voice, tokens: &[u32], method: Method) -> Vec<f32> {
        let mut random = Random::new(SEED, 0);
        let clip = networks.decoder.clip(rt, voice);
        let mel = networks.decoder.spectrogram(rt, voice, Some(&clip), tokens, method, &mut random);
        networks.vocoder.run(rt, &mel, &mut random)
    }

    /// What a backend should make of it, with stored noise unless there is this `pitch`.
    fn accelerated(
        rt: &mut Runtime,
        networks: &Networks,
        voice: &Voice,
        tokens: &[u32],
        pitch: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut random = Random::new(SEED, 0);
        let clip = networks.decoder.clip(rt, voice);
        let mel = networks.decoder.spectrogram(rt, voice, Some(&clip), tokens, Method::Fast, &mut random);
        let excitation = match pitch {
            Some(pitch) => networks.vocoder.excitation(rt, pitch, &mut random),
            None => networks.vocoder.looped(rt, (random.uniform() * LOOP as f32) as usize, mel.len()),
        };
        let spectrum = networks.vocoder.spectrum(rt, &mel, &excitation);
        networks.vocoder.finish(rt, spectrum)
    }

    fn spectra(calls: &Mutex<Vec<&'static str>>) -> Vec<&'static str> {
        let calls = std::mem::take(&mut *calls.lock().unwrap());
        calls.into_iter().filter(|call| matches!(*call, "fresh" | "stored")).collect()
    }

    /// The saved pitch stands in for that of a piece with 125 tokens. Around it are pieces without one.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_voiced_piece_gets_its_tones_and_changes_no_other() {
        let (mut rt, networks, voice) = load();
        let pitch = floats(&golden(), "voiced.pitch");
        let (voiced, unvoiced) = (babble(125), babble(20));
        assert_eq!(pitch.len(), FRAMES * voiced.len());
        let with_tones = accelerated(&mut rt, &networks, &voice, &voiced, Some(&pitch));
        let without = accelerated(&mut rt, &networks, &voice, &unvoiced, None);
        let mut sound = Sound::new(networks);
        sound.pitch = Some(pitch);
        let (backend, calls) = Pretender::new(("", 0, false));
        sound.set_backend(backend);
        // What was started for nothing, the first time only.
        let pieces: [(_, _, &[_]); 5] = [
            (&unvoiced, &without, &["stored"]),
            (&voiced, &with_tones, &["stored", "fresh"]),
            (&voiced, &with_tones, &["fresh"]),
            (&unvoiced, &without, &["stored"]),
            (&unvoiced, &without, &["stored"]),
        ];
        for (i, (tokens, expected, started)) in pieces.into_iter().enumerate() {
            let (samples, by) = sound.run(&mut rt, &voice, tokens, Method::Fast, Random::new(SEED, 0));
            assert!(samples == *expected && by == Accelerator::Gpu, "piece {i}: {:?}", sound.failure());
            assert_eq!(spectra(&calls), started, "piece {i}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn real_speech_uses_the_stored_noise() {
        let ((mut rt, networks, voice), golden) = (load(), golden());
        let mut sound = Sound::new(networks);
        let (backend, calls) = Pretender::new(("", 0, false));
        sound.set_backend(backend);
        for case in CASES {
            let tokens = saved(&golden, case).0;
            let (_, by) = sound.run(&mut rt, &voice, &tokens, Method::Fast, Random::new(SEED, 0));
            assert_eq!((by, spectra(&calls)), (Accelerator::Gpu, vec!["stored"]), "{case}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_start_in_the_noise_depends_on_seed_and_piece() {
        struct Starts(Arc<Mutex<Vec<usize>>>);
        impl Backend for Starts {
            fn takes(&self, _: usize) -> bool {
                true
            }
            fn make_room(&mut self, _: &Voice, _: usize, _: Method) -> Result<()> {
                Ok(())
            }
            fn prepare(&mut self, _: &mut Runtime, _: &Networks, _: &Voice) -> Result<()> {
                Ok(())
            }
            fn spectrogram(
                &mut self,
                rt: &mut Runtime,
                _: &Networks,
                _: &Voice,
                tokens: &[u32],
                _: Method,
                _: &Tensor,
            ) -> Result<Tensor> {
                Ok(Tensor::from_rows(&rt.scratch, BANDS, FRAMES * tokens.len(), |_, row| row.fill(-5.0)))
            }
            fn start_spectrum(&mut self, _: &mut Runtime, _: &Networks, _: &Tensor, source: Source) -> Result<()> {
                let Source::Stored(start) = source else { return Err(Error::new("a pitch")) };
                self.0.lock().unwrap().push(start);
                Ok(())
            }
            fn finish_spectrum(
                &mut self,
                rt: &mut Runtime,
                networks: &Networks,
                mel: &Tensor,
                _: Source,
            ) -> Result<Tensor> {
                Ok(networks.vocoder.spectrum(rt, mel, &vec![0.0; mel.len() * FRAME]))
            }
            fn bytes(&self) -> usize {
                0
            }
            fn trim(&mut self) {}
        }
        let (mut rt, networks, voice) = load();
        let starts = Arc::default();
        let mut sound = Sound::new(networks);
        sound.set_backend(Box::new(Starts(Arc::clone(&starts))));
        let kinds: Vec<_> = (0..4).flat_map(|seed| (0..4).map(move |piece| (seed, piece))).collect();
        for (seed, piece) in kinds.iter().chain(&kinds) {
            sound.run(&mut rt, &voice, &babble(5), Method::Fast, Random::new(*seed, *piece));
            assert_eq!(sound.failure(), None);
        }
        let starts = std::mem::take(&mut *starts.lock().unwrap());
        assert_eq!(starts[..16], starts[16..]);
        assert!(starts.iter().all(|start| *start < LOOP));
        let different: std::collections::BTreeSet<_> = starts.iter().collect();
        assert!(different.len() > 12, "{starts:?}");
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn without_a_backend_nothing_changes() {
        let (mut rt, networks, voice) = load();
        let tokens = babble(30);
        let expected = [Method::Fast, Method::Original].map(|m| expected(&mut rt, &networks, &voice, &tokens, m));
        let mut sound = Sound::new(networks);
        for (method, expected) in [Method::Fast, Method::Original].into_iter().zip(expected) {
            let (samples, by) = sound.run(&mut rt, &voice, &tokens, method, Random::new(SEED, 0));
            assert!(samples == expected && by == Accelerator::Cpu, "{method:?}");
        }
        assert_eq!(sound.failure(), None);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_cpu_takes_over_wherever_the_backend_fails() {
        let (mut rt, networks, voice) = load();
        let tokens = babble(20);
        let expected = expected(&mut rt, &networks, &voice, &tokens, Method::Fast);
        let mut sound = Sound::new(networks);
        let failures = [
            ("prepare", 2, false),
            ("spectrogram", 1, false),
            ("spectrogram", 1, true),
            ("start_spectrum", 1, false),
            ("finish_spectrum", 1, false),
            ("finish_spectrum", 1, true),
        ];
        for fails in failures {
            sound.forget();
            let (backend, calls) = Pretender::new(fails);
            sound.set_backend(backend);
            for piece in 0..2 {
                let (samples, by) = sound.run(&mut rt, &voice, &tokens, Method::Fast, Random::new(SEED, 0));
                assert!(samples == expected, "{fails:?}, piece {piece}");
                assert_eq!((by, sound.accelerator()), (Accelerator::Cpu, Accelerator::Cpu));
                let failure = sound.failure().unwrap();
                assert!(failure.contains(if fails.2 { "not finite" } else { fails.0 }), "{fails:?}: {failure}");
                let calls = std::mem::take(&mut *calls.lock().unwrap());
                assert_eq!(calls.is_empty(), piece == 1, "{fails:?}: {calls:?}");
            }
        }
    }

    /// Also shows that the backend does the work when nothing fails.
    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_piece_without_room_leaves_the_backend_in_use() {
        let (mut rt, networks, voice) = load();
        let pieces = [20, 200, 20].map(babble);
        let by_backend = accelerated(&mut rt, &networks, &voice, &pieces[0], None);
        let by_cpu = expected(&mut rt, &networks, &voice, &pieces[1], Method::Fast);
        let expected = [&by_backend, &by_cpu, &by_backend];
        let mut sound = Sound::new(networks);
        let (mut backend, _) = Pretender::new(("", 0, false));
        backend.room = FRAMES * (voice.clip.len() + 50);
        sound.set_backend(backend);
        for (i, (tokens, expected)) in pieces.iter().zip(expected).enumerate() {
            let (samples, by) = sound.run(&mut rt, &voice, tokens, Method::Fast, Random::new(SEED, 0));
            assert!(samples == *expected, "piece {i}");
            assert_eq!(by == Accelerator::Cpu, i == 1, "piece {i}");
            assert_eq!(sound.accelerator(), Accelerator::Gpu);
            if i == 1 {
                assert!(sound.clip.is_none() && sound.networks.vocoder.is_trimmed());
                assert_eq!(sound.networks.decoder.reach(), 0);
            }
        }
        assert_eq!(sound.failure(), None);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn no_memory_costs_one_piece_only() {
        let (mut rt, networks, voice) = load();
        let mut sound = Sound::new(networks);
        let mut speak = |lacks| {
            sound.set_backend(Pretender::new(("make_room", lacks, false)).0);
            let mut by = || sound.run(&mut rt, &voice, &babble(5), Method::Fast, Random::new(SEED, 0)).1;
            let by = [by(), by(), by(), by()].map(|by| by == Accelerator::Gpu);
            (by, sound.accelerator())
        };
        // Every piece asks twice.
        assert_eq!(speak(1), ([true; 4], Accelerator::Gpu));
        assert_eq!(speak(2), ([false, true, true, true], Accelerator::Gpu));
        assert_eq!(speak(4), ([false, false, true, true], Accelerator::Gpu));
        assert_eq!(speak(6), ([false; 4], Accelerator::Cpu));
    }
}
