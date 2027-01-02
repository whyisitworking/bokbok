//! From speech tokens to samples, on the GPU if there is one that works, or else on the CPU.
use super::decoder::{Clip, Decoder, Method, FRAMES};
use super::sampling::Random;
use super::vocoder::{is_voiced, Vocoder, LOOP};
use super::voice::Voice;
#[cfg(any(test, gpu))]
use super::voice::{BANDS, SOUNDS};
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
#[cfg_attr(not(any(test, gpu)), allow(dead_code))]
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
    /// Gets what a piece with a pitch needs besides that. An error means the same.
    fn make_room_for_tones(&mut self) -> Result<()>;
    /// Computes the voice's clip for a method that [`prepares`](Method::prepares), and keeps it instead of the last one. An
    /// error can mean that there is no memory at the moment.
    fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice, method: Method) -> Result<()>;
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
    /// Gives back the memory of the voice's clip.
    fn forget(&mut self);
}

pub(super) struct Sound {
    networks: Networks,
    backend: Option<Box<dyn Backend>>,
    /// The method for which the backend has the clip of the voice in use.
    prepared: Option<Method>,
    /// Pieces in a row that it had no memory for.
    lacks: usize,
    /// Whether the last piece with this voice had a pitch.
    is_voiced: bool,
    /// In place of what the network finds, for pieces of just this length.
    #[cfg(test)]
    pub pitch: Option<Vec<f32>>,
    failure: Option<String>,
    /// What was asked for.
    wanted: Accelerator,
    /// Whether the CPU may do what the GPU was asked to do.
    pub cpu_fallback: bool,
    /// In Hz, to measure what a piece with a pitch takes.
    #[cfg(feature = "probes")]
    pub steady_pitch: Option<f32>,
    /// To judge what chance does: seeds other noise for the CPU's vocoder.
    pub noise: Option<u64>,
    /// The CPU's, of the voice in use.
    clip: Option<Clip>,
}

impl Sound {
    pub fn new(networks: Networks) -> Self {
        Self {
            networks,
            backend: None,
            prepared: None,
            lacks: 0,
            is_voiced: false,
            #[cfg(test)]
            pitch: None,
            failure: None,
            wanted: Accelerator::Cpu,
            cpu_fallback: false,
            #[cfg(feature = "probes")]
            steady_pitch: None,
            noise: None,
            clip: None,
        }
    }

    /// Moves to `accelerator`. If that fails, [`failure`](Self::failure) says why. The CPU then does everything if it
    /// may; otherwise this is an error, and so is all speech until the next call.
    pub fn open(&mut self, rt: &mut Runtime, accelerator: Accelerator) -> Result<()> {
        // The memory of the last one first.
        (self.backend, self.failure, self.lacks, self.wanted) = (None, None, 0, accelerator);
        self.forget();
        if accelerator != Accelerator::Cpu {
            #[cfg(metal)]
            use super::metal::MetalSound as GpuSound;
            #[cfg(vulkan)]
            use super::vulkan::VulkanSound as GpuSound;
            #[cfg(gpu)]
            let opened = self.open_with(rt, |rt, networks| Ok(Box::new(GpuSound::open(rt, networks)?)));
            #[cfg(not(gpu))]
            let opened: Result<()> = Err(Error::new("this library was built without GPU support for Chatterbox Nano"));
            self.failure = opened.err().map(|error| error.to_string());
            // All of it: from now on the sound part has another runtime.
            rt.scratch.trim();
        }
        self.check()
    }

    /// Fails if the GPU that was asked for is not in use and the CPU may not take over.
    fn check(&self) -> Result<()> {
        if self.wanted == Accelerator::Cpu || self.backend.is_some() || self.cpu_fallback {
            return Ok(());
        }
        Err(Error::Accelerator(self.failure.clone().unwrap_or_default()))
    }

    /// Moves to a new backend, if that computes the right things. The CPU does its half of the test before the backend
    /// is made, and gives back the memory for it: so both never need theirs at the same time.
    #[cfg(any(test, gpu))]
    fn open_with(
        &mut self,
        rt: &mut Runtime,
        new: impl FnOnce(&mut Runtime, &Networks) -> Result<Box<dyn Backend>>,
    ) -> Result<()> {
        let test = SelfTest::new(rt, &self.networks);
        self.networks.trim();
        let mut backend = new(rt, &self.networks)?;
        test.check(rt, &self.networks, &mut *backend)?;
        self.backend = Some(backend);
        Ok(())
    }

    #[cfg(test)]
    pub fn set_backend(&mut self, backend: Box<dyn Backend>) {
        (self.backend, self.lacks) = (Some(backend), 0);
        (self.wanted, self.cpu_fallback) = (Accelerator::Gpu, true);
        self.prepared = None;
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
    #[cfg_attr(not(any(test, feature = "probes")), allow(dead_code))] // only for measuring
    pub fn accelerator_bytes(&self) -> usize {
        self.backend.as_ref().map_or(0, |backend| backend.bytes())
    }

    #[cfg(test)]
    pub fn networks(&self) -> &Networks {
        &self.networks
    }

    /// Forgets the voice that was prepared.
    pub fn forget(&mut self) {
        self.backend_forgets();
        (self.prepared, self.is_voiced, self.clip) = (None, false, None);
    }

    /// Computes what all pieces with this voice have in common, unless that is done.
    pub fn prepare(&mut self, rt: &mut Runtime, voice: &Voice, method: Method) -> Result<()> {
        self.check()?;
        if !method.prepares() {
            // This method has no use for them.
            self.clip = None;
            self.backend_forgets();
            return Ok(());
        }
        if let (Some(backend), true) = (&mut self.backend, self.prepared != Some(method)) {
            // The backend drops the last one first.
            self.prepared = None;
            let mut prepared = backend.prepare(rt, &self.networks, voice, method);
            if prepared.is_err() {
                backend.trim();
                prepared = backend.prepare(rt, &self.networks, voice, method);
            }
            match prepared {
                Ok(()) => self.prepared = Some(method),
                Err(error) => self.lacks_memory(error)?,
            }
        }
        if self.backend.is_none() {
            self.prepare_on_the_cpu(rt, voice, method);
        }
        Ok(())
    }

    fn backend_forgets(&mut self) {
        if let (Some(backend), Some(_)) = (&mut self.backend, self.prepared.take()) {
            backend.forget();
        }
    }

    fn prepare_on_the_cpu(&mut self, rt: &mut Runtime, voice: &Voice, method: Method) {
        if method.prepares() && self.clip.as_ref().is_none_or(|clip| clip.method != method) {
            // The memory of the old one first.
            self.clip = None;
            self.clip = Some(self.networks.decoder.clip(rt, voice, method));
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
    ) -> Result<(Vec<f32>, Accelerator)> {
        self.prepare(rt, voice, method)?;
        if (self.prepared == Some(method) || !method.prepares()) && self.has_room(voice, tokens.len(), method)? {
            let samples = self.accelerated(rt, voice, tokens, method, random.clone());
            if let Err(Error::Accelerator(_)) = &samples {
                // From `lacks_memory`: only this text is lost.
                return samples.map(|_| unreachable!());
            }
            if let Some(samples) = self.or_give_up(samples)?.flatten() {
                self.lacks = 0;
                return Ok((samples, Accelerator::Gpu));
            }
        }
        Ok((self.on_the_cpu(rt, voice, tokens, method, random), Accelerator::Cpu))
    }

    fn has_room(&mut self, voice: &Voice, tokens: usize, method: Method) -> Result<bool> {
        let frames = FRAMES * (voice.clip.len() + tokens);
        let Some(backend) = &mut self.backend else { return Ok(false) };
        if !backend.takes(frames) {
            if self.cpu_fallback {
                return Ok(false);
            }
            return Err(Error::Accelerator("a sentence is too long for the GPU".to_owned()));
        }
        let mut room = backend.make_room(voice, tokens, method);
        if room.is_err() {
            backend.trim();
            room = backend.make_room(voice, tokens, method);
        }
        let Err(error) = room else { return Ok(true) };
        self.lacks_memory(error)?;
        Ok(false)
    }

    /// Leaves one piece to the CPU, or all of them if there was no memory for the last ones either. If the CPU may not
    /// take over, this is an error, and the GPU stays in use: there may be memory later.
    fn lacks_memory(&mut self, error: Error) -> Result<()> {
        if !self.cpu_fallback {
            self.backend.iter_mut().for_each(|backend| backend.trim());
            return Err(Error::Accelerator(error.to_string()));
        }
        self.lacks += 1;
        if self.lacks == PATIENCE {
            self.or_give_up::<()>(Err(error))?;
        }
        Ok(())
    }

    /// Nothing if there is no memory for the tones.
    fn accelerated(
        &mut self,
        rt: &mut Runtime,
        voice: &Voice,
        tokens: &[u32],
        method: Method,
        mut random: Random,
    ) -> Result<Option<Vec<f32>>> {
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
        #[cfg(feature = "probes")]
        let pitch = self.steady_pitch.map_or(pitch, |hz| vec![hz; FRAMES * tokens.len()]);
        #[cfg(test)]
        let pitch = self.pitch.clone().filter(|other| other.len() == pitch.len()).unwrap_or(pitch);
        self.is_voiced = is_voiced(&pitch);
        rt.stage_done("pitch");
        let excitation = if self.is_voiced { networks.vocoder.excitation(rt, &pitch, &mut random) } else { Vec::new() };
        if self.is_voiced {
            if let Err(error) = backend.make_room_for_tones() {
                return self.lacks_memory(error).map(|()| None);
            }
        }
        let source = if self.is_voiced { Source::Fresh(&excitation) } else { stored };
        if self.is_voiced || expects_pitch {
            backend.start_spectrum(rt, networks, &mel, source)?;
        }
        let spectrum = backend.finish_spectrum(rt, networks, &mel, source)?;
        check!(is_finite(&spectrum), "the GPU made a sound that is not finite");
        Ok(Some(networks.vocoder.finish(rt, spectrum)))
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
        // The CPU needs the voice's clip too, and it should not be in memory twice.
        self.backend_forgets();
        self.prepare_on_the_cpu(rt, voice, method);
        let Networks { decoder, vocoder } = &self.networks;
        let mel = decoder.spectrogram(rt, voice, self.clip.as_ref(), tokens, method, &mut random);
        if let Some(seed) = self.noise {
            random = Random::new(seed, tokens.len() as u64);
        }
        let samples = vocoder.run(rt, &mel, &mut random);
        if self.backend.is_some() {
            self.clip = None;
            self.networks.trim();
        }
        samples
    }

    /// Passes a result on. After an error there is no GPU any more, only the reason.
    fn or_give_up<T>(&mut self, result: Result<T>) -> Result<Option<T>> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(error) => {
                (self.backend, self.prepared) = (None, None);
                self.failure = Some(error.to_string());
                self.check().map(|()| None)
            }
        }
    }
}

/// Two seconds of made-up speech, clip included, as the CPU computes it. There are more kinds of GPUs and drivers than
/// anyone can try, and some have bugs; better slow than noise.
#[cfg(any(test, gpu))]
pub(super) struct SelfTest {
    voice: Voice,
    tokens: Vec<u32>,
    noise: Tensor,
    /// By each of [`METHODS`](Self::METHODS).
    mels: [Tensor; 2],
    excitation: Vec<f32>,
    /// Of the first one, with this excitation and with stored noise.
    spectra: [Tensor; 2],
}

#[cfg(any(test, gpu))]
impl SelfTest {
    /// Together they use all that the GPU has for the decoder.
    const METHODS: [Method; 2] = [Method::Fast, Method::Balanced];
    /// No multiples of anything in the shaders.
    const TOKENS: usize = 25;
    const CLIP: usize = 26;
    /// So that the noise begins anew in the middle.
    const START: usize = LOOP - Self::TOKENS;
    /// Frames at both ends where stored noise is another than computed noise, as that has nothing before and after.
    pub const EDGE: usize = 8;
    /// In dB, for the spectrogram and for the spectrum. An Apple M GPU reaches 55 and 53.
    const MIN_RATIO: [f64; 2] = [50.0, 48.0];

    fn new(rt: &mut Runtime, networks: &Networks) -> Self {
        let Networks { decoder, vocoder } = networks;
        let mut random = Random::new(1, 0);
        let mut normal = |count: usize, mean: f32, spread: f32| {
            let mut values = vec![0.0; count];
            random.normal(&mut values);
            values.iter_mut().for_each(|x| *x = mean + spread * *x);
            values
        };
        let tokens = |count: usize| (0..count as u32).map(|i| i * 2477 % SOUNDS).collect::<Vec<_>>();
        let voice = Voice {
            name: String::new(),
            origin: String::new(),
            licence: String::new(),
            speaker: Vec::new(),
            prompt: Vec::new(),
            clip: tokens(Self::CLIP),
            // About as loud as speech.
            clip_mel: normal(BANDS * FRAMES * Self::CLIP, -5.0, 2.0),
            clip_speaker: normal(192, 0.0, 1.0),
        };
        let tokens = tokens(Self::TOKENS);
        let noise = decoder.noise(rt, &voice, tokens.len(), &mut random);
        let mels = Self::METHODS.map(|method| {
            let clip = decoder.clip(rt, &voice, method);
            decoder.run(rt, &voice, Some(&clip), &tokens, method, &noise)
        });
        let mel = &mels[0];
        let excitation = vocoder.excitation(rt, &vec![0.0; mel.len()], &mut random);
        let stored = vocoder.looped(rt, Self::START, mel.len());
        let spectra = [&excitation, &stored].map(|excitation| vocoder.spectrum(rt, mel, excitation));
        Self { voice, tokens, noise, mels, excitation, spectra }
    }

    fn ratios(&self, rt: &mut Runtime, networks: &Networks, backend: &mut dyn Backend) -> Result<[f64; 4]> {
        let mut spectrogram = |method, expected| {
            backend.prepare(rt, networks, &self.voice, method)?;
            backend.make_room(&self.voice, self.tokens.len(), method)?;
            let mel = backend.spectrogram(rt, networks, &self.voice, &self.tokens, method, &self.noise)?;
            Ok::<_, Error>(ratio(expected, &mel, 0))
        };
        let [fast, balanced] = [0, 1].map(|i| spectrogram(Self::METHODS[i], &self.mels[i]));
        let (fast, balanced) = (fast?, balanced?);
        let mel = &self.mels[0];
        let mut spectrum = |source| {
            backend.start_spectrum(rt, networks, mel, source)?;
            backend.finish_spectrum(rt, networks, mel, source)
        };
        let [fresh, stored] = [spectrum(Source::Fresh(&self.excitation))?, spectrum(Source::Stored(Self::START))?];
        let inner = Self::EDGE * stored.len() / mel.len();
        let [by_fresh, by_stored] = &self.spectra;
        Ok([fast, balanced, ratio(by_fresh, &fresh, 0), ratio(by_stored, &stored, inner)])
    }

    fn check(&self, rt: &mut Runtime, networks: &Networks, backend: &mut dyn Backend) -> Result<()> {
        let ratios = self.ratios(rt, networks, backend)?;
        let [mel, spectrum] = Self::MIN_RATIO;
        for (ratio, least) in ratios.into_iter().zip([mel, mel, spectrum, spectrum]) {
            // False for a ratio that is not a number.
            let correct = ratio >= least;
            check!(correct, "the GPU computes wrong results for Chatterbox Nano ({ratio:.0} dB)");
        }
        Ok(())
    }
}

/// Signal to noise in dB, without `edge` steps at both ends. Not a number if either is not finite.
#[cfg(any(test, gpu))]
fn ratio(expected: &Tensor, found: &Tensor, edge: usize) -> f64 {
    let (mut signal, mut noise) = (0.0, f64::MIN_POSITIVE);
    for (expected, found) in expected.rows().zip(found.rows()) {
        for (&x, &y) in expected.iter().zip(found).take(expected.len() - edge).skip(edge) {
            signal += f64::from(x).powi(2);
            noise += (f64::from(x) - f64::from(y)).powi(2);
        }
    }
    10.0 * (signal / noise).log10()
}

fn is_finite(tensor: &Tensor) -> bool {
    tensor.rows().flatten().all(|x| x.is_finite())
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::decoder::tests::{saved, METHODS};
    use super::super::excitation::FRAME;
    use super::super::language::tests::{floats, golden, CASES};
    use super::super::tests::model;
    use super::super::voice::Voices;
    use super::*;
    use crate::weights::Weights;
    use std::sync::{Arc, Mutex};

    const SEED: u64 = 7;

    pub fn load() -> (Runtime, Networks, Voice) {
        load_model("chatterbox_nano")
    }

    pub fn load_model(name: &str) -> (Runtime, Networks, Voice) {
        let weights = Weights::open(model(&format!("{name}.ktw"))).unwrap();
        let networks = Networks { decoder: Decoder::new(&weights).unwrap(), vocoder: Vocoder::new(&weights).unwrap() };
        let voice = Voices::load(model(&format!("{name}.cbv"))).unwrap().voice("original").unwrap();
        (Runtime::new(4).unwrap(), networks, voice)
    }

    /// Tokens that mean nothing, but keep every part busy.
    pub fn babble(count: usize) -> Vec<u32> {
        (0..count as u32).map(|i| i * 37 % 6000).collect()
    }

    /// Computes on the CPU, and fails when told to.
    pub struct Pretender {
        clip: Option<Clip>,
        room: usize,
        /// How many calls of that name go well before.
        pub after: usize,
        pub panics: bool,
        /// The call that goes wrong, how often it does, and whether it then gives nonsense instead of an error.
        fails: (&'static str, usize, bool),
        calls: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Pretender {
        pub fn new(fails: (&'static str, usize, bool)) -> (Box<Self>, Arc<Mutex<Vec<&'static str>>>) {
            let calls = Arc::default();
            (
                Box::new(Self { clip: None, room: 1400, after: 0, panics: false, fails, calls: Arc::clone(&calls) }),
                calls,
            )
        }

        fn goes_wrong(&mut self, call: &'static str) -> bool {
            self.calls.lock().unwrap().push(call);
            if self.fails.0 != call || self.fails.1 == 0 {
                return false;
            }
            if self.after > 0 {
                self.after -= 1;
                return false;
            }
            assert!(!self.panics, "{call} panics");
            self.fails.1 -= 1;
            true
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

        fn make_room_for_tones(&mut self) -> Result<()> {
            check!(!self.goes_wrong("make_room_for_tones"), "make_room_for_tones failed");
            Ok(())
        }

        fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice, method: Method) -> Result<()> {
            check!(!self.goes_wrong("prepare"), "prepare failed");
            self.clip = Some(networks.decoder.clip(rt, voice, method));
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
            usize::from(self.clip.is_some())
        }

        fn trim(&mut self) {
            self.calls.lock().unwrap().push("trim");
        }

        fn forget(&mut self) {
            self.clip = None;
        }
    }

    fn expected(rt: &mut Runtime, networks: &Networks, voice: &Voice, tokens: &[u32], method: Method) -> Vec<f32> {
        let mut random = Random::new(SEED, 0);
        let clip = networks.decoder.clip(rt, voice, method);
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
        let clip = networks.decoder.clip(rt, voice, Method::Fast);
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

    /// Does what a [`Pretender`] does, but adds a little to one of its results.
    struct Wrong(Box<Pretender>, usize);

    impl Backend for Wrong {
        fn takes(&self, frames: usize) -> bool {
            self.0.takes(frames)
        }
        fn make_room(&mut self, voice: &Voice, tokens: usize, method: Method) -> Result<()> {
            self.0.make_room(voice, tokens, method)
        }
        fn make_room_for_tones(&mut self) -> Result<()> {
            self.0.make_room_for_tones()
        }
        fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice, method: Method) -> Result<()> {
            self.0.prepare(rt, networks, voice, method)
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
            let result = self.0.spectrogram(rt, networks, voice, tokens, method, noise)?;
            Ok(self.off(if method == Method::Balanced { 3 } else { 0 }, result))
        }
        fn start_spectrum(&mut self, rt: &mut Runtime, own: &Networks, mel: &Tensor, source: Source) -> Result<()> {
            self.0.start_spectrum(rt, own, mel, source)
        }
        fn finish_spectrum(
            &mut self,
            rt: &mut Runtime,
            networks: &Networks,
            mel: &Tensor,
            source: Source,
        ) -> Result<Tensor> {
            let result = self.0.finish_spectrum(rt, networks, mel, source)?;
            Ok(self.off(if matches!(source, Source::Fresh(_)) { 1 } else { 2 }, result))
        }
        fn bytes(&self) -> usize {
            0
        }
        fn trim(&mut self) {}
        fn forget(&mut self) {}
    }

    impl Wrong {
        fn off(&self, result: usize, mut x: Tensor) -> Tensor {
            if result == self.1 {
                x.rows_mut().flatten().for_each(|x| *x += 1.0);
            }
            x
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_gpu_that_computes_nonsense_is_not_used() {
        let (mut rt, networks, _) = load();
        let mut sound = Sound::new(networks);
        for wrong in 0..5 {
            let backend = Wrong(Pretender::new(("", 0, false)).0, wrong);
            let error = sound.open_with(&mut rt, |_, _| Ok(Box::new(backend))).err().map(|error| error.to_string());
            match error {
                None => assert!(wrong == 4 && sound.accelerator() == Accelerator::Gpu, "{wrong}"),
                Some(error) => {
                    assert!(wrong < 4 && error.contains("wrong results for Chatterbox Nano"), "{wrong}: {error}");
                    assert_eq!(sound.accelerator(), Accelerator::Cpu);
                }
            }
        }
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
            let (samples, by) = sound.run(&mut rt, &voice, tokens, Method::Fast, Random::new(SEED, 0)).unwrap();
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
            let (_, by) = sound.run(&mut rt, &voice, &tokens, Method::Fast, Random::new(SEED, 0)).unwrap();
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
            fn make_room_for_tones(&mut self) -> Result<()> {
                Ok(())
            }
            fn prepare(&mut self, _: &mut Runtime, _: &Networks, _: &Voice, _: Method) -> Result<()> {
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
            fn forget(&mut self) {}
            fn trim(&mut self) {}
        }
        let (mut rt, networks, voice) = load();
        let starts = Arc::default();
        let mut sound = Sound::new(networks);
        sound.set_backend(Box::new(Starts(Arc::clone(&starts))));
        let kinds: Vec<_> = (0..4).flat_map(|seed| (0..4).map(move |piece| (seed, piece))).collect();
        for (seed, piece) in kinds.iter().chain(&kinds) {
            sound.run(&mut rt, &voice, &babble(5), Method::Fast, Random::new(*seed, *piece)).unwrap();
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
        let expected = METHODS.map(|(method, _)| expected(&mut rt, &networks, &voice, &tokens, method));
        let mut sound = Sound::new(networks);
        // Every method follows every other one, whose clip is not its own.
        for i in [0, 1, 2, 0, 2, 1, 0] {
            let method = METHODS[i].0;
            let (samples, by) = sound.run(&mut rt, &voice, &tokens, method, Random::new(SEED, 0)).unwrap();
            assert!(samples == expected[i] && by == Accelerator::Cpu, "{method:?}");
        }
        assert_eq!(sound.failure(), None);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn the_cpu_takes_over_wherever_the_backend_fails() {
        let (mut rt, networks, voice) = load();
        let tokens = babble(20);
        let methods = [Method::Fast, Method::Balanced];
        let expected = methods.map(|method| expected(&mut rt, &networks, &voice, &tokens, method));
        let mut sound = Sound::new(networks);
        let failures = [
            ("spectrogram", 1, false),
            ("spectrogram", 1, true),
            ("start_spectrum", 1, false),
            ("finish_spectrum", 1, false),
            ("finish_spectrum", 1, true),
        ];
        for (fails, i) in failures.into_iter().flat_map(|fails| [(fails, 0), (fails, 1)]) {
            sound.forget();
            let (backend, calls) = Pretender::new(fails);
            sound.set_backend(backend);
            for piece in 0..2 {
                let (samples, by) = sound.run(&mut rt, &voice, &tokens, methods[i], Random::new(SEED, 0)).unwrap();
                assert!(samples == expected[i], "{fails:?}, {:?}, piece {piece}", methods[i]);
                assert_eq!((by, sound.accelerator()), (Accelerator::Cpu, Accelerator::Cpu));
                let failure = sound.failure().unwrap();
                assert!(failure.contains(if fails.2 { "not finite" } else { fails.0 }), "{fails:?}: {failure}");
                let calls = std::mem::take(&mut *calls.lock().unwrap());
                assert_eq!(calls.is_empty(), piece == 1, "{fails:?}: {calls:?}");
            }
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_forgotten_voice_leaves_nothing_in_the_backend() {
        let (mut rt, networks, voice) = load();
        let mut sound = Sound::new(networks);
        sound.set_backend(Pretender::new(("", 0, false)).0);
        sound.prepare(&mut rt, &voice, Method::Balanced).unwrap();
        assert_eq!(sound.accelerator_bytes(), 1);
        sound.forget();
        assert_eq!(sound.accelerator_bytes(), 0);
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
            let (samples, by) = sound.run(&mut rt, &voice, tokens, Method::Fast, Random::new(SEED, 0)).unwrap();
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
    fn without_a_fallback_a_lack_of_memory_costs_one_piece() {
        let (mut rt, networks, voice) = load();
        let mut sound = Sound::new(networks);
        for (call, lacks) in [("make_room", 2), ("prepare", 2), ("make_room_for_tones", 1)] {
            let (backend, calls) = Pretender::new((call, lacks, false));
            sound.set_backend(backend);
            sound.cpu_fallback = false;
            sound.pitch = (call == "make_room_for_tones").then(|| vec![200.0; FRAMES * 5]);
            let mut run = || sound.run(&mut rt, &voice, &babble(5), Method::Fast, Random::new(SEED, 0));
            assert!(matches!(run(), Err(Error::Accelerator(_))), "{call}");
            assert_eq!(calls.lock().unwrap().last(), Some(&"trim"), "{call}");
            assert_eq!(run().unwrap().1, Accelerator::Gpu, "{call}");
        }
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn no_memory_costs_one_piece_only() {
        let (mut rt, networks, voice) = load();
        let mut sound = Sound::new(networks);
        let mut speak = |call, lacks| {
            sound.set_backend(Pretender::new((call, lacks, false)).0);
            sound.pitch = (call == "make_room_for_tones").then(|| vec![200.0; FRAMES * 5]);
            let mut by = || sound.run(&mut rt, &voice, &babble(5), Method::Fast, Random::new(SEED, 0)).unwrap().1;
            let by = [by(), by(), by(), by()].map(|by| by == Accelerator::Gpu);
            (by, sound.accelerator())
        };
        // Every piece asks twice.
        for call in ["make_room", "prepare"] {
            assert_eq!(speak(call, 1), ([true; 4], Accelerator::Gpu), "{call}");
            assert_eq!(speak(call, 2), ([false, true, true, true], Accelerator::Gpu), "{call}");
            assert_eq!(speak(call, 4), ([false, false, true, true], Accelerator::Gpu), "{call}");
            assert_eq!(speak(call, 6), ([false; 4], Accelerator::Cpu), "{call}");
        }
        // Here only once.
        let call = "make_room_for_tones";
        assert_eq!(speak(call, 1), ([false, true, true, true], Accelerator::Gpu));
        assert_eq!(speak(call, 2), ([false, false, true, true], Accelerator::Gpu));
        assert_eq!(speak(call, 3), ([false; 4], Accelerator::Cpu));
    }
}
