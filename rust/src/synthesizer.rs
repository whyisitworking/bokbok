//! Runs a [`Model`]: one text at a time, or several overlapped.
use crate::check;
use crate::cpu;
use crate::error::{Error, Result};
use crate::kernels;
use crate::model::{Model, Noise, Observer, Prosody, Runtime, STYLE_LEN};
use std::panic::resume_unwind;
use std::sync::Arc;

/// Threads from which overlapping two chunks beats giving each the whole pool in turn. Measured on a Snapdragon
/// 8 Elite: 1.8 times faster with 8 threads, slower with 4.
const MIN_THREADS_TO_OVERLAP: usize = 6;

/// Most threads a synthesizer takes.
pub const MAX_THREADS: usize = 64;

/// The trade between speed and fidelity to the original model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Precision {
    /// Single precision throughout: matches the PyTorch original to about -40 dB or better.
    #[default]
    Exact,
    /// The vocoder's convolutions in half precision. The timing of the speech does not change.
    HalfVocoder,
    /// Also runs the text model in int8, which can shift the length of a sound by one frame (25 ms).
    Fastest,
}

impl std::str::FromStr for Precision {
    type Err = Error;

    /// Parses `fp32`, `fp16` or `fast`.
    fn from_str(name: &str) -> Result<Self> {
        match name {
            "fp32" => Ok(Self::Exact),
            "fp16" => Ok(Self::HalfVocoder),
            "fast" => Ok(Self::Fastest),
            _ => Err(Error::new(format!("unknown precision {name:?}: use fp32, fp16 or fast"))),
        }
    }
}

/// One text for [`Synthesizer::synthesize_batch`].
#[derive(Debug, Clone, Copy)]
pub struct Chunk<'a> {
    /// Phoneme tokens, from the [front end](crate::fe).
    pub tokens: &'a [i32],
    /// The voice, from [`Voices::style`](crate::voices::Voices::style).
    pub style: &'a [f32; STYLE_LEN],
}

/// Synthesised speech.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Audio {
    /// Samples at 24 kHz, as the network makes them. [`postprocess`](crate::audio::postprocess) trims and
    /// clips them for playing.
    pub samples: Vec<f32>,
    /// Frames of 25 ms (600 samples) for every token.
    pub durations: Vec<i32>,
}

/// Turns phoneme tokens into speech, on its own threads and memory.
pub struct Synthesizer {
    model: Arc<Model>,
    runtime: Runtime,
    /// Two smaller runtimes for overlapped synthesis, kept once made.
    halves: Option<Box<[Runtime; 2]>>,
    precision: Precision,
    seed: u64,
    /// Replaces the generated noise in the next synthesis, for tests.
    test_noise: Option<Vec<f32>>,
    peak_bytes: usize,
    /// Where to pin the workers, if anywhere.
    cpus: Vec<usize>,
    overlap: Option<bool>,
}

impl std::fmt::Debug for Synthesizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Synthesizer")
            .field("model", &self.model)
            .field("threads", &self.runtime.pool.threads())
            .field("precision", &self.precision)
            .field("seed", &self.seed)
            .finish_non_exhaustive()
    }
}

impl Synthesizer {
    /// A synthesizer with `threads` threads, counting the caller's. On phones, use as many as there are fast
    /// cores.
    pub fn new(model: Arc<Model>, threads: usize) -> Result<Self> {
        check!((1..=MAX_THREADS).contains(&threads), "n_threads must be between 1 and {MAX_THREADS}");
        Ok(Self {
            model,
            runtime: Runtime::new(threads)?,
            halves: None,
            precision: Precision::Exact,
            seed: 0,
            test_noise: None,
            peak_bytes: 0,
            cpus: Vec::new(),
            overlap: None,
        })
    }

    /// Selects the precision, as far as this CPU supports it; [`Synthesizer::precision`] tells what it became.
    ///
    /// On Apple devices everything stays exact, because their matrix unit is fastest in single precision.
    pub fn set_precision(&mut self, wanted: Precision) {
        let native = !kernels::uses_accelerate();
        let int8_text = native && wanted == Precision::Fastest && cpu::has_i8mm();
        let half_vocoder = native && wanted != Precision::Exact && cpu::has_fp16();
        self.precision = match (int8_text, half_vocoder) {
            (true, _) => Precision::Fastest,
            (false, true) => Precision::HalfVocoder,
            (false, false) => Precision::Exact,
        };
        let halves = self.halves.iter_mut().flat_map(|halves| halves.iter_mut());
        for runtime in halves.chain([&mut self.runtime]) {
            runtime.int8_text = int8_text;
            runtime.half_vocoder = half_vocoder;
        }
    }

    /// The precision in effect.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Seeds the faint noise in the voice. The same seed gives the same audio; every synthesis moves it on.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// Pins the worker threads to these CPUs, in turn. The calling thread, which works too, is left alone, as is
    /// the one that overlapped batches start. Does nothing on systems without CPU pinning.
    pub fn pin(&mut self, cpus: &[usize]) -> Result<()> {
        self.cpus = cpus.to_vec();
        // Made again, and pinned, when next needed.
        self.halves = None;
        check!(self.runtime.pool.pin(cpus), "the system refused to pin a thread");
        Ok(())
    }

    /// Whether batches overlap their chunks. By default they do if there are enough threads to gain from it.
    pub fn set_overlap(&mut self, overlap: bool) {
        self.overlap = Some(overlap);
    }

    /// Whether to time the stages of each synthesis, for [`Synthesizer::stage_times`].
    pub fn set_profiling(&mut self, profiling: bool) {
        self.runtime.set_profiling(profiling);
    }

    /// The most working memory the last synthesis held at once, in bytes, not counting the weights. For an
    /// overlapped batch, the sum of what each half held at most.
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Returns cached working memory to the system.
    pub fn trim(&mut self) {
        self.runtime.scratch.trim();
        self.halves = None;
    }

    /// Milliseconds per stage of the last synthesis that was not overlapped, if profiling is on.
    pub fn stage_times(&self) -> &[(&'static str, f64)] {
        self.runtime.stage_times()
    }

    /// Uses `values`, nine for every sample, as the noise of the next synthesis only: to compare results with
    /// those of the PyTorch original.
    #[doc(hidden)]
    pub fn set_test_noise(&mut self, values: Vec<f32>) {
        self.test_noise = Some(values);
    }

    /// Reports intermediate results from now on.
    pub(crate) fn set_observer(&mut self, observer: Option<Observer>) {
        self.runtime.observer = observer;
    }

    /// Speaks one chunk. `speed` is relative to the voice's own: above 1 is faster.
    ///
    /// The result does not depend on the number of threads.
    pub fn synthesize(&mut self, chunk: Chunk, speed: f32) -> Result<Audio> {
        let test_noise = self.test_noise.take();
        let noise = test_noise.as_deref().map_or(Noise::Seed(self.seed), Noise::Values);
        let runtime = &mut self.runtime;
        runtime.scratch.reset_peak();
        let prosody = self.model.predict(runtime, chunk.tokens, chunk.style, speed)?;
        let samples = self.model.render(runtime, &prosody, chunk.style, noise)?;
        self.seed = Noise::next_seed(self.seed);
        self.peak_bytes = runtime.scratch.peak_bytes();
        runtime.scratch.end_round();
        Ok(Audio { samples, durations: prosody.durations })
    }

    /// Speaks several chunks, such as the sentences of a paragraph, and hands each to `on_audio` with its index as
    /// soon as it is ready. `on_audio` returns whether to go on. Returns the number of chunks delivered.
    ///
    /// With enough threads, the next chunk's prosody is worked out while the current chunk's sound is. The audio
    /// is the same as from calling [`Synthesizer::synthesize`] for each chunk.
    pub fn synthesize_batch(
        &mut self,
        chunks: &[Chunk],
        speed: f32,
        mut on_audio: impl FnMut(usize, Audio) -> bool,
    ) -> Result<usize> {
        if self.overlaps() && chunks.len() > 1 {
            let mut halves = self.take_halves()?;
            let delivered = self.synthesize_overlapped(&mut halves, chunks, speed, on_audio);
            self.halves = Some(halves);
            return delivered;
        }
        for (i, &chunk) in chunks.iter().enumerate() {
            let audio = self.synthesize(chunk, speed)?;
            if !on_audio(i, audio) {
                return Ok(i + 1);
            }
        }
        Ok(chunks.len())
    }

    fn synthesize_overlapped(
        &mut self,
        halves: &mut [Runtime; 2],
        chunks: &[Chunk],
        speed: f32,
        mut on_audio: impl FnMut(usize, Audio) -> bool,
    ) -> Result<usize> {
        let mut prosody = predict(&self.model, &mut halves[0], &chunks[0], speed)?;
        for (i, chunk) in chunks.iter().enumerate() {
            let next = chunks.get(i + 1);
            let (go_on, next) = self.overlap(halves, chunk, prosody, next, speed, |audio| on_audio(i, audio))?;
            // Whether there is more to do comes before whether it failed: the caller may not want it.
            match next {
                Some(next) if go_on => prosody = next?,
                _ => return Ok(i + 1),
            }
        }
        Ok(chunks.len())
    }

    /// Speaks one chunk of a series, and with enough threads also works out the prosody of the `next` one, to be
    /// passed back as `ready` with it. The audio is the same as from calling [`Synthesizer::synthesize`] for each.
    pub(crate) fn synthesize_ahead(
        &mut self,
        chunk: Chunk,
        ready: Option<Prosody>,
        next: Option<Chunk>,
        speed: f32,
    ) -> Result<(Audio, Option<Result<Prosody>>)> {
        if ready.is_none() && (next.is_none() || !self.overlaps()) {
            return Ok((self.synthesize(chunk, speed)?, None));
        }
        let mut halves = self.take_halves()?;
        let mut audio = Audio::default();
        let next = ready
            .map_or_else(|| predict(&self.model, &mut halves[0], &chunk, speed), Ok)
            .and_then(|prosody| {
                self.overlap(&mut halves, &chunk, prosody, next.as_ref(), speed, |spoken| audio = spoken)
            })
            .map(|((), next)| next);
        self.halves = Some(halves);
        Ok((audio, next?))
    }

    /// Whether to work on two chunks at once.
    pub(crate) fn overlaps(&self) -> bool {
        let threads = self.runtime.pool.threads();
        threads > 1 && self.overlap.unwrap_or(threads >= MIN_THREADS_TO_OVERLAP)
    }

    /// Renders `chunk` and hands it to `deliver` while working out the prosody of `next`. Returns what `deliver`
    /// returned, and that prosody.
    fn overlap<T>(
        &mut self,
        [front, back]: &mut [Runtime; 2],
        chunk: &Chunk,
        prosody: Prosody,
        next: Option<&Chunk>,
        speed: f32,
        deliver: impl FnOnce(Audio) -> T,
    ) -> Result<(T, Option<Result<Prosody>>)> {
        let model = &*self.model;
        let (delivered, next) = std::thread::scope(|scope| {
            let next = next.map(|next| {
                let thread = std::thread::Builder::new().name("kitten-front".into());
                thread.spawn_scoped(scope, || predict(model, front, next, speed))
            });
            back.scratch.reset_peak();
            let samples = model.render(back, &prosody, chunk.style, Noise::Seed(self.seed));
            self.seed = Noise::next_seed(self.seed);
            self.peak_bytes = back.scratch.peak_bytes();
            back.scratch.end_round();
            let delivered = samples.map(|samples| deliver(Audio { samples, durations: prosody.durations }));
            let next = next.map(|thread| {
                let thread = thread.map_err(|e| Error::new(format!("cannot start a thread: {e}")))?;
                thread.join().unwrap_or_else(|panic| resume_unwind(panic))
            });
            (delivered, next)
        });
        self.peak_bytes += front.scratch.peak_bytes();
        Ok((delivered?, next))
    }

    /// Runtimes for the two halves of the network, which together have as many threads as the main one.
    fn take_halves(&mut self) -> Result<Box<[Runtime; 2]>> {
        let threads = self.runtime.pool.threads();
        // In int8, the text half is the lighter one.
        let front = (threads / if self.runtime.int8_text { 3 } else { 2 }).max(1);
        if let Some(halves) = self.halves.take().filter(|halves| halves[0].pool.threads() == front) {
            return Ok(halves);
        }
        let mut halves = Box::new([Runtime::new(front)?, Runtime::new(threads - front)?]);
        for runtime in halves.iter_mut() {
            runtime.int8_text = self.runtime.int8_text;
            runtime.half_vocoder = self.runtime.half_vocoder;
        }
        if !self.cpus.is_empty() {
            // Each half gets its share of the CPUs, or all of them if there are too few to share.
            let share = self.cpus.len() * front / threads;
            let (first, second) = self.cpus.split_at(share);
            for (runtime, cpus) in halves.iter_mut().zip([first, second]) {
                // Accepted for the main pool already; and a refusal only costs speed.
                runtime.pool.pin(if cpus.is_empty() { &self.cpus } else { cpus });
            }
        }
        Ok(halves)
    }
}

/// The first half of the network, on a runtime that does nothing else.
fn predict(model: &Model, runtime: &mut Runtime, chunk: &Chunk, speed: f32) -> Result<Prosody> {
    let prosody = model.predict(runtime, chunk.tokens, chunk.style, speed);
    runtime.scratch.end_round();
    prosody
}
