//! Runs a [`Model`]: one text at a time, or several overlapped.
use crate::accel::{self, Accelerator, Backend};
use crate::check;
use crate::cpu;
use crate::error::{Error, Result};
use crate::kernels;
use crate::model::{Model, Noise, Observer, Prosody, Rendering, Runtime, MAX_FRAMES, STYLE_LEN};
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
    /// Also runs the text model in int8, or in half precision on a GPU if that is faster for its length. Either can
    /// shift the length of a sound by one frame (25 ms).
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
    /// clips them for playing. If none is finite, the model file is damaged.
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
    /// Computes the decoder and the bulk of the vocoder, unless the CPU does.
    backend: Option<Box<dyn Backend>>,
    precision: Precision,
    /// Whether speed was preferred to the exact timing of the speech.
    fast_text: bool,
    /// Whether the backend, while there is one, runs the text model, if a text is long enough.
    text_on_backend: bool,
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
            .field("precision", &self.precision())
            .field("accelerator", &self.accelerator())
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
            backend: None,
            precision: Precision::Exact,
            fast_text: false,
            text_on_backend: false,
            seed: 0,
            test_noise: None,
            peak_bytes: 0,
            cpus: Vec::new(),
            overlap: None,
        })
    }

    /// Selects the precision, as far as this device supports it; [`Synthesizer::precision`] tells what it became.
    ///
    /// On Apple devices the CPU stays exact, because its matrix unit is fastest in single precision.
    pub fn set_precision(&mut self, wanted: Precision) {
        let native = !kernels::uses_accelerate();
        let int8_text = native && wanted == Precision::Fastest && cpu::has_i8mm();
        let half_vocoder = native && wanted != Precision::Exact && cpu::has_fp16();
        self.precision = match (int8_text, half_vocoder) {
            (true, _) => Precision::Fastest,
            (false, true) => Precision::HalfVocoder,
            (false, false) => Precision::Exact,
        };
        let fast_text = wanted == Precision::Fastest;
        if self.fast_text != fast_text {
            self.fast_text = fast_text;
            // If the accelerator has stopped working, the CPU goes on, and `accelerator` tells.
            let _ = self.set_backend_text();
        }
        let halves = self.halves.iter_mut().flat_map(|halves| halves.iter_mut());
        for runtime in halves.chain([&mut self.runtime]) {
            runtime.int8_text = int8_text;
            runtime.half_vocoder = half_vocoder;
        }
    }

    /// The precision in effect. An accelerator can make it [`Precision::Fastest`] where the CPU alone could not.
    /// Texts that are too short for the accelerator then still use the best that the CPU supports.
    pub fn precision(&self) -> Precision {
        if self.backend.is_some() && self.text_on_backend {
            Precision::Fastest
        } else {
            self.precision
        }
    }

    /// Moves the decoder and the bulk of the vocoder to other hardware, which mixes half and single precision whatever
    /// the [`Precision`]. Prepares it right away, which can take a few tenths of a second.
    ///
    /// Fails if this device or build cannot do it, and leaves the CPU in charge. Should the hardware fail later,
    /// the CPU takes over in the middle of the synthesis, and keeps the work: [`Synthesizer::accelerator`] tells.
    pub fn set_accelerator(&mut self, accelerator: Accelerator) -> Result<()> {
        self.backend = None;
        self.backend = accel::open(accelerator, self.model.vocoder_core())?;
        self.set_backend_text()
    }

    /// Has the backend run the text model if that is wanted and works. If not, the CPU does well enough. Fails, and
    /// drops the backend, only if that has stopped working altogether.
    fn set_backend_text(&mut self) -> Result<()> {
        self.text_on_backend = false;
        let Some(backend) = &mut self.backend else { return Ok(()) };
        self.text_on_backend = self.fast_text && accel::open_text(&mut **backend, self.model.text_model()).is_ok();
        if !self.text_on_backend {
            backend.set_text(None).inspect_err(|_| self.backend = None)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_backend(&mut self, backend: Box<dyn Backend>) {
        self.backend = Some(backend);
        let _ = self.set_backend_text();
    }

    #[cfg(test)]
    pub(crate) fn backend_takes_text(&self, tokens: usize) -> bool {
        self.backend.as_ref().is_some_and(|backend| backend.takes_text(tokens))
    }

    /// The accelerator in use.
    pub fn accelerator(&self) -> Accelerator {
        if self.backend.is_some() {
            Accelerator::Gpu
        } else {
            Accelerator::Cpu
        }
    }

    /// Refuses speech longer than this with [`Error::TooLong`], instead of longer than [`MAX_FRAMES`]. To be called
    /// before anything is spoken.
    pub(crate) fn set_max_frames(&mut self, frames: usize) {
        debug_assert!(frames <= MAX_FRAMES && self.halves.is_none());
        self.runtime.max_frames = frames;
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

    /// Whether batches overlap their chunks. By default they do if there are enough threads to gain from it, or an
    /// accelerator.
    pub fn set_overlap(&mut self, overlap: bool) {
        self.overlap = Some(overlap);
    }

    /// Whether to time the stages of each synthesis, for [`Synthesizer::stage_times`].
    pub fn set_profiling(&mut self, profiling: bool) {
        self.runtime.set_profiling(profiling);
    }

    /// The most working memory the last synthesis held at once, in bytes, not counting the weights. For an
    /// overlapped batch, the sum of what each half held at most. Includes an accelerator's.
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Returns cached working memory to the system.
    pub fn trim(&mut self) {
        self.runtime.scratch.trim();
        self.halves = None;
        if let Some(backend) = &mut self.backend {
            backend.trim();
        }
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
    #[cfg_attr(not(feature = "probes"), allow(dead_code))] // else only the GPU's tests use it
    pub(crate) fn set_observer(&mut self, observer: Option<Observer>) {
        self.runtime.observer = observer;
    }

    /// Speaks one chunk. `speed` is relative to the voice's own: above 1 is faster.
    ///
    /// The result does not depend on the number of threads.
    pub fn synthesize(&mut self, chunk: Chunk, speed: f32) -> Result<Audio> {
        let (audio, _) = self.synthesize_in_turn(chunk, None, None, speed)?;
        Ok(audio)
    }

    /// Speaks one chunk with all threads. If there is a `next` one, works out its prosody while an accelerator, if
    /// in use, is busy with this one.
    fn synthesize_in_turn(
        &mut self,
        chunk: Chunk,
        ready: Option<Prosody>,
        next: Option<Chunk>,
        speed: f32,
    ) -> Result<(Audio, Option<Result<Prosody>>)> {
        let test_noise = self.test_noise.take();
        let noise = test_noise.as_deref().map_or(Noise::Seed(self.seed), Noise::Values);
        let (model, runtime, backend) = (&*self.model, &mut self.runtime, &mut self.backend);
        runtime.scratch.reset_peak();
        let prosody = match ready {
            Some(prosody) => prosody,
            None => model.predict(runtime, backend, chunk.tokens, false, chunk.style, speed)?,
        };
        // The GPU has nothing to do until this chunk's sound is ready for it: time for the next chunk's text.
        let text_started = next.is_some_and(|next| model.start_text(runtime, backend, next.tokens));
        let rendering = model.start_render(runtime, backend, &prosody, chunk.style, noise)?;
        self.seed = Noise::next_seed(self.seed);
        // Without an accelerator at work, this chunk is as good as done and should not wait for the next. A text
        // started for that is then lost, but sounds too long for the accelerator are rare.
        let next = next.filter(|_| matches!(rendering, Rendering::Started { .. }));
        let next = next.map(|next| model.predict(runtime, backend, next.tokens, text_started, next.style, speed));
        // Before the backend lets go of what it does not want to keep.
        let accelerator_bytes = backend.as_ref().map_or(0, |backend| backend.working_bytes());
        let samples = model.finish_render(runtime, backend, rendering);
        self.peak_bytes = runtime.scratch.peak_bytes() + accelerator_bytes;
        runtime.scratch.end_round();
        Ok((Audio { samples, durations: prosody.durations }, next))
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
        if self.backend.is_some() && self.overlaps() {
            return self.synthesize_staggered(chunks, speed, on_audio);
        }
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

    /// A batch whose chunks take turns between the CPU and an accelerator.
    fn synthesize_staggered(
        &mut self,
        chunks: &[Chunk],
        speed: f32,
        mut on_audio: impl FnMut(usize, Audio) -> bool,
    ) -> Result<usize> {
        let mut ready = None;
        for (i, &chunk) in chunks.iter().enumerate() {
            // Nobody should wait longer for the first sound than for all of the first chunk.
            let next = if i == 0 { None } else { chunks.get(i + 1).copied() };
            let (audio, next) = self.synthesize_in_turn(chunk, ready.transpose()?, next, speed)?;
            ready = next;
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

    /// Speaks one chunk of a series, and if [`Synthesizer::overlaps`] also works out the prosody of the `next` one,
    /// to be passed back as `ready` with it. The audio is the same as from calling [`Synthesizer::synthesize`] for
    /// each.
    pub(crate) fn synthesize_ahead(
        &mut self,
        chunk: Chunk,
        ready: Option<Prosody>,
        next: Option<Chunk>,
        speed: f32,
    ) -> Result<(Audio, Option<Result<Prosody>>)> {
        let next = next.filter(|_| self.overlaps());
        if self.backend.is_some() || next.is_none() {
            return self.synthesize_in_turn(chunk, ready, next, speed);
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
        if self.backend.is_some() {
            return self.overlap.unwrap_or(true);
        }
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
            // Only the CPU gets here: with a backend, chunks take turns.
            let rendering = model.start_render(back, &mut self.backend, &prosody, chunk.style, Noise::Seed(self.seed));
            let samples = rendering.map(|rendering| model.finish_render(back, &mut self.backend, rendering));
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
            runtime.max_frames = self.runtime.max_frames;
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
    let prosody = model.predict(runtime, &mut None, chunk.tokens, false, chunk.style, speed);
    runtime.scratch.end_round();
    prosody
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::STYLE_LEN;
    use crate::testing::models_with;

    #[test]
    fn little_memory_is_lost_between_tensors() {
        let tokens: Vec<i32> = (0..240).map(|i| if i % 6 == 0 { 16 } else { 43 + i * 7 % 26 }).collect();
        for name in ["nano.ktw", "pico.ktw", "mini.ktw", "kokoro.ktw"] {
            let Some(folder) = models_with(&[name]) else { continue };
            let model = Arc::new(Model::load(folder.join(name)).unwrap());
            for half_vocoder in [false, true].into_iter().filter(|half| !half || cpu::has_fp16()) {
                // Whether gaps can be filled depends on the length.
                for (tokens, speed) in [(&tokens[..60], 1.3), (&tokens[..60], 0.6), (&tokens[..], 0.4)] {
                    let mut synthesizer = Synthesizer::new(model.clone(), 4).unwrap();
                    // Set directly, because Accelerate is preferred to half precision on a Mac.
                    synthesizer.runtime.half_vocoder = half_vocoder;
                    let chunk = Chunk { tokens, style: &[0.1; STYLE_LEN] };
                    let seconds = synthesizer.synthesize(chunk, speed).unwrap().samples.len() / 24_000;
                    let (needed, used) = (synthesizer.peak_bytes(), synthesizer.runtime.scratch.touched_bytes());
                    let case = format!("{name}, {seconds} s, half precision {half_vocoder}: {used} for {needed} bytes");
                    eprintln!("{case}");
                    assert!(used <= needed + needed / 10, "{case}");
                }
            }
        }
    }
}
