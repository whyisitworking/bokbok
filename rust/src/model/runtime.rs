//! What a network needs to run besides its weights: threads, memory and options.
use super::MAX_FRAMES;
use crate::error::Result;
use crate::pool::ThreadPool;
use crate::tensor::{Scratch, Tensor};
use std::time::Instant;

/// Receives intermediate results as `(name, values, shape)`, laid out like the PyTorch original's.
pub(crate) type Observer = Box<dyn FnMut(&str, &[f32], &[usize]) + Send>;

/// The execution environment of a network, or of one half of it.
pub(crate) struct Runtime {
    pub pool: ThreadPool,
    pub scratch: Scratch,
    /// Run the vocoder's convolutions in half precision.
    pub half_vocoder: bool,
    /// Run the text model's linear layers in int8.
    pub int8_text: bool,
    /// The longest speech to make at once, in frames.
    pub max_frames: usize,
    pub observer: Option<Observer>,
    profile: Option<Profile>,
}

struct Profile {
    last: Instant,
    stages: Vec<(&'static str, f64)>,
}

impl Runtime {
    pub fn new(threads: usize) -> Result<Self> {
        Ok(Self {
            pool: ThreadPool::new(threads)?,
            scratch: Scratch::new(),
            half_vocoder: false,
            int8_text: false,
            max_frames: MAX_FRAMES,
            observer: None,
            profile: None,
        })
    }

    pub fn set_profiling(&mut self, profiling: bool) {
        self.profile = profiling.then(|| Profile { last: Instant::now(), stages: Vec::new() });
    }

    pub fn start_profile(&mut self) {
        if let Some(profile) = &mut self.profile {
            *profile = Profile { last: Instant::now(), stages: Vec::new() };
        }
    }

    pub fn continue_profile(&mut self) {
        if let Some(profile) = &mut self.profile {
            profile.last = Instant::now();
        }
    }

    /// Attributes the time since the previous call to `stage`.
    pub fn stage_done(&mut self, stage: &'static str) {
        if let Some(profile) = &mut self.profile {
            let now = Instant::now();
            profile.stages.push((stage, (now - profile.last).as_secs_f64() * 1e3));
            profile.last = now;
        }
    }

    /// Milliseconds per stage of the last run, if profiling.
    pub fn stage_times(&self) -> &[(&'static str, f64)] {
        self.profile.as_ref().map_or(&[], |profile| &profile.stages)
    }

    /// Reports `[1, channels, time]`.
    pub fn observe(&mut self, name: &str, tensor: &Tensor) {
        if let Some(observer) = &mut self.observer {
            let values: Vec<f32> = tensor.rows().flatten().copied().collect();
            observer(name, &values, &[1, tensor.channels(), tensor.len()]);
        }
    }

    /// Reports `[1, time, channels]`.
    pub fn observe_transposed(&mut self, name: &str, tensor: &Tensor) {
        if let Some(observer) = &mut self.observer {
            let (channels, len) = (tensor.channels(), tensor.len());
            let values: Vec<f32> = (0..len).flat_map(|t| (0..channels).map(move |c| tensor.row(c)[t])).collect();
            observer(name, &values, &[1, len, channels]);
        }
    }

    pub fn observe_slice(&mut self, name: &str, values: &[f32], shape: &[usize]) {
        if let Some(observer) = &mut self.observer {
            observer(name, values, shape);
        }
    }
}
