//! What to do when an accelerator fails: let the CPU do it if that is allowed, and otherwise say so.
use super::{open_gpu, open_text, Accelerator, Backend};
use crate::error::{Error, Result};
use crate::model::{Bert, CoreInputs, VocoderCore};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// The part of the network that runs on an accelerator, while there is one that works. The first time that one fails,
/// it is dropped. The CPU then does that work and all that follows, or nobody does.
#[derive(Default)]
pub(crate) struct Offload {
    backend: Option<Box<dyn Backend>>,
    /// Whether the backend runs the text model, if a text is long enough.
    has_text: bool,
    failure: Option<String>,
    /// What was asked for.
    wanted: Accelerator,
    /// Whether the CPU may do what the accelerator was asked to do. Counts from the next [`open`](Self::open) on for a
    /// text model that did not work there.
    pub cpu_fallback: bool,
}

impl Offload {
    /// Moves to `accelerator`, with the text model if one is given. If that fails, there is none.
    pub fn open(&mut self, accelerator: Accelerator, core: &VocoderCore, bert: Option<&Bert>) -> Result<()> {
        // First, so that the memory of the last one is free.
        *self = Self { wanted: accelerator, cpu_fallback: self.cpu_fallback, ..Self::default() };
        if accelerator == Accelerator::Gpu {
            self.backend = Some(self.or_give_up(open_gpu(core))?);
        }
        self.set_text(bert)
    }

    #[cfg(test)]
    pub fn to(backend: Box<dyn Backend>) -> Self {
        Self { backend: Some(backend), wanted: Accelerator::Gpu, cpu_fallback: true, ..Self::default() }
    }

    /// Fails if the accelerator that was asked for has stopped working and the CPU may not take over.
    pub fn check(&self) -> Result<()> {
        if self.wanted == Accelerator::Cpu || self.backend.is_some() || self.cpu_fallback {
            return Ok(());
        }
        Err(Error::Accelerator(self.failure.clone().unwrap_or_default()))
    }

    /// Runs the text model on the accelerator too if it is given and works there, and leaves it to the CPU otherwise.
    /// Fails only if the accelerator has stopped working altogether.
    pub fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        self.has_text = false;
        let Some(backend) = self.backend.as_mut().and_then(|backend| backend.text()) else { return Ok(()) };
        self.failure = None;
        if let Some(bert) = bert {
            match open_text(backend, bert) {
                Ok(()) => {
                    self.has_text = true;
                    return Ok(());
                }
                Err(error) if self.cpu_fallback => self.failure = Some(error.to_string()),
                Err(error) => return self.or_give_up(Err(error)),
            }
        }
        let cleared = backend.set_text(None);
        self.or_give_up(cleared)
    }

    /// The accelerator in use.
    pub fn accelerator(&self) -> Accelerator {
        if self.backend.is_some() {
            Accelerator::Gpu
        } else {
            Accelerator::Cpu
        }
    }

    /// Whether anything runs on an accelerator.
    pub fn is_active(&self) -> bool {
        self.backend.is_some()
    }

    /// Whether the text model does, if a text is long enough.
    pub fn has_text(&self) -> bool {
        self.has_text
    }

    /// Why the CPU has to do what an accelerator was asked to do: what last went wrong there.
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// Starts to compute what [`VocoderCore::run`] does. If this returns false, that is left to the caller.
    pub fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<bool> {
        self.check()?;
        let Some(backend) = &mut self.backend else { return Ok(false) };
        if !backend.fits(inputs) {
            if self.cpu_fallback {
                return Ok(false);
            }
            // Whoever speaks a text splits the sentence then.
            return Err(Error::TooLong);
        }
        let started = backend.start(rt, core, inputs, style);
        let started = self.or_give_up(started).is_ok();
        self.check().map(|()| started)
    }

    /// Waits for what was started. If this returns nothing, it is left to the caller.
    pub fn finish(&mut self, rt: &mut Runtime) -> Result<Option<Tensor>> {
        let finished = self.backend.as_mut().map(|backend| backend.finish(rt));
        let finished = finished.and_then(|finished| self.or_give_up(finished).ok());
        self.check().map(|()| finished)
    }

    /// Whether a text of this length should run on the accelerator.
    pub fn takes_text(&mut self, tokens: usize) -> bool {
        let text = self.backend.as_mut().and_then(|backend| backend.text());
        self.has_text && text.is_some_and(|backend| backend.takes_text(tokens))
    }

    /// Like [`Offload::start`], for the [`Bert::layers`] of the text model that the accelerator was given.
    pub fn start_text(&mut self, rt: &mut Runtime, x: &Tensor) -> bool {
        let Some(backend) = self.backend.as_mut().and_then(|backend| backend.text()) else { return false };
        let started = backend.start_text(rt, x);
        self.or_give_up(started).is_ok()
    }

    /// Like [`Offload::finish`], for the text.
    pub fn finish_text(&mut self, rt: &mut Runtime) -> Result<Option<Tensor>> {
        let finished = self.backend.as_mut().and_then(|backend| backend.text()).map(|text| text.finish_text(rt));
        let finished = finished.and_then(|finished| self.or_give_up(finished).ok());
        self.check().map(|()| finished)
    }

    /// Bytes of working memory that the accelerator holds, not counting the weights.
    pub fn working_bytes(&self) -> usize {
        self.backend.as_ref().map_or(0, |backend| backend.working_bytes())
    }

    /// Returns the accelerator's working memory to the system.
    pub fn trim(&mut self) {
        if let Some(backend) = &mut self.backend {
            backend.trim();
        }
    }

    /// Passes a result on. After an error there is no accelerator any more, only the reason.
    fn or_give_up<T>(&mut self, result: Result<T>) -> Result<T> {
        result.inspect_err(|error| {
            self.backend = None;
            self.has_text = false;
            self.failure = Some(error.to_string());
        })
    }
}
