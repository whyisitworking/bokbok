//! What to do when an accelerator fails: let the CPU do it.
use super::{open_gpu, open_text, Accelerator, Backend};
use crate::error::Result;
use crate::model::{Bert, CoreInputs, VocoderCore};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

/// The part of the network that runs on an accelerator, while there is one that works. The first time that one fails,
/// it is dropped, and the CPU does that work and all that follows.
#[derive(Default)]
pub(crate) struct Offload {
    backend: Option<Box<dyn Backend>>,
    /// Whether the backend runs the text model, if a text is long enough.
    has_text: bool,
    failure: Option<String>,
}

impl Offload {
    /// Moves to `accelerator`, with the text model if one is given. If that fails, everything stays on the CPU.
    pub fn open(&mut self, accelerator: Accelerator, core: &VocoderCore, bert: Option<&Bert>) -> Result<()> {
        // First, so that the memory of the last one is free.
        *self = Self::default();
        if accelerator == Accelerator::Gpu {
            self.backend = Some(self.or_give_up(open_gpu(core))?);
        }
        self.set_text(bert)
    }

    #[cfg(test)]
    pub fn to(backend: Box<dyn Backend>) -> Self {
        Self { backend: Some(backend), ..Self::default() }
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
                Err(error) => self.failure = Some(error.to_string()),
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
    pub fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> bool {
        let Some(backend) = self.backend.as_mut().filter(|backend| backend.fits(inputs)) else { return false };
        let started = backend.start(rt, core, inputs, style);
        self.or_give_up(started).is_ok()
    }

    /// Waits for what was started. If this returns nothing, it is left to the caller.
    pub fn finish(&mut self, rt: &mut Runtime) -> Option<Tensor> {
        let finished = self.backend.as_mut()?.finish(rt);
        self.or_give_up(finished).ok()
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
    pub fn finish_text(&mut self, rt: &mut Runtime) -> Option<Tensor> {
        let finished = self.backend.as_mut()?.text()?.finish_text(rt);
        self.or_give_up(finished).ok()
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
