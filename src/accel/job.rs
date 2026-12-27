//! The course of a run on the GPU, whatever the API: one [`GpuBackend`] for Vulkan and Metal.
use super::common::KEEP_STEPS;
use super::{Backend, TextBackend};
use crate::check;
use crate::error::{Error, Result};
use crate::model::{Bert, CoreInputs, VocoderCore};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

const NOT_STARTED: &str = "nothing was started on the GPU";

/// A part of the network on a GPU, with its weights.
pub(super) trait Job: Send {
    type Input;
    type Memory: Memory;

    /// Waits until the GPU has done all that it was given.
    fn wait(&self) -> Result<()>;

    /// Working memory for this input, and the length of the longest result that it has room for.
    fn allocate(&self, input: &Self::Input) -> Result<(usize, Self::Memory)>;

    /// Has the GPU start, which is idle.
    fn submit(&self, rt: &mut Runtime, memory: &mut Self::Memory, input: &Self::Input) -> Result<()>;

    /// What the GPU has left in the memory: a result of this length.
    fn read(&self, rt: &mut Runtime, memory: &mut Self::Memory, len: usize) -> Tensor;
}

/// The buffers of a [`Job`], besides those with the weights.
pub(super) trait Memory: Send {
    fn bytes(&self) -> usize;
}

/// A [`VocoderCore`]. The length of a result is in time steps of the last stage.
pub(super) trait VocoderJob: Job<Input = CoreInputs> + Sized {
    /// The layers of a [`Bert`]. The length is in tokens.
    type Text: Job<Input = Tensor>;
    /// The length from which these run on the GPU.
    const MIN_TOKENS: usize;

    fn new(core: &VocoderCore) -> Result<Self>;

    /// Prepares the text model on the same GPU.
    fn text(&self, bert: &Bert) -> Result<Self::Text>;

    /// See [`Backend::fits`].
    fn fits(&self, inputs: &CoreInputs) -> bool;

    /// For what is submitted from now on. The GPU is idle.
    fn set_style(&mut self, core: &VocoderCore, style: &[f32]);
}

/// A job, with its memory, and how far it has come.
pub(super) struct Running<J: Job> {
    pub job: J,
    /// From the longest input so far, with the length that it has room for.
    memory: Option<(usize, J::Memory)>,
    pending: Option<Pending>,
}

enum Pending {
    /// The GPU is at work on a result of this length.
    Started(usize),
    /// Read out early, to free the GPU for something else.
    Done(Result<Tensor>),
}

impl<J: Job> Running<J> {
    pub fn new(job: J) -> Self {
        Self { job, memory: None, pending: None }
    }

    /// Forgets what was started, and waits until the GPU is idle.
    fn stop(&mut self) -> Result<&mut J> {
        self.pending = None;
        self.job.wait()?;
        Ok(&mut self.job)
    }

    /// Starts to compute a result of this length.
    pub fn start(&mut self, rt: &mut Runtime, input: &J::Input, len: usize) -> Result<()> {
        self.stop()?;
        let (room, mut memory) = match self.memory.take().filter(|(room, _)| *room >= len) {
            Some(memory) => memory,
            None => self.job.allocate(input)?,
        };
        self.job.submit(rt, &mut memory, input)?;
        self.memory = Some((room, memory));
        self.pending = Some(Pending::Started(len));
        Ok(())
    }

    /// Reads the result as soon as it is there, if one is being computed. Does not use the GPU after that.
    fn collect(&mut self, rt: &mut Runtime) {
        if let Some(Pending::Started(len)) = self.pending {
            self.pending = Some(Pending::Done(self.read(rt, len)));
        }
    }

    pub fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.collect(rt);
        let Some(Pending::Done(result)) = self.pending.take() else { return Err(Error::new(NOT_STARTED)) };
        result
    }

    fn read(&mut self, rt: &mut Runtime, len: usize) -> Result<Tensor> {
        self.job.wait()?;
        let (_, memory) = self.memory.as_mut().ok_or_else(|| Error::new(NOT_STARTED))?;
        let result = self.job.read(rt, memory, len);
        self.memory.take_if(|(room, _)| *room > KEEP_STEPS);
        // On Vulkan also if the GPU did not get to the end, see `Buffer::invalidate`.
        check!(result.rows().flatten().all(|x| x.is_finite()), "the GPU's result is not finite");
        Ok(result)
    }

    fn bytes(&self) -> usize {
        self.memory.as_ref().map_or(0, |(_, memory)| memory.bytes())
    }

    fn trim(&mut self) {
        self.pending = None;
        self.memory = None;
    }
}

/// The vocoder core on a GPU, and the text model if that is wanted.
pub(super) struct GpuBackend<V: VocoderJob> {
    pub vocoder: Running<V>,
    text: Option<Running<V::Text>>,
}

impl<V: VocoderJob> GpuBackend<V> {
    pub fn new(core: &VocoderCore) -> Result<Self> {
        Ok(Self { vocoder: Running::new(V::new(core)?), text: None })
    }

    fn text_model(&mut self) -> Result<&mut Running<V::Text>> {
        self.text.as_mut().ok_or_else(|| Error::new("the GPU has no text model"))
    }
}

impl<V: VocoderJob> Backend for GpuBackend<V> {
    fn fits(&self, inputs: &CoreInputs) -> bool {
        self.vocoder.job.fits(inputs)
    }

    fn start(&mut self, rt: &mut Runtime, core: &VocoderCore, inputs: &CoreInputs, style: &[f32]) -> Result<()> {
        // The GPU does one thing at a time, and whoever wants the text later should not have to wait for this.
        if let Some(text) = &mut self.text {
            text.collect(rt);
        }
        let job = self.vocoder.stop()?;
        check!(inputs.decoder.front.len() > 0, "nothing to compute");
        job.set_style(core, style);
        self.vocoder.start(rt, inputs, inputs.excitation.len())
    }

    fn finish(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.vocoder.finish(rt)
    }

    fn text(&mut self) -> Option<&mut dyn TextBackend> {
        Some(self)
    }

    fn working_bytes(&self) -> usize {
        self.vocoder.bytes() + self.text.as_ref().map_or(0, Running::bytes)
    }

    fn trim(&mut self) {
        self.vocoder.trim();
        if let Some(text) = &mut self.text {
            text.trim();
        }
    }
}

impl<V: VocoderJob> TextBackend for GpuBackend<V> {
    fn set_text(&mut self, bert: Option<&Bert>) -> Result<()> {
        self.text = None;
        self.vocoder.job.wait()?;
        self.text = bert.map(|bert| self.vocoder.job.text(bert)).transpose()?.map(Running::new);
        Ok(())
    }

    fn takes_text(&self, tokens: usize) -> bool {
        self.text.is_some() && tokens >= V::MIN_TOKENS
    }

    fn start_text(&mut self, rt: &mut Runtime, x: &Tensor) -> Result<()> {
        let text = self.text_model()?;
        text.stop()?;
        check!(x.len() > 0, "nothing to compute");
        text.start(rt, x, x.len())
    }

    fn finish_text(&mut self, rt: &mut Runtime) -> Result<Tensor> {
        self.text_model()?.finish(rt)
    }
}
