//! The sound part on a GPU, through Vulkan. The shaders are in `src/accel/vulkan/shaders/chatterbox`, and what they have
//! in common is in `flow.glsl` there. The vocoder also uses shaders of the other models.
mod decoder;
mod kernels;
mod vocoder;

use super::attention::HEADS;
use super::decoder::{Method, FRAMES};
use super::sampling::Random;
use super::sound::{Backend, Networks, Source};
use super::voice::Voice;
use crate::check;
use crate::error::Result;
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use decoder::{GpuClip, GpuDecoder};
use kernels::Device;
use std::time::Duration;
use vocoder::GpuVocoder;

/// Frames of a piece that there must be room for, the voice's clip included: 28 seconds.
const ROOM: usize = 1400;

/// How long to wait for the GPU, once for each submission of a piece of so many frames. It may be busy drawing.
fn patience(frames: usize) -> Duration {
    const TOKENS_PER_SECOND: usize = 25;
    Duration::from_secs(10) + Duration::from_secs_f64(frames as f64 / (2 * FRAMES * TOKENS_PER_SECOND) as f64)
}

pub(super) struct VulkanSound {
    decoder: GpuDecoder,
    vocoder: GpuVocoder,
    clip: Option<GpuClip>,
    device: Device,
}

impl VulkanSound {
    pub fn open(rt: &mut Runtime, networks: &Networks) -> Result<Self> {
        let device = Device::open()?;
        // The largest buffer has the attention's scores, in groups of four halves.
        let most = HEADS / 4 * ROOM * ROOM;
        check!(device.gpu.fits(most) && device.gpu.fits_singles(most / 2), "this GPU's buffers are too small");
        let decoder = GpuDecoder::new(&device, rt, &networks.decoder)?;
        let vocoder = GpuVocoder::new(&device, rt, &networks.vocoder)?;
        Ok(Self { decoder, vocoder, clip: None, device })
    }
}

impl Backend for VulkanSound {
    fn takes(&self, frames: usize) -> bool {
        frames <= ROOM
    }

    fn make_room(&mut self, voice: &Voice, tokens: usize, method: Method) -> Result<()> {
        let kept = if method.prepares() { voice.kept() } else { 0 };
        let all = voice.clip.len() + tokens;
        self.decoder.make_room(&self.device, FRAMES * (all - kept), FRAMES * all)?;
        self.vocoder.make_room(&self.device, FRAMES * tokens)
    }

    fn make_room_for_tones(&mut self) -> Result<()> {
        self.vocoder.make_room_for_tones(&self.device)
    }

    fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice, method: Method) -> Result<()> {
        // The memory of the old one first.
        self.clip = None;
        let noise = networks.decoder.noise(rt, voice, 0, &mut Random::new(0, 0));
        self.clip = Some(self.decoder.clip(rt, &self.device, &networks.decoder, voice, method, &noise)?);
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
        let is_ready = self.clip.as_ref().is_some_and(|clip| clip.method == method);
        check!(is_ready || !method.prepares(), "no voice was prepared for this method");
        let Self { decoder, clip, device, .. } = self;
        decoder.run(rt, device, &networks.decoder, voice, clip.as_ref(), tokens, method, noise)
    }

    fn start_spectrum(&mut self, rt: &mut Runtime, networks: &Networks, mel: &Tensor, source: Source) -> Result<()> {
        self.vocoder.start(rt, &self.device, &networks.vocoder, mel, source)
    }

    fn finish_spectrum(
        &mut self,
        rt: &mut Runtime,
        networks: &Networks,
        mel: &Tensor,
        source: Source,
    ) -> Result<Tensor> {
        self.vocoder.finish(rt, &self.device, &networks.vocoder, mel, source)
    }

    fn bytes(&self) -> usize {
        let clip = self.clip.as_ref().map_or(0, GpuClip::bytes);
        clip + [self.decoder.weight_bytes(), self.decoder.work_bytes()].iter().sum::<usize>()
            + [self.vocoder.weight_bytes(), self.vocoder.work_bytes()].iter().sum::<usize>()
    }

    fn trim(&mut self) {
        self.decoder.trim();
        self.vocoder.trim();
    }

    fn forget(&mut self) {
        self.clip = None;
    }
}

#[cfg(test)]
mod tests;
