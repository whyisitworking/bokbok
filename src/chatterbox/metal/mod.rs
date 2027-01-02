//! The sound part on the GPU of Apple devices, through Metal. Its own kernels are in `src/accel/metal/chatterbox.metal`; the
//! convolutions are those of the other models, in `vocoder.metal`.
mod decoder;
mod kernels;
mod vocoder;

use super::decoder::{Method, FRAMES};
use super::sampling::Random;
use super::sound::{Backend, Networks, Source};
use super::voice::Voice;
use crate::accel::metal::device::Gpu;
use crate::check;
use crate::error::Result;
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use decoder::{GpuClip, GpuDecoder};
use kernels::Device;
use vocoder::GpuVocoder;

/// Frames of a piece that there must be room for, the voice's clip included: 28 seconds.
const ROOM: usize = 1400;

pub(super) struct MetalSound {
    decoder: GpuDecoder,
    vocoder: GpuVocoder,
    clip: Option<GpuClip>,
    device: Device,
}

impl MetalSound {
    pub fn open(rt: &mut Runtime, networks: &Networks) -> Result<Self> {
        let device = Device::new(Gpu::open()?)?;
        let decoder = GpuDecoder::new(&device, rt, &networks.decoder)?;
        let vocoder = GpuVocoder::new(&device, rt, &networks.vocoder)?;
        Ok(Self { decoder, vocoder, clip: None, device })
    }
}

impl Backend for MetalSound {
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
        let Self { decoder, clip, device, .. } = self;
        let is_ready = clip.as_ref().is_some_and(|clip| clip.method == method);
        check!(is_ready || !method.prepares(), "no voice was prepared for this method");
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
        self.clip.as_ref().map_or(0, GpuClip::bytes)
            + [self.decoder.weight_bytes(), self.decoder.work_bytes()].iter().sum::<usize>()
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
