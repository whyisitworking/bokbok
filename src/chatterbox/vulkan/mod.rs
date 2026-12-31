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
use crate::accel::vulkan::device::{Gpu, Priority};
use crate::check;
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::tensor::Tensor;
use decoder::{GpuClip, GpuDecoder};
use kernels::Device;
use std::sync::Arc;
use std::time::Duration;
use vocoder::GpuVocoder;

/// Frames of a piece that there must be room for, the voice's clip included: 28 seconds.
const ROOM: usize = 1400;

/// How long the GPU may take to begin with a piece at low priority. A game that leaves no time for one frame leaves none
/// for the next either.
const TURN: Duration = Duration::from_secs(1);

/// Speech is made ahead of time and can wait. At normal priority, a list that scrolled meanwhile was late with a fifth of
/// its frames on an Adreno 830; at low priority with none, and speech without a list took as long. But beside a game that
/// never lets the GPU rest, low priority gets no turn at all. Then the work begins anew at normal priority, and stays there.
pub(super) struct VulkanSound {
    /// Nothing if it could not be opened again.
    work: Option<Work>,
    /// The GPU at low priority that was given up, until it is done with what it had. Then its memory is free.
    stuck: Option<Arc<Gpu>>,
}

/// Everything on one opened GPU, whose priority is fixed.
struct Work {
    decoder: GpuDecoder,
    vocoder: GpuVocoder,
    clip: Option<GpuClip>,
    device: Device,
}

impl Work {
    fn open(gpu: Arc<Gpu>, rt: &mut Runtime, networks: &Networks) -> Result<Self> {
        // The largest buffer has the attention's scores, in groups of four halves.
        let most = HEADS / 4 * ROOM * ROOM;
        check!(gpu.fits(most) && gpu.fits_singles(most / 2), "this GPU's buffers are too small");
        let device = Device::new(gpu)?;
        let decoder = GpuDecoder::new(&device, rt, &networks.decoder)?;
        let vocoder = GpuVocoder::new(&device, rt, &networks.vocoder)?;
        Ok(Self { decoder, vocoder, clip: None, device })
    }

    fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice, method: Method) -> Result<()> {
        // The memory of the old one first.
        self.clip = None;
        let noise = networks.decoder.noise(rt, voice, 0, &mut Random::new(0, 0));
        self.clip = Some(self.decoder.clip(rt, &self.device, &networks.decoder, voice, method, &noise)?);
        Ok(())
    }

    fn bytes(&self) -> usize {
        let clip = self.clip.as_ref().map_or(0, GpuClip::bytes);
        clip + [self.decoder.weight_bytes(), self.decoder.work_bytes()].iter().sum::<usize>()
            + [self.vocoder.weight_bytes(), self.vocoder.work_bytes()].iter().sum::<usize>()
    }
}

impl VulkanSound {
    pub fn open(rt: &mut Runtime, networks: &Networks) -> Result<Self> {
        let mut new = Self { work: None, stuck: None };
        let gpu = Gpu::open(Priority::Low)?;
        // Before there is any memory to lose.
        if gpu.priority() == Priority::Low && !gpu.gets_a_turn(TURN)? {
            new.hurry(gpu, rt, networks)?;
            return Ok(new);
        }
        match Work::open(Arc::clone(&gpu), rt, networks) {
            Ok(work) => new.work = Some(work),
            // The vocoder's noise is computed here.
            Err(_) if is_starved(&gpu) => new.hurry(gpu, rt, networks)?,
            Err(error) => return Err(error),
        }
        Ok(new)
    }

    fn work(&mut self) -> Result<&mut Work> {
        self.work.as_mut().ok_or_else(|| Error::new("the GPU could not be opened again"))
    }

    /// Goes on at normal priority instead of with this GPU.
    fn hurry(&mut self, low: Arc<Gpu>, rt: &mut Runtime, networks: &Networks) -> Result<()> {
        // Its memory is free from here on, before more is needed, unless the GPU has some of the work.
        self.work = None;
        self.stuck = Some(low);
        self.work = Some(Work::open(Gpu::open(Priority::Normal)?, rt, networks)?);
        Ok(())
    }

    /// Goes on at normal priority if that is what the last step lacked. Then it has to be done again.
    fn hurries(&mut self, rt: &mut Runtime, networks: &Networks) -> Result<bool> {
        let gpu = Arc::clone(&self.work()?.device.gpu);
        let is_starved = is_starved(&gpu);
        if is_starved {
            self.hurry(gpu, rt, networks)?;
        }
        Ok(is_starved)
    }

    /// Does this once there is a turn, and again at normal priority if it takes too long.
    fn in_turn<T>(
        &mut self,
        rt: &mut Runtime,
        networks: &Networks,
        run: impl Fn(&mut Work, &mut Runtime) -> Result<T>,
    ) -> Result<T> {
        self.stuck.take_if(|gpu| gpu.is_idle());
        let gpu = Arc::clone(&self.work()?.device.gpu);
        if is_starved(&gpu) || (gpu.priority() == Priority::Low && !gpu.gets_a_turn(TURN)?) {
            self.hurry(gpu, rt, networks)?;
        }
        let result = run(self.work()?, rt);
        if result.is_err() && self.hurries(rt, networks)? {
            return run(self.work()?, rt);
        }
        result
    }
}

/// Whether low priority may be all that is wrong.
fn is_starved(gpu: &Gpu) -> bool {
    gpu.priority() == Priority::Low && gpu.is_late()
}

impl Backend for VulkanSound {
    fn takes(&self, frames: usize) -> bool {
        frames <= ROOM
    }

    fn make_room(&mut self, voice: &Voice, tokens: usize, method: Method) -> Result<()> {
        let kept = if method.prepares() { voice.kept() } else { 0 };
        let all = voice.clip.len() + tokens;
        let Work { decoder, vocoder, device, .. } = self.work()?;
        decoder.make_room(device, FRAMES * (all - kept), FRAMES * all)?;
        vocoder.make_room(device, FRAMES * tokens)
    }

    fn make_room_for_tones(&mut self) -> Result<()> {
        let Work { vocoder, device, .. } = self.work()?;
        vocoder.make_room_for_tones(device)
    }

    fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice, method: Method) -> Result<()> {
        self.in_turn(rt, networks, |work, rt| work.prepare(rt, networks, voice, method))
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
        self.in_turn(rt, networks, |work, rt| {
            // After a change of priority.
            if method.prepares() && work.clip.is_none() {
                work.prepare(rt, networks, voice, method)?;
            }
            let Work { decoder, clip, device, .. } = work;
            let is_ready = clip.as_ref().is_some_and(|clip| clip.method == method);
            check!(is_ready || !method.prepares(), "no voice was prepared for this method");
            decoder.run(rt, device, &networks.decoder, voice, clip.as_ref(), tokens, method, noise)
        })
    }

    fn start_spectrum(&mut self, rt: &mut Runtime, networks: &Networks, mel: &Tensor, source: Source) -> Result<()> {
        let start =
            |work: &mut Work, rt: &mut Runtime| work.vocoder.start(rt, &work.device, &networks.vocoder, mel, source);
        let started = start(self.work()?, rt);
        // This waits for what was started before.
        if started.is_err() && self.hurries(rt, networks)? {
            return start(self.work()?, rt);
        }
        started
    }

    fn finish_spectrum(
        &mut self,
        rt: &mut Runtime,
        networks: &Networks,
        mel: &Tensor,
        source: Source,
    ) -> Result<Tensor> {
        let finish =
            |work: &mut Work, rt: &mut Runtime| work.vocoder.finish(rt, &work.device, &networks.vocoder, mel, source);
        let finished = finish(self.work()?, rt);
        if finished.is_err() && self.hurries(rt, networks)? {
            self.start_spectrum(rt, networks, mel, source)?;
            return finish(self.work()?, rt);
        }
        finished
    }

    fn bytes(&self) -> usize {
        self.work.as_ref().map_or(0, Work::bytes) + self.stuck.as_ref().map_or(0, |gpu| gpu.left_bytes())
    }

    fn trim(&mut self) {
        if let Some(work) = &mut self.work {
            work.decoder.trim();
            work.vocoder.trim();
        }
    }

    fn forget(&mut self) {
        if let Some(work) = &mut self.work {
            work.clip = None;
        }
    }
}

#[cfg(test)]
mod tests;
