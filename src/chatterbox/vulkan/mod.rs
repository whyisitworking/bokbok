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
use std::cell::Cell;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;
use vocoder::GpuVocoder;

/// Frames of a piece that there must be room for, the voice's clip included: 28 seconds.
const ROOM: usize = 1400;

/// How long the GPU may take to begin with a piece at low priority. A game that leaves no time for one frame leaves none
/// for the next either.
const TURN: Duration = Duration::from_secs(1);

/// As [`TURN`], to find out whether that has changed: a few frames.
const MOMENT: Duration = Duration::from_millis(100);

/// Speech is made ahead of time and can wait. At normal priority, a list that scrolled meanwhile was late with a fifth of
/// its frames on an Adreno 830; at low priority with none, and speech without a list took as long. But beside a game that
/// never lets the GPU rest, low priority gets no turn at all. Then the work begins anew at normal priority, and goes back
/// after a text when there is time again.
pub(super) struct VulkanSound {
    /// Nothing if it could not be opened again. The next piece tries once more.
    work: Option<Work>,
    /// The method for which the voice was prepared. After a change of priority, `work` may not have the clip yet.
    prepared: Option<Method>,
    /// Whether `work` has normal priority because low priority got no turn.
    hurries: bool,
    /// Texts that are still to end before it may go back.
    stay: u32,
    /// `stay` for the next time: more each time, until a whole text gets by at low priority. Otherwise a GPU that answers
    /// questions but is too slow for work would change with every text.
    next_stay: u32,
    /// Asks for a turn at low priority meanwhile.
    scout: Option<Arc<Gpu>>,
    /// Given up while the GPU had some of the work, which needs its memory until it is done.
    stuck: Vec<Arc<Gpu>>,
}

/// What was `stuck` when its owner was dropped. The next one to be opened looks after it.
static ORPHANS: Mutex<Vec<Arc<Gpu>>> = Mutex::new(Vec::new());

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

    /// Whether low priority may be all that is wrong.
    fn is_late(&self) -> bool {
        self.device.gpu.priority() == Priority::Low && self.device.gpu.is_late()
    }

    fn bytes(&self) -> usize {
        let clip = self.clip.as_ref().map_or(0, GpuClip::bytes);
        clip + [self.decoder.weight_bytes(), self.decoder.work_bytes()].iter().sum::<usize>()
            + [self.vocoder.weight_bytes(), self.vocoder.work_bytes()].iter().sum::<usize>()
    }
}

impl VulkanSound {
    pub fn open(rt: &mut Runtime, networks: &Networks) -> Result<Self> {
        ORPHANS.lock().unwrap_or_else(PoisonError::into_inner).retain(|gpu| !gpu.is_done());
        let mut new =
            Self { work: None, prepared: None, hurries: false, stay: 0, next_stay: 0, scout: None, stuck: Vec::new() };
        let gpu = Gpu::open(Priority::Low)?;
        // Before there is any memory to lose.
        if gpu.priority() == Priority::Low && !gpu.gets_a_turn(TURN)? {
            new.scout = Some(gpu);
            new.hurry(rt, networks)?;
        } else if let Err(error) = new.open_work(Arc::clone(&gpu), rt, networks) {
            // The vocoder's noise is computed here.
            if gpu.priority() == Priority::Normal || !gpu.is_late() {
                return Err(error);
            }
            new.hurry(rt, networks)?;
        }
        Ok(new)
    }

    fn work(&mut self) -> Result<&mut Work> {
        self.work.as_mut().ok_or_else(|| Error::new("the GPU could not be opened again"))
    }

    fn open_work(&mut self, gpu: Arc<Gpu>, rt: &mut Runtime, networks: &Networks) -> Result<()> {
        let opened = Work::open(Arc::clone(&gpu), rt, networks);
        match opened {
            Ok(work) => self.work = Some(work),
            Err(error) => {
                self.leave(gpu);
                return Err(error);
            }
        }
        Ok(())
    }

    /// For a GPU whose work was dropped: keeps it if it is not done with that.
    fn leave(&mut self, gpu: Arc<Gpu>) {
        if !gpu.is_done() {
            self.stuck.push(gpu);
        }
    }

    /// Goes on at normal priority.
    fn hurry(&mut self, rt: &mut Runtime, networks: &Networks) -> Result<()> {
        if let Some(old) = self.work.take() {
            let gpu = Arc::clone(&old.device.gpu);
            // Its memory is free from here on, before more is needed, unless the GPU has some of the work.
            drop(old);
            if gpu.is_late() {
                self.leave(gpu);
            } else {
                self.scout = Some(gpu);
            }
        }
        if !self.hurries {
            self.hurries = true;
            self.stay = self.next_stay;
            self.next_stay = (2 * self.next_stay + 1).min(15);
        }
        self.open_work(Gpu::open(Priority::Normal)?, rt, networks)
    }

    /// Does this once there is a turn, and again at normal priority if it takes too long.
    fn in_turn<T>(
        &mut self,
        rt: &mut Runtime,
        networks: &Networks,
        run: impl Fn(&mut Work, &mut Runtime) -> Result<T>,
    ) -> Result<T> {
        self.stuck.retain(|gpu| !gpu.is_done());
        let is_ready = match &self.work {
            None => false,
            Some(work) if work.device.gpu.priority() == Priority::Normal => true,
            Some(work) => !work.is_late() && work.device.gpu.gets_a_turn(TURN)?,
        };
        if !is_ready {
            self.hurry(rt, networks)?;
        }
        let result = run(self.work()?, rt);
        if result.is_err() && self.work()?.is_late() {
            self.hurry(rt, networks)?;
            return run(self.work()?, rt);
        }
        result
    }

    /// Whether low priority gets its turns again.
    fn has_time(&mut self) -> bool {
        let scout = self.scout.take().map_or_else(|| Gpu::open(Priority::Low), Ok);
        let Ok(scout) = scout else { return false };
        // The first answer may be to a question from long ago.
        for _ in 0..3 {
            match scout.gets_a_turn(MOMENT) {
                Ok(true) => {}
                Ok(false) => {
                    self.scout = Some(scout);
                    return false;
                }
                Err(_) => return false,
            }
        }
        self.scout = Some(scout);
        true
    }
}

impl Drop for VulkanSound {
    fn drop(&mut self) {
        // Not what they leave alone: the GPU must be done with it first.
        self.work = None;
        let left = self.stuck.drain(..).chain(self.scout.take()).filter(|gpu| !gpu.is_idle());
        ORPHANS.lock().unwrap_or_else(PoisonError::into_inner).extend(left);
    }
}

impl Backend for VulkanSound {
    fn takes(&self, frames: usize) -> bool {
        frames <= ROOM
    }

    fn make_room(&mut self, voice: &Voice, tokens: usize, method: Method) -> Result<()> {
        let kept = if method.prepares() { voice.kept() } else { 0 };
        let all = voice.clip.len() + tokens;
        // Without it, there will be room when it is opened again.
        let Some(Work { decoder, vocoder, device, .. }) = &mut self.work else { return Ok(()) };
        decoder.make_room(device, FRAMES * (all - kept), FRAMES * all)?;
        vocoder.make_room(device, FRAMES * tokens)
    }

    fn make_room_for_tones(&mut self) -> Result<()> {
        let Work { vocoder, device, .. } = self.work()?;
        vocoder.make_room_for_tones(device)
    }

    fn prepare(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice, method: Method) -> Result<()> {
        self.prepared = None;
        self.in_turn(rt, networks, |work, rt| work.prepare(rt, networks, voice, method))?;
        self.prepared = Some(method);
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
        check!(self.prepared == Some(method) || !method.prepares(), "no voice was prepared for this method");
        let without_clip = Cell::new(false);
        let mel = self.in_turn(rt, networks, |work, rt| {
            if method.prepares() && work.clip.is_none() {
                without_clip.set(true);
                work.prepare(rt, networks, voice, method)?;
                without_clip.set(false);
            }
            let Work { decoder, clip, device, .. } = work;
            decoder.run(rt, device, &networks.decoder, voice, clip.as_ref(), tokens, method, noise)
        });
        if without_clip.get() {
            // There was no memory for it, as if there had been none to open the GPU.
            self.work = None;
        }
        mel
    }

    fn start_spectrum(&mut self, rt: &mut Runtime, networks: &Networks, mel: &Tensor, source: Source) -> Result<()> {
        let start =
            |work: &mut Work, rt: &mut Runtime| work.vocoder.start(rt, &work.device, &networks.vocoder, mel, source);
        let started = start(self.work()?, rt);
        // This waits for what was started before.
        if started.is_err() && self.work()?.is_late() {
            self.hurry(rt, networks)?;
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
        if finished.is_err() && self.work()?.is_late() {
            self.hurry(rt, networks)?;
            self.start_spectrum(rt, networks, mel, source)?;
            return finish(self.work()?, rt);
        }
        finished
    }

    fn rest(&mut self, rt: &mut Runtime, networks: &Networks, voice: &Voice) {
        self.stuck.retain(|gpu| !gpu.is_done());
        if !self.hurries {
            self.next_stay = 0;
            return;
        }
        if self.stay > 0 {
            self.stay -= 1;
            return;
        }
        if !self.has_time() {
            return;
        }
        let Some(gpu) = self.scout.take() else { return };
        // The memory of the old one first.
        self.work = None;
        self.hurries = false;
        // Whatever goes wrong here, the next piece tries it again, and says so.
        if self.open_work(gpu, rt, networks).is_err() {
            _ = self.hurry(rt, networks);
        }
        if let Some(method) = self.prepared {
            // Now, and not when the next text waits for it.
            _ = self.in_turn(rt, networks, |work, rt| work.prepare(rt, networks, voice, method));
        }
    }

    fn may_recover(&self) -> bool {
        self.work.is_none()
    }

    fn bytes(&self) -> usize {
        self.work.as_ref().map_or(0, Work::bytes) + self.stuck.iter().map(|gpu| gpu.left_bytes()).sum::<usize>()
    }

    fn trim(&mut self) {
        if let Some(work) = &mut self.work {
            work.decoder.trim();
            work.vocoder.trim();
        }
    }

    fn forget(&mut self) {
        self.prepared = None;
        if let Some(work) = &mut self.work {
            work.clip = None;
        }
    }
}

#[cfg(test)]
mod tests;
