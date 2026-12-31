//! Making a voice from a recording: three networks listen to it, and what they and a spectrogram say is the voice.
mod campplus;
mod loudness;
mod resample;
mod spectrogram;
mod speech_tokens;
#[cfg(test)]
mod tests;
mod voice_encoder;

use super::engine::THREADS;
use super::voice::{Voice, BANDS, CLIP, PROMPT};
use crate::check;
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::weights::Weights;
use campplus::Campplus;
use loudness::loudness;
use resample::{resample, resample_clip};
use spectrogram::Spectrograms;
use speech_tokens::SpeechTokenizer;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use voice_encoder::{trimmed, VoiceEncoder};

/// Samples per second for the networks, and for the sound part's spectrogram.
const LOW: usize = 16_000;
const HIGH: usize = 24_000;
/// Speech tokens per second.
const TOKENS: usize = 25;
/// How loud recordings are made, in LUFS.
const LOUDNESS: f64 = -27.0;

/// Makes voices for [`ChatterboxTts`](crate::ChatterboxTts) from recordings, on the device.
///
/// ```no_run
/// # let (samples, sample_rate) = (vec![0.0], 48_000);
/// use bokbok::{ChatterboxTts, ChatterboxCloner};
///
/// let mut cloner = ChatterboxCloner::open("models/chatterbox_nano_clone.ktw")?;
/// cloner.make_voice(&samples, sample_rate, "me", "me.cbv")?;
/// let mut tts = ChatterboxTts::open("models/chatterbox_nano")?;
/// tts.add_voices("me.cbv")?;
/// for speech in tts.stream("Hello there.", Some("me"))? { /* play it */ }
/// # Ok::<(), bokbok::Error>(())
/// ```
///
/// **Only clone your own voice, or one whose speaker agreed.** Recordings and voice files are personal data: whoever has
/// the file can speak with that voice, and what was said is still in it, as speech tokens.
pub struct ChatterboxCloner {
    rt: Runtime,
    path: PathBuf,
    spectrograms: Spectrograms,
    tokenizer: SpeechTokenizer,
    campplus: Campplus,
    encoder: VoiceEncoder,
}

impl std::fmt::Debug for ChatterboxCloner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatterboxCloner").field("weights", &self.path).finish_non_exhaustive()
    }
}

/// A recording as the networks take it.
struct Signals {
    /// The first ten seconds at 24 kHz.
    clip: Vec<f32>,
    /// The same at 16 kHz.
    clip_low: Vec<f32>,
    /// Everything at 16 kHz. Not the same numbers, since the original has two ways to get there.
    all_low: Vec<f32>,
}

impl ChatterboxCloner {
    /// The sample rates that recordings may have.
    pub const SAMPLE_RATES: RangeInclusive<u32> = 8_000..=192_000;

    /// Opens the networks, `chatterbox_nano_clone.ktw`. The file must not change while they are in use. Speaking does not
    /// need it.
    pub fn open(weights: impl AsRef<Path>) -> Result<Self> {
        let path = weights.as_ref().to_owned();
        let weights = Weights::open(&path)?;
        let parts = || {
            let networks = (SpeechTokenizer::new(&weights)?, Campplus::new(&weights)?, VoiceEncoder::new(&weights)?);
            Ok((Spectrograms::new(&weights)?, networks))
        };
        let (spectrograms, (tokenizer, campplus, encoder)) = parts().map_err(|e: Error| e.in_file(&path))?;
        Ok(Self { rt: Runtime::new(THREADS)?, path, spectrograms, tokenizer, campplus, encoder })
    }

    /// How many threads to compute with, counting the caller's. The default is 2.
    pub fn threads(mut self, threads: usize) -> Result<Self> {
        self.rt = Runtime::new(threads)?;
        Ok(self)
    }

    /// Writes a voice file, `.cbv`, with the voice of this recording under this name.
    ///
    /// `samples` are mono, from -1 to 1. There have to be more than 5 seconds of one person, without music or echo; 10 to
    /// 15 are best. What comes later only refines what the voice is like, not how it speaks.
    ///
    /// A recording that is of no use gives [`Error::UnusableRecording`]. The file appears only when it is complete, and
    /// replaces one that was there.
    pub fn make_voice(&mut self, samples: &[f32], sample_rate: u32, name: &str, path: impl AsRef<Path>) -> Result<()> {
        check_name(name)?;
        let signals = Signals::new(samples, sample_rate).map_err(unusable)?;
        let voice = self.listen(&signals, name);
        self.rt.scratch.trim();
        voice.map_err(unusable)?.write(path)
    }

    fn listen(&mut self, signals: &Signals, name: &str) -> Result<Voice> {
        let rt = &mut self.rt;
        let spoken = trimmed(&signals.all_low)?;
        let mel = self.spectrograms.voice(rt, spoken);
        let speaker = self.encoder.run(rt, &mel);
        let mel = self.spectrograms.speaker(rt, &signals.clip_low);
        let clip_speaker = self.campplus.run(rt, &mel);
        let mel = self.spectrograms.tokens(rt, &signals.clip_low);
        let mut clip = self.tokenizer.run(rt, &mel);
        let start = &signals.all_low[..signals.all_low.len().min(PROMPT * LOW / TOKENS)];
        let mel = self.spectrograms.tokens(rt, start);
        let prompt = self.tokenizer.run(rt, &mel);
        let mel = self.spectrograms.clip(rt, &signals.clip);
        // Two frames for each token. A recording may end within a token.
        clip.truncate(mel.len() / 2);
        let clip_mel: Vec<f32> = mel.rows().flat_map(|row| &row[..2 * clip.len()]).copied().collect();
        debug_assert_eq!(clip_mel.len(), BANDS * 2 * clip.len());
        let voice = Voice {
            name: name.to_owned(),
            origin: "A recording of the speaker".to_owned(),
            licence: "Personal: not to be shared".to_owned(),
            speaker,
            prompt,
            clip,
            clip_mel,
            clip_speaker,
        };
        voice.checked()
    }
}

/// Blames the recording for an error found while listening to it.
fn unusable(error: Error) -> Error {
    match error {
        Error::Other(why) => Error::UnusableRecording(why),
        named => named,
    }
}

fn check_name(name: &str) -> Result<()> {
    const LONGEST: usize = 64;
    check!(!name.is_empty() && !name.contains(char::is_control), "a voice needs a name, without control characters");
    check!(name.len() <= LONGEST, "the name has {} bytes in UTF-8, but {LONGEST} are the most", name.len());
    Ok(())
}

impl Signals {
    fn new(samples: &[f32], sample_rate: u32) -> Result<Self> {
        let rates = ChatterboxCloner::SAMPLE_RATES;
        check!(
            rates.contains(&sample_rate),
            "a sample rate of {sample_rate}, not {} to {}",
            rates.start(),
            rates.end()
        );
        let least = 5 * sample_rate as usize;
        let seconds = samples.len() as f64 / f64::from(sample_rate);
        check!(samples.len() > least, "the recording has {seconds:.1} seconds, but more than 5 are needed");
        check!(samples.iter().all(|x| x.is_finite()), "a sample of the recording is not finite");
        let mut all = resample(samples, sample_rate as usize, HIGH);
        let Some(loudness) = loudness(&all) else { return Err(Error::new("the recording is silent")) };
        let gain = 10f64.powf((LOUDNESS - loudness) / 20.0) as f32;
        all.iter_mut().for_each(|x| *x *= gain);
        let all_low = resample(&all, HIGH, LOW);
        all.truncate(CLIP * HIGH / TOKENS);
        Ok(Self { clip_low: resample_clip(&all), all_low, clip: all })
    }
}
