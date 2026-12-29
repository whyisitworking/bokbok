//! Voices: what the model keeps of a recording. A pack of them, `.cbv`, is a KTW1 file.
use crate::check;
use crate::error::{Error, Result};
use crate::weights::Weights;
#[cfg(test)]
use crate::weights::{self, Values};
use std::path::{Path, PathBuf};

/// The most speech tokens of the recording that the language part hears: 15 seconds.
pub(super) const PROMPT: usize = 375;
/// The most speech tokens of the recording that the sound part hears: 10 seconds.
pub(super) const CLIP: usize = 250;
/// The sound part looks ahead at the end of the clip, so what it makes of this many tokens there depends on what follows.
const CLIP_END: usize = 6;
/// What is kept of the clip is a multiple of so many tokens, since the GPU computes four steps at a time.
const KEPT_STEP: usize = 4;
/// Speech tokens that stand for sound. The two after them start and end speech.
pub(super) const SOUNDS: u32 = 6561;
/// Bands of a spectrogram.
pub(super) const BANDS: usize = 80;

const FORMAT: i32 = 1;

/// An open pack.
pub(super) struct Voices {
    path: PathBuf,
    file: Weights,
    names: Vec<String>,
}

/// What the model keeps of a recording.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Voice {
    pub name: String,
    /// Where the recording comes from.
    pub origin: String,
    pub licence: String,
    /// How the voice sounds, for the language part.
    pub speaker: Vec<f32>,
    /// Speech tokens of the recording, for the language part.
    pub prompt: Vec<u32>,
    /// Speech tokens of the recording, for the sound part.
    pub clip: Vec<u32>,
    /// The spectrogram of the clip, `[80][2 * clip]`.
    pub clip_mel: Vec<f32>,
    /// How the voice sounds, for the sound part.
    pub clip_speaker: Vec<f32>,
}

impl Voices {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_owned();
        let file = Weights::open(&path)?;
        let format = file.i32("format").map_err(|e| e.in_file(&path))?;
        if *format != [FORMAT] {
            return Err(Error::new(format!("voices of format {:?}, not {FORMAT}", &*format)).in_file(&path));
        }
        let mut names: Vec<_> =
            file.names().filter_map(|name| name.strip_suffix(".speaker")).map(str::to_owned).collect();
        names.sort_unstable();
        Ok(Self { path, file, names })
    }

    /// In alphabetical order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The voice of this name. Upper and lower case are the same.
    pub fn voice(&self, name: &str) -> Result<Voice> {
        let Some(known) = self.names.iter().find(|known| known.eq_ignore_ascii_case(name)) else {
            return Err(Error::UnknownVoice(name.to_owned()));
        };
        self.read(known).and_then(Voice::checked).map_err(|e| e.in_file(&self.path))
    }

    fn read(&self, name: &str) -> Result<Voice> {
        let record = |part: &str| format!("{name}.{part}");
        let floats = |part: &str| {
            let count = self.file.shape(&record(part))?.iter().try_fold(1usize, |n, d| n.checked_mul(*d));
            Ok::<_, Error>(self.file.f32(&record(part), count.unwrap_or(usize::MAX))?.to_vec())
        };
        let tokens =
            |part: &str| Ok::<_, Error>(self.file.i32(&record(part))?.iter().map(|&token| token as u32).collect());
        let notes = String::from_utf8_lossy(&self.file.raw(&record("notes"))?).into_owned();
        let note = |key: &str| {
            let value = notes.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix('='));
            value.unwrap_or_default().to_owned()
        };
        Ok(Voice {
            name: name.to_owned(),
            origin: note("origin"),
            licence: note("licence"),
            speaker: floats("speaker")?,
            prompt: tokens("prompt")?,
            clip: tokens("clip")?,
            clip_mel: floats("clip_mel")?,
            clip_speaker: floats("clip_speaker")?,
        })
    }
}

impl Voice {
    /// Tokens of the clip, from its start, of which the sound part keeps what it computed. Pieces compute the others anew.
    pub fn kept(&self) -> usize {
        (self.clip.len() - CLIP_END) / KEPT_STEP * KEPT_STEP
    }

    fn checked(self) -> Result<Self> {
        let name = &self.name;
        check!(self.speaker.len() == 256 && self.clip_speaker.len() == 192, "voice {name}: wrong size of the speaker");
        check!((1..=PROMPT).contains(&self.prompt.len()), "voice {name}: {} tokens in the prompt", self.prompt.len());
        check!(
            (CLIP_END + KEPT_STEP..=CLIP).contains(&self.clip.len()),
            "voice {name}: {} tokens in the clip",
            self.clip.len()
        );
        check!(
            self.clip_mel.len() == BANDS * 2 * self.clip.len(),
            "voice {name}: the spectrogram is not as long as the clip"
        );
        check!(self.prompt.iter().chain(&self.clip).all(|&token| token < SOUNDS), "voice {name}: not a speech token");
        let mut values = self.speaker.iter().chain(&self.clip_mel).chain(&self.clip_speaker);
        check!(values.all(|x| x.is_finite()), "voice {name}: a number is not finite");
        Ok(self)
    }

    /// Writes a pack with this voice alone.
    #[cfg(test)]
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        Self::write_all(std::slice::from_ref(self), path)
    }

    #[cfg(test)]
    pub fn write_all(voices: &[Self], path: impl AsRef<Path>) -> Result<()> {
        let mut records = vec![("format".to_owned(), Values::Integers(&[FORMAT]))];
        let integers = |tokens: &[u32]| tokens.iter().map(|&token| token as i32).collect::<Vec<_>>();
        let line = |text: &str| text.replace(['\n', '\r'], " ");
        let owned = voices.iter().map(|voice| {
            let notes = format!("origin={}\nlicence={}", line(&voice.origin), line(&voice.licence));
            (integers(&voice.prompt), integers(&voice.clip), notes)
        });
        let owned: Vec<_> = owned.collect();
        for (voice, (prompt, clip, notes)) in voices.iter().zip(&owned) {
            let parts = [
                ("speaker", Values::Floats(&voice.speaker)),
                ("prompt", Values::Integers(prompt)),
                ("clip", Values::Integers(clip)),
                ("clip_mel", Values::Floats(&voice.clip_mel)),
                ("clip_speaker", Values::Floats(&voice.clip_speaker)),
                ("notes", Values::Bytes(notes.as_bytes())),
            ];
            records.extend(parts.map(|(part, values)| (format!("{}.{part}", voice.name), values)));
        }
        weights::write(path.as_ref(), &records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chatterbox::tests::{model, temporary};

    fn original() -> Voice {
        Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("Original").unwrap()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn round_trip_is_exact() {
        let voices = Voices::load(model("chatterbox_nano.cbv")).unwrap();
        assert_eq!(voices.names(), ["original"]);
        let voice = original();
        assert_eq!((voice.speaker.len(), voice.prompt.len()), (256, 375));
        assert_eq!((voice.clip.len(), voice.clip_mel.len(), voice.clip_speaker.len()), (250, 80 * 500, 192));
        assert_eq!((&*voice.licence, voice.origin.contains("Resemble AI")), ("MIT", true));
        let path = temporary("round-trip.cbv");
        voice.write(&path).unwrap();
        let again = Voices::load(&path).unwrap().voice("original").unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(again, voice);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_broken_pack_is_an_error() {
        #[track_caller]
        fn refused(path: &Path) {
            let result = Voices::load(path).and_then(|voices| voices.voice("original"));
            std::fs::remove_file(path).unwrap();
            let error = result.expect_err("no error").to_string();
            assert!(error.contains(&*path.file_name().unwrap().to_string_lossy()), "{error}");
        }
        #[track_caller]
        fn spoiled(name: &str, spoil: impl FnOnce(&mut Voice)) {
            let (path, mut voice) = (temporary(name), original());
            spoil(&mut voice);
            voice.write(&path).unwrap();
            refused(&path);
        }
        let bytes = std::fs::read(model("chatterbox_nano.cbv")).unwrap();
        for (name, len) in [("cut-table.cbv", 200), ("cut-values.cbv", bytes.len() - 100)] {
            let path = temporary(name);
            std::fs::write(&path, &bytes[..len]).unwrap();
            refused(&path);
        }
        let path = temporary("missing.cbv");
        let at = bytes.windows(15).position(|name| name == b"original.prompt").unwrap();
        let mut without = bytes;
        without[at + 9] = b'q';
        std::fs::write(&path, without).unwrap();
        refused(&path);

        spoiled("long-clip.cbv", |voice| {
            voice.clip.push(1);
            voice.clip_mel.extend([0.0; 160]);
        });
        spoiled("short-clip.cbv", |voice| {
            voice.clip.truncate(9);
            voice.clip_mel.truncate(2 * 9 * BANDS);
        });
        spoiled("no-clip.cbv", |voice| (voice.clip, voice.clip_mel) = (Vec::new(), Vec::new()));
        spoiled("clip-token.cbv", |voice| voice.clip[3] = 6561);
        spoiled("prompt-token.cbv", |voice| voice.prompt[3] = 6561);
        spoiled("negative-token.cbv", |voice| voice.prompt[3] = u32::MAX);
        spoiled("long-prompt.cbv", |voice| voice.prompt.push(1));
        spoiled("short-mel.cbv", |voice| voice.clip_mel.truncate(80 * 499));
        spoiled("speaker.cbv", |voice| voice.speaker.truncate(255));
        spoiled("not-finite.cbv", |voice| voice.clip_mel[7] = f32::NAN);
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn an_unknown_voice_is_named() {
        let error = Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("nobody").unwrap_err();
        assert!(matches!(error, Error::UnknownVoice(name) if name == "nobody"));
    }
}
