//! What the language model computed from a voice, in a file, so that an app that starts again need not wait for it.
//!
//! ```text
//! "CBPF" u32 version, u64 key, u64 length, u64 checksum, then the data
//! ```
use super::language::Prefix;
use super::voice::Voice;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// To be raised whenever the data has another form, or the engine would compute something else.
const VERSION: u32 = 1;
const HEADER: usize = 32;
/// Bytes of the record `identity` in the model's file.
pub(super) const IDENTITY: usize = 32;

/// FNV-1a over words of 64 bits. It finds damage, not forgery: whoever can write here can also replace the voices.
struct Hash(u64);

impl Hash {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, bytes: &[u8]) {
        for word in bytes.chunks(8) {
            let mut padded = [0; 8];
            padded[..word.len()].copy_from_slice(word);
            self.0 = (self.0 ^ u64::from_le_bytes(padded)).wrapping_mul(0x100_0000_01b3);
        }
        self.0 = (self.0 ^ bytes.len() as u64).wrapping_mul(0x100_0000_01b3);
    }

    fn of(bytes: &[u8]) -> u64 {
        let mut hash = Self::new();
        hash.add(bytes);
        hash.0
    }
}

/// Of everything that the prefix depends on: the model's `identity`, and what the language model hears of the voice.
pub(super) fn key(identity: &[u8; IDENTITY], voice: &Voice) -> u64 {
    let mut hash = Hash::new();
    hash.add(&VERSION.to_le_bytes());
    hash.add(identity);
    hash.add(&voice.speaker.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    hash.add(&voice.prompt.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    hash.0
}

fn path(folder: &Path, key: u64) -> PathBuf {
    folder.join(format!("{key:016x}.prefix"))
}

fn header(key: u64, data: &[u8]) -> [u8; HEADER] {
    let mut header = [0; HEADER];
    header[..4].copy_from_slice(b"CBPF");
    header[4..8].copy_from_slice(&VERSION.to_le_bytes());
    for (place, number) in header[8..].as_chunks_mut::<8>().0.iter_mut().zip([key, data.len() as u64, Hash::of(data)]) {
        *place = number.to_le_bytes();
    }
    header
}

/// The prefix of a voice with so many positions, if its file is there and whole.
pub(super) fn read(folder: &Path, key: u64, positions: usize) -> Option<Prefix> {
    let mut file = fs::File::open(path(folder, key)).ok()?;
    let expected = HEADER + Prefix::file_bytes(positions);
    // Before there is memory for it.
    if file.metadata().ok()?.len() != expected as u64 {
        return None;
    }
    let mut bytes = Vec::with_capacity(expected);
    file.read_to_end(&mut bytes).ok()?;
    let (start, data) = bytes.split_at_checked(HEADER)?;
    if start != header(key, data) {
        return None;
    }
    Prefix::from_bytes(positions, data)
}

/// What goes wrong is ignored, as the file only saves time.
pub(super) fn write(folder: &Path, key: u64, prefix: &Prefix) {
    let Some(data) = prefix.to_bytes() else { return };
    let _ = try_write(folder, key, &data);
}

/// Under another name first, so that nobody ever reads half of it.
fn try_write(folder: &Path, key: u64, data: &[u8]) -> io::Result<()> {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    fs::create_dir_all(folder)?;
    let path = path(folder, key);
    let own = format!("{}-{}.unfinished", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let unfinished = path.with_extension(own);
    let written =
        fs::write(&unfinished, [&header(key, data)[..], data].concat()).and_then(|()| fs::rename(&unfinished, path));
    if written.is_err() {
        // There may be nothing.
        let _ = fs::remove_file(&unfinished);
    }
    written
}

#[cfg(test)]
mod tests {
    use super::super::language::tests::load;
    use super::super::language::Language;
    use super::super::tests::{model, temporary};
    use super::super::voice::Voices;
    use super::*;

    fn voice() -> Voice {
        Voices::load(model("chatterbox_nano.cbv")).unwrap().voice("original").unwrap()
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn a_damaged_file_is_ignored() {
        let (_, _, prefix) = load("chatterbox_nano.ktw");
        let positions = Language::positions(&voice());
        let folder = temporary("damaged");
        write(&folder, 5, &prefix);
        let file = path(&folder, 5);
        let whole = fs::read(&file).unwrap();
        let read = |bytes: &[u8]| {
            fs::write(&file, bytes).unwrap();
            super::read(&folder, 5, positions)
        };
        assert!(read(&whole).unwrap().to_bytes() == prefix.to_bytes());
        assert!(super::read(&folder, 6, positions).is_none() && super::read(&folder, 5, positions - 64).is_none());
        // Magic, version, key, length, checksum, and the data at the start, in the middle and at the end.
        for at in [0, 4, 8, 16, 24, HEADER, whole.len() / 2, whole.len() - 1] {
            for bit in [0, 7] {
                let mut damaged = whole.clone();
                damaged[at] ^= 1 << bit;
                assert!(read(&damaged).is_none(), "byte {at}, bit {bit}");
            }
        }
        for len in [0, 3, HEADER, whole.len() - 1] {
            assert!(read(&whole[..len]).is_none(), "{len} bytes");
        }
        assert!(read(&[&whole[..], &[0]].concat()).is_none(), "too long");
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1, "nothing else is left");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    #[ignore = "needs the files of reference/chatterbox"]
    fn another_model_or_voice_has_another_key() {
        let voice = voice();
        let first = key(&[1; IDENTITY], &voice);
        assert_eq!(first, key(&[1; IDENTITY], &Voice { name: "another".to_owned(), ..voice.clone() }));
        let mut identity = [1; IDENTITY];
        identity[IDENTITY - 1] = 2;
        let mut others = vec![key(&identity, &voice)];
        let mut other = voice.clone();
        other.speaker[255] += 0.1;
        others.push(key(&[1; IDENTITY], &other));
        let mut other = voice.clone();
        *other.prompt.last_mut().unwrap() ^= 1;
        others.push(key(&[1; IDENTITY], &other));
        let mut other = voice;
        other.prompt.pop();
        others.push(key(&[1; IDENTITY], &other));
        assert!(others.iter().all(|other| *other != first));
    }
}
