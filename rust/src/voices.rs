//! Voice packs (`.ktv` files): every voice has one style vector per text length.
use crate::check;
use crate::error::{Error, Result};
use crate::model::STYLE_LEN;
use std::path::Path;
use std::sync::Arc;

const HEADER: usize = 16;
const RECORD: usize = 48;
const NAME: usize = 32;

/// The voices of one model. Cheap to clone.
#[derive(Clone)]
pub struct Voices(Arc<[Voice]>);

struct Voice {
    name: String,
    /// Indexed by the number of tokens minus one. Never empty.
    styles: Vec<[f32; STYLE_LEN]>,
}

impl std::fmt::Debug for Voices {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.names()).finish()
    }
}

impl Voices {
    /// Reads a file written by `engine/tools/convert_weights.py`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|source| Error::File { path: path.to_owned(), source })?;
        Self::parse(&bytes).map_err(|e| e.in_file(path))
    }

    fn parse(bytes: &[u8]) -> Result<Self> {
        let corrupt = || Error::new("truncated or corrupt voices file");
        let word = |at: usize| Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?) as usize);
        check!(bytes.starts_with(b"KTV1") && bytes.len() >= HEADER, "not a .ktv file");
        let count = word(4).ok_or_else(corrupt)?;
        check!(word(8) == Some(STYLE_LEN), "bad voices header");
        check!(count <= (bytes.len() - HEADER) / RECORD, "bad voices header");

        // Every voice has its own part of the file, so all of them together are no larger than it.
        let mut unclaimed = bytes.len();
        let voice = |i: usize| {
            let start = HEADER + i * RECORD;
            let name = bytes.get(start..start + NAME)?;
            let name = name.split(|&b| b == 0).next()?;
            let rows = word(start + NAME).filter(|&rows| rows > 0)?;
            let offset = u64::from_le_bytes(*bytes.get(start + NAME + 8..)?.first_chunk()?);
            let size = rows.checked_mul(STYLE_LEN * 4)?;
            unclaimed = unclaimed.checked_sub(size)?;
            let data = bytes.get(usize::try_from(offset).ok()?..)?.get(..size)?;
            let style = |row: &[u8; STYLE_LEN * 4]| {
                let values = row.as_chunks::<4>().0;
                std::array::from_fn(|i| f32::from_le_bytes(values[i]))
            };
            let styles: Vec<[f32; STYLE_LEN]> = data.as_chunks().0.iter().map(style).collect();
            if !styles.as_flattened().iter().all(|x| x.is_finite()) {
                return None;
            }
            Some(Voice { name: String::from_utf8_lossy(name).into_owned(), styles })
        };
        (0..count).map(voice).collect::<Option<_>>().map(Self).ok_or_else(corrupt)
    }

    /// All names, in the model's order; the first is its default voice.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.0.iter().map(|voice| voice.name.as_str())
    }

    /// The style of a voice for a chunk of `tokens` tokens. Upper and lower case in `name` are the same.
    pub fn style(&self, name: &str, tokens: usize) -> Result<&[f32; STYLE_LEN]> {
        let voice = self.0.iter().find(|voice| voice.name.eq_ignore_ascii_case(name));
        let voice = voice.ok_or_else(|| Error::UnknownVoice(name.to_owned()))?;
        Ok(&voice.styles[tokens.saturating_sub(1).min(voice.styles.len() - 1)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(rows: u32, offset: u64) -> Vec<u8> {
        let mut bytes = b"KTV1".to_vec();
        [1u32, 256, 0].iter().for_each(|n| bytes.extend(n.to_le_bytes()));
        let mut name = [0; NAME];
        name[..4].copy_from_slice(b"anna");
        bytes.extend(name);
        bytes.extend(rows.to_le_bytes());
        bytes.extend([0; 4]);
        bytes.extend(offset.to_le_bytes());
        (0..2 * STYLE_LEN).for_each(|i| bytes.extend((i as f32).to_le_bytes()));
        bytes
    }

    #[test]
    fn picks_the_style_by_length() {
        let voices = Voices::parse(&file(2, 64)).unwrap();
        assert_eq!(voices.names().collect::<Vec<_>>(), ["anna"]);
        assert_eq!(voices.style("anna", 1).unwrap()[0], 0.0);
        assert_eq!(voices.style("anna", 2).unwrap()[0], 256.0);
        assert_eq!(voices.style("anna", 500).unwrap()[0], 256.0);
        assert_eq!(voices.style("Anna", 1).unwrap()[0], 0.0);
        assert!(matches!(voices.style("bob", 1), Err(Error::UnknownVoice(name)) if name == "bob"));
    }

    #[test]
    fn rejects_corrupt_files() {
        for (rows, offset) in [(3, 64), (0, 64), (u32::MAX, 64), (2, u64::MAX), (1, 1 << 40)] {
            assert!(Voices::parse(&file(rows, offset)).is_err());
        }
        let good = file(2, 64);
        (0..good.len()).for_each(|len| assert!(Voices::parse(&good[..len]).is_err()));
    }

    #[test]
    fn rejects_numbers_that_are_not_finite() {
        for number in [f32::NAN, f32::INFINITY] {
            let mut bytes = file(2, 64);
            let last = bytes.len() - 4;
            bytes[last..].copy_from_slice(&number.to_le_bytes());
            assert!(Voices::parse(&bytes).is_err());
        }
    }

    /// Each voice is copied, so many that share their styles would make a small file fill the memory.
    #[test]
    fn rejects_voices_that_share_their_styles() {
        let one = file(2, 0);
        let mut bytes = one[..HEADER].to_vec();
        bytes[4] = 3;
        for _ in 0..3 {
            bytes.extend(&one[HEADER..HEADER + RECORD - 8]);
            bytes.extend(((HEADER + 3 * RECORD) as u64).to_le_bytes());
        }
        bytes.extend(&one[HEADER + RECORD..]);
        assert!(Voices::parse(&bytes).is_err());
    }
}
