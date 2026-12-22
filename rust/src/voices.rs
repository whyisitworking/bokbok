//! Voice packs (`.ktv` files): every voice has one style vector per text length.
use crate::check;
use crate::error::{Error, Result};
use crate::model::STYLE_LEN;
use std::path::Path;

const HEADER: usize = 16;
const RECORD: usize = 48;
const NAME: usize = 32;

/// The voices of one model.
#[derive(Debug, Clone)]
pub struct Voices(Vec<Voice>);

#[derive(Debug, Clone)]
struct Voice {
    name: String,
    /// Indexed by the number of tokens minus one. Never empty.
    styles: Vec<[f32; STYLE_LEN]>,
}

impl Voices {
    /// Reads a file written by `engine/tools/convert_weights.py`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error::new(format!("cannot open {}: {e}", path.display())))?;
        Self::parse(&bytes)
    }

    fn parse(bytes: &[u8]) -> Result<Self> {
        let corrupt = || Error::new("truncated or corrupt voices file");
        let word = |at: usize| Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?) as usize);
        check!(bytes.starts_with(b"KTV1") && bytes.len() >= HEADER, "not a .ktv file");
        let count = word(4).ok_or_else(corrupt)?;
        check!(word(8) == Some(STYLE_LEN), "bad voices header");
        check!(count <= (bytes.len() - HEADER) / RECORD, "bad voices header");

        let voice = |i: usize| {
            let start = HEADER + i * RECORD;
            let name = bytes.get(start..start + NAME)?;
            let name = name.split(|&b| b == 0).next()?;
            let rows = word(start + NAME).filter(|&rows| rows > 0)?;
            let offset = u64::from_le_bytes(*bytes.get(start + NAME + 8..)?.first_chunk()?);
            let data = bytes.get(usize::try_from(offset).ok()?..)?.get(..rows.checked_mul(STYLE_LEN * 4)?)?;
            let style = |row: &[u8; STYLE_LEN * 4]| {
                let values = row.as_chunks::<4>().0;
                std::array::from_fn(|i| f32::from_le_bytes(values[i]))
            };
            let styles = data.as_chunks().0.iter().map(style).collect();
            Some(Voice { name: String::from_utf8_lossy(name).into_owned(), styles })
        };
        (0..count).map(voice).collect::<Option<_>>().map(Self).ok_or_else(corrupt)
    }

    /// All names, in the model's order; the first is its default voice.
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.0.iter().map(|voice| voice.name.as_str())
    }

    /// The style for a chunk of `tokens` tokens.
    pub fn style(&self, name: &str, tokens: usize) -> Result<&[f32; STYLE_LEN]> {
        let voice = self.0.iter().find(|voice| voice.name == name);
        let voice = voice.ok_or_else(|| Error::new(format!("no voice {name}")))?;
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
        assert!(voices.style("bob", 1).is_err());
    }

    #[test]
    fn rejects_corrupt_files() {
        for (rows, offset) in [(3, 64), (0, 64), (u32::MAX, 64), (2, u64::MAX), (1, 1 << 40)] {
            assert!(Voices::parse(&file(rows, offset)).is_err());
        }
        let good = file(2, 64);
        (0..good.len()).for_each(|len| assert!(Voices::parse(&good[..len]).is_err()));
    }
}
