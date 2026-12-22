//! String tables of the front end's data file (`.ktf`, written by `engine/tools/convert_frontend.py`),
//! read in place from the mapping.
//!
//! A "STB1" blob is `"STB1"`, the entry count `n`, `n + 1` key offsets, `n + 1` value offsets (all `u32`
//! little endian), then the key bytes and the value bytes. Keys are sorted bytewise.
use crate::check;
use crate::error::Result;
use crate::weights::{View, Weights};
use std::ops::Range;

/// A sorted map from byte strings to byte strings inside the mapped data file.
pub struct StrTable {
    blob: View<u8>,
    len: usize,
    keys: Column,
    values: Column,
}

/// Where one column of a table lies in its blob.
#[derive(Clone, Copy)]
struct Column {
    offsets: usize,
    bytes: usize,
}

fn read_u32(blob: &[u8], at: usize) -> Option<usize> {
    let bytes = blob.get(at..)?.first_chunk()?;
    usize::try_from(u32::from_le_bytes(*bytes)).ok()
}

impl Column {
    fn range(self, blob: &[u8], row: usize) -> Option<Range<usize>> {
        let at = self.offsets + 4 * row;
        Some(self.bytes + read_u32(blob, at)?..self.bytes + read_u32(blob, at + 4)?)
    }

    fn get(self, blob: &[u8], row: usize) -> &[u8] {
        // every row was checked by `StrTable::open`
        self.range(blob, row).and_then(|range| blob.get(range)).unwrap_or_default()
    }
}

impl StrTable {
    /// Opens the table stored as record `name`, checking that every entry lies inside it.
    ///
    /// That the keys are in order is not checked, because comparing them all would double the time to load the front
    /// end. In a damaged file with shuffled keys some words would not be found.
    pub fn open(weights: &Weights, name: &str) -> Result<Self> {
        let blob = weights.raw(name)?;
        check!(blob.starts_with(b"STB1"), "bad string table {name}");
        let len = read_u32(&blob, 4).unwrap_or(usize::MAX);
        check!(len < blob.len() / 8, "truncated string table {name}");
        let keys = Column { offsets: 8, bytes: 8 + 8 * (len + 1) };
        let value_offsets = keys.offsets + 4 * (len + 1);
        let key_bytes = read_u32(&blob, value_offsets - 4).unwrap_or(usize::MAX);
        check!(key_bytes <= blob.len(), "truncated string table {name}");
        let values = Column { offsets: value_offsets, bytes: keys.bytes + key_bytes };
        let is_valid = |column: Column| {
            (0..len).all(|row| column.range(&blob, row).is_some_and(|r| r.start <= r.end && r.end <= blob.len()))
        };
        check!(is_valid(keys) && is_valid(values), "bad string table offsets in {name}");
        Ok(StrTable { blob, len, keys, values })
    }

    /// The value stored under `key`.
    pub fn get(&self, key: impl AsRef<[u8]>) -> Option<&[u8]> {
        let (blob, key) = (&*self.blob, key.as_ref());
        let (mut low, mut high) = (0, self.len);
        while low < high {
            let mid = (low + high) / 2;
            match self.keys.get(blob, mid).cmp(key) {
                std::cmp::Ordering::Less => low = mid + 1,
                std::cmp::Ordering::Equal => return Some(self.values.get(blob, mid)),
                std::cmp::Ordering::Greater => high = mid,
            }
        }
        None
    }

    /// Whether `key` is in the table.
    pub fn contains(&self, key: impl AsRef<[u8]>) -> bool {
        self.get(key).is_some()
    }

    /// All `(key, value)` pairs in key order.
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &[u8])> {
        let blob = &*self.blob;
        (0..self.len).map(move |row| (self.keys.get(blob, row), self.values.get(blob, row)))
    }
}

/// Text from the data file. The file is valid UTF-8; damage shows up as U+FFFD instead of an error.
pub fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_in_order_and_can_be_found() {
        let Some(weights) = crate::fe::test_data() else { return };
        for name in ["lex.gold", "lex.silver", "lex.cmu", "spacy.rules", "spacy.norm", "spacy.symbols", "vocab"] {
            let table = StrTable::open(&weights, name).unwrap();
            assert!(table.iter().is_sorted_by(|(key, _), (next, _)| key < next), "{name}");
            assert!(table.iter().all(|(key, value)| table.get(key) == Some(value)), "{name}");
            assert_eq!(table.get("no such key"), None);
        }
    }
}
