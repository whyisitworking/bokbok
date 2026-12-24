//! Data files: the model's weights (`.ktw`) and the front end's tables (`.ktf`).
//!
//! Both are KTW1 containers of named records, written by `engine/tools/convert_weights.py` and
//! `convert_frontend.py`. They are mapped into memory rather than read: opening one takes well under a
//! millisecond, and the system can drop and reload pages as it sees fit.
//!
//! **A file must not be modified or truncated while it is open.** Its contents would change under running code, or
//! reading them would crash the process. To update one, write a new file and rename it over the old one: whoever
//! has the old one open keeps it.
//!
//! ```text
//! "KTW1" u32 version, u32 records, u32 unused, then for each record 128 bytes:
//! name[80] u32 kind, u32 dimensions, u32 shape[4], u64 offset, u64 bytes, u64 unused
//! ```
use crate::check;
use crate::error::{Error, Result};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::ops::Deref;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::Arc;

const HEADER: usize = 16;
const RECORD: usize = 128;
const NAME: usize = 80;

/// Records start at multiples of this, which is enough for every element type.
const ALIGNMENT: usize = 64;

/// What a record holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `f32` values in row-major order.
    Floats,
    /// `f32` values interleaved by eight output channels, see [`Weights::packed`].
    PackedFloats,
    Integers,
    Bytes,
}

/// A named record, known to lie inside the file.
#[derive(Debug, Clone)]
struct Record {
    kind: Kind,
    shape: Vec<usize>,
    offset: usize,
    bytes: usize,
}

/// An open data file.
pub struct Weights {
    file: Arc<Mapping>,
    records: HashMap<String, Record>,
}

impl Weights {
    /// Maps a file and checks its table of contents. The file must not change while it is open, see the
    /// [module docs](self).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Mapping::open(path).and_then(Self::parse).map_err(|e| e.in_file(path))
    }

    fn parse(file: Mapping) -> Result<Self> {
        let bytes = file.bytes();
        check!(bytes.len() >= HEADER && bytes.starts_with(b"KTW1"), "not a KTW1 file");
        check!(u32_at(bytes, 4) == 1, "unsupported KTW1 version");
        let count = u32_at(bytes, 8);
        check!(count <= (bytes.len() - HEADER) / RECORD, "truncated table of contents");
        let table = bytes[HEADER..].as_chunks::<RECORD>().0;
        let records = table[..count].iter().map(|entry| Record::parse(entry, bytes.len())).collect::<Result<_>>()?;
        Ok(Self { file: Arc::new(file), records })
    }

    /// Whether there is a record of this name.
    pub fn has(&self, name: &str) -> bool {
        self.records.contains_key(name)
    }

    /// The shape of a record.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.records.get(name).map(|record| &*record.shape).ok_or_else(|| Error::new(format!("missing record {name}")))
    }

    /// Exactly `count` values.
    pub fn f32(&self, name: &str, count: usize) -> Result<View<f32>> {
        let values = self.view(name, Kind::Floats)?;
        check!(values.len() == count, "{name} has {} values, not {count}", values.len());
        Ok(values)
    }

    /// Convolution weights packed for the micro-kernels, with their shape `[out, in, taps]`.
    ///
    /// The values are ordered `[out / 8][tap][in][8]`: eight output channels side by side, padded with zeros.
    pub fn packed(&self, name: &str) -> Result<(View<f32>, [usize; 3])> {
        let values = self.view(name, Kind::PackedFloats)?;
        let shape = self.shape(name)?;
        let &[outputs, inputs, taps] = shape else {
            return Err(Error::new(format!("{name} is not a convolution")));
        };
        let expected = outputs.checked_next_multiple_of(8).and_then(|n| n.checked_mul(inputs)?.checked_mul(taps));
        check!(expected == Some(values.len()), "{name} does not match its shape {shape:?}");
        Ok((values, [outputs, inputs, taps]))
    }

    /// Integers.
    pub fn i32(&self, name: &str) -> Result<View<i32>> {
        self.view(name, Kind::Integers)
    }

    /// Bytes, for the reader to interpret.
    pub fn raw(&self, name: &str) -> Result<View<u8>> {
        self.view(name, Kind::Bytes)
    }

    fn view<T: Pod>(&self, name: &str, kind: Kind) -> Result<View<T>> {
        let record = self.records.get(name).ok_or_else(|| Error::new(format!("missing record {name}")))?;
        check!(record.kind == kind, "{name} holds {:?}, not {kind:?}", record.kind);
        let start = self.file.bytes()[record.offset..][..record.bytes].as_ptr();
        Ok(View { data: start.cast(), len: record.bytes / size_of::<T>(), _file: Arc::clone(&self.file) })
    }
}

impl Record {
    fn parse(entry: &[u8; RECORD], file_len: usize) -> Result<(String, Self)> {
        let name = entry[..NAME].split(|&byte| byte == 0).next().unwrap_or_default();
        let name = String::from_utf8_lossy(name).into_owned();
        let kind = match u32_at(entry, NAME) {
            0 => Kind::Floats,
            1 => Kind::PackedFloats,
            2 => Kind::Integers,
            3 => Kind::Bytes,
            other => return Err(Error::new(format!("record {name} has unknown kind {other}"))),
        };
        let dimensions = u32_at(entry, NAME + 4);
        check!(dimensions <= 4, "record {name} has {dimensions} dimensions");
        let shape = (0..dimensions).map(|d| u32_at(entry, NAME + 8 + 4 * d)).collect();
        let [offset, bytes] = [NAME + 24, NAME + 32].map(|at| usize::try_from(u64_at(entry, at)).unwrap_or(usize::MAX));
        check!(
            offset % ALIGNMENT == 0 && offset <= file_len && bytes <= file_len - offset,
            "record {name} leaves the file"
        );
        Ok((name, Self { kind, shape, offset, bytes }))
    }
}

fn u32_at(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(std::array::from_fn(|i| bytes[at + i])) as usize
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

/// Values in a mapped file, which stays mapped for as long as any view of it exists.
pub struct View<T: Pod> {
    data: *const T,
    len: usize,
    _file: Arc<Mapping>,
}

/// Plain numbers: any bytes are a valid value. Sealed, since views rely on it.
pub trait Pod: sealed::Sealed + Copy + Send + Sync + 'static {}
impl Pod for f32 {}
impl Pod for i32 {}
impl Pod for u8 {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for i32 {}
    impl Sealed for u8 {}
}

// SAFETY: a view only reads, and the module requires that nobody modifies an open file.
unsafe impl<T: Pod> Send for View<T> {}
// SAFETY: as above.
unsafe impl<T: Pod> Sync for View<T> {}

impl<T: Pod> Clone for View<T> {
    fn clone(&self) -> Self {
        Self { data: self.data, len: self.len, _file: Arc::clone(&self._file) }
    }
}

impl<T: Pod> Deref for View<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: `Weights::view` took the range from inside the mapping, which `_file` keeps alive; records are
        // aligned for every `Pod`, and any bytes are valid values.
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }
}

/// A whole file mapped read-only.
struct Mapping {
    start: *const u8,
    len: usize,
}

// SAFETY: this process never writes to the mapping, and the module requires that nobody modifies an open file.
unsafe impl Send for Mapping {}
// SAFETY: as above.
unsafe impl Sync for Mapping {}

/// The address `mmap` returns when it fails.
pub(crate) const MAP_FAILED: usize = usize::MAX;

extern "C" {
    pub(crate) fn mmap(
        at: *mut c_void,
        len: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: isize,
    ) -> *mut c_void;
    pub(crate) fn munmap(at: *mut c_void, len: usize) -> c_int;
}

impl Mapping {
    fn open(path: &Path) -> Result<Self> {
        // The same on Linux, Android, macOS and iOS.
        const PROT_READ: c_int = 1;
        const MAP_PRIVATE: c_int = 2;

        let failed = |source| Error::File { path: path.to_owned(), source };
        let file = File::open(path).map_err(failed)?;
        let len = file.metadata().map_err(failed)?.len() as usize;
        check!(len > 0, "the file is empty");
        // SAFETY: asks for a new mapping of an open file; the mapping does not need the file to stay open.
        let start = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if start.addr() == MAP_FAILED {
            return Err(failed(std::io::Error::last_os_error()));
        }
        Ok(Self { start: start.cast(), len })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping has this length, lives until `drop`, and does not change, as the module requires.
        unsafe { std::slice::from_raw_parts(self.start, self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmaps what `open` mapped; every view holds an `Arc` of this, so none is left.
        unsafe { munmap(self.start.cast_mut().cast(), self.len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file with one record of two floats, `mutate`d before it is written.
    fn open(test: &str, mutate: impl FnOnce(&mut Vec<u8>)) -> Result<Weights> {
        let mut file = b"KTW1".to_vec();
        [1u32, 1, 0].iter().for_each(|n| file.extend(n.to_le_bytes()));
        file.resize(HEADER + NAME, 0);
        file[HEADER..HEADER + 4].copy_from_slice(b"pair");
        [0u32, 1, 2, 1, 1, 1].iter().for_each(|n| file.extend(n.to_le_bytes()));
        [192u64, 8, 0].iter().for_each(|n| file.extend(n.to_le_bytes()));
        file.resize(192, 0);
        [1.5f32, -2.0].iter().for_each(|x| file.extend(x.to_le_bytes()));
        mutate(&mut file);
        let path = std::env::temp_dir().join(format!("bokbok-weights-{}-{test}", std::process::id()));
        std::fs::write(&path, file).unwrap();
        let weights = Weights::open(&path);
        std::fs::remove_file(path).unwrap();
        weights
    }

    #[test]
    fn views_outlive_the_file_handle() {
        let weights = open("good", |_| ()).unwrap();
        let view = weights.f32("pair", 2).unwrap();
        drop(weights);
        assert_eq!(*view, [1.5, -2.0]);
    }

    #[test]
    fn wrong_requests_are_errors() {
        let weights = open("requests", |_| ()).unwrap();
        assert!(weights.f32("pair", 3).is_err());
        assert!(weights.f32("other", 2).is_err());
        assert!(weights.raw("pair").is_err());
        assert!(weights.packed("pair").is_err());
    }

    #[test]
    fn corrupt_files_are_errors() {
        assert!(open("magic", |file| file[0] = 0).is_err());
        assert!(open("version", |file| file[4] = 9).is_err());
        assert!(open("count", |file| file[11] = 0xff).is_err());
        assert!(open("kind", |file| file[HEADER + NAME] = 7).is_err());
        assert!(open("offset", |file| file[HEADER + NAME + 31] = 0xff).is_err());
        assert!(open("size", |file| file[HEADER + NAME + 32] = 9).is_err());
        assert!(open("short", |file| file.truncate(100)).is_err());
        assert!(matches!(open("empty", Vec::clear), Err(Error::InvalidFile { .. })));
    }
}
