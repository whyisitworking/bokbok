//! Data files: the model's weights (`.ktw`) and the front end's tables (`.ktf`).
//!
//! Both are KTW1 containers of named records, written by `reference/convert_weights.py` and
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
#[cfg(feature = "chatterbox")]
use std::sync::atomic::{AtomicUsize, Ordering};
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
    /// Half-precision numbers in the order of `PackedFloats`.
    PackedHalves,
    /// Half-precision numbers in row-major order.
    Halves,
    /// See [`Weights::int8`].
    Int8,
}

/// An int8 matrix. Every output has a scale for each 64 inputs: a weight is `packed * scale`.
pub struct Int8Data {
    /// `[out / 8][in / 8][8 outputs][8 inputs]`, padded with zeros to whole blocks of 8 outputs and 64 inputs.
    pub packed: View<i8>,
    /// `[out / 8][in / 64][8 outputs]`
    pub scales: View<f32>,
}

/// Values in a packed convolution, if they can be counted.
fn packed_len([outputs, inputs, taps]: [usize; 3]) -> Option<usize> {
    outputs.checked_next_multiple_of(8)?.checked_mul(inputs)?.checked_mul(taps)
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

    /// The names of all records, in no order.
    #[cfg(feature = "chatterbox")]
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.records.keys().map(String::as_str)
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
        let shape = [outputs, inputs, taps];
        check!(packed_len(shape) == Some(values.len()), "{name} does not match its shape {shape:?}");
        Ok((values, shape))
    }

    /// Exactly `count` half-precision numbers.
    pub fn halves(&self, name: &str, count: usize) -> Result<View<u16>> {
        let values = self.view(name, Kind::Halves)?;
        check!(values.len() == count, "{name} has {} values, not {count}", values.len());
        Ok(values)
    }

    /// Half-precision weights of this shape, `[out, in, taps]`, in the order of [`packed`](Self::packed).
    pub fn packed_halves(&self, name: &str, shape: [usize; 3]) -> Result<View<u16>> {
        let values = self.view(name, Kind::PackedHalves)?;
        check!(self.shape(name)? == shape, "{name} has the shape {:?}, not {shape:?}", self.shape(name)?);
        check!(packed_len(shape) == Some(values.len()), "{name} does not match its shape {shape:?}");
        Ok(values)
    }

    /// Whether this record holds packed half-precision weights.
    #[cfg(feature = "chatterbox")]
    pub fn is_packed_halves(&self, name: &str) -> bool {
        self.records.get(name).is_some_and(|record| record.kind == Kind::PackedHalves)
    }

    /// Whether this record is an int8 matrix.
    #[cfg(feature = "chatterbox")]
    pub fn is_int8(&self, name: &str) -> bool {
        self.records.get(name).is_some_and(|record| record.kind == Kind::Int8)
    }

    /// An int8 matrix of this shape, `[out, in]`.
    pub fn int8(&self, name: &str, shape: [usize; 2]) -> Result<Int8Data> {
        let bytes = self.view::<i8>(name, Kind::Int8)?;
        check!(self.shape(name)? == shape, "{name} has the shape {:?}, not {shape:?}", self.shape(name)?);
        let [outputs, inputs] = [(shape[0], 8), (shape[1], 64)].map(|(n, unit)| n.checked_next_multiple_of(unit));
        let weights = outputs.zip(inputs).and_then(|(outputs, inputs)| outputs.checked_mul(inputs));
        let expected = weights.and_then(|n| n.checked_add(n / 16));
        check!(expected == Some(bytes.len()), "{name} does not match its shape {shape:?}");
        let weights = weights.unwrap_or_default();
        // SAFETY: the scales are the rest of the record behind `weights` bytes, a multiple of 512, and with it aligned.
        let scales = unsafe { bytes.data.add(weights) }.cast();
        Ok(Int8Data {
            scales: View { data: scales, len: weights / 64, _file: Arc::clone(&self.file) },
            packed: View { len: weights, ..bytes },
        })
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
            4 => Kind::PackedHalves,
            5 => Kind::Halves,
            6 => Kind::Int8,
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

/// The contents of a record to be written, with one dimension.
#[cfg(feature = "chatterbox")]
#[derive(Clone, Copy)]
pub enum Values<'a> {
    /// Single precision
    Floats(&'a [f32]),
    /// Whole numbers
    Integers(&'a [i32]),
    /// Anything else
    Bytes(&'a [u8]),
}

/// Writes a file with these records under another name first, so that nobody ever sees half of it.
#[cfg(feature = "chatterbox")]
pub fn write(path: &Path, records: &[(String, Values)]) -> Result<()> {
    let table = HEADER + records.len() * RECORD;
    let mut file = b"KTW1".to_vec();
    [1, records.len() as u32, 0].iter().for_each(|n| file.extend(n.to_le_bytes()));
    let mut data = Vec::new();
    let start = table.next_multiple_of(ALIGNMENT);
    for (name, values) in records {
        check!(name.len() < NAME, "the name {name} is too long");
        data.resize(data.len().next_multiple_of(ALIGNMENT), 0);
        let begin = data.len();
        let (kind, count) = match values {
            Values::Floats(values) => {
                data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
                (0u32, values.len())
            }
            Values::Integers(values) => {
                data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
                (2, values.len())
            }
            Values::Bytes(values) => {
                data.extend(*values);
                (3, values.len())
            }
        };
        let entry = file.len();
        file.extend(name.as_bytes());
        file.resize(entry + NAME, 0);
        [kind, 1, count as u32, 1, 1, 1].iter().for_each(|n| file.extend(n.to_le_bytes()));
        [start + begin, data.len() - begin, 0].iter().for_each(|&n| file.extend((n as u64).to_le_bytes()));
    }
    file.resize(start, 0);
    file.extend(data);
    // Others may write the same file now.
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let mut unfinished = path.as_os_str().to_owned();
    unfinished.push(format!(".{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
    let written = std::fs::write(&unfinished, file).and_then(|()| std::fs::rename(&unfinished, path));
    written.map_err(|source| {
        // Nothing of it is of use, and there may be nothing.
        let _ = std::fs::remove_file(&unfinished);
        Error::File { path: path.to_owned(), source }
    })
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
impl Pod for i8 {}
impl Pod for u16 {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for i32 {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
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

    /// A file with one record named `x`.
    fn open_record(test: &str, kind: u32, shape: &[u32], bytes: &[u8]) -> Result<Weights> {
        open(&format!("record-{test}"), |file| {
            file.truncate(192);
            file[HEADER..HEADER + 4].copy_from_slice(b"x\0\0\0");
            let fields = [kind, shape.len() as u32].into_iter().chain(shape.iter().copied());
            for (field, at) in fields.zip((HEADER + NAME..).step_by(4)) {
                file[at..at + 4].copy_from_slice(&field.to_le_bytes());
            }
            file[HEADER + NAME + 32..HEADER + NAME + 40].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
            file.extend(bytes);
        })
    }

    #[cfg(feature = "chatterbox")]
    #[test]
    fn two_can_write_the_same_file_at_once() {
        let path = std::env::temp_dir().join(format!("bokbok-weights-{}-at-once", std::process::id()));
        let values = vec![1.5f32; 100_000];
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        write(&path, &[("x".to_owned(), Values::Floats(&values))]).unwrap();
                        assert_eq!(Weights::open(&path).unwrap().f32("x", values.len()).unwrap()[99_999], 1.5);
                    }
                });
            }
        });
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn reads_every_new_kind() {
        let halves = [0x3c00u16, 0xc000, 1, 2].map(u16::to_le_bytes).concat();
        let plain = open_record("plain", 5, &[2, 2], &halves).unwrap();
        assert_eq!(*plain.halves("x", 4).unwrap(), [0x3c00, 0xc000, 1, 2]);

        // 3 outputs become 8
        let halves: Vec<u8> = (0..8 * 2 * 5).flat_map(|i: u16| i.to_le_bytes()).collect();
        let packed = open_record("packed", 4, &[3, 2, 5], &halves).unwrap();
        assert!(packed.packed_halves("x", [3, 2, 5]).unwrap().iter().copied().eq(0..80));

        // 3 outputs become 8 and 65 inputs 128, with two scales for every output
        let mut bytes: Vec<u8> = (0..8 * 128).map(|i| i as u8).collect();
        bytes.extend((0..16).flat_map(|i| (i as f32).to_le_bytes()));
        let int8 = open_record("int8", 6, &[3, 65], &bytes).unwrap().int8("x", [3, 65]).unwrap();
        assert!(int8.packed.iter().copied().eq((0..8 * 128).map(|i| i as i8)));
        assert!(int8.scales.iter().copied().eq((0..16).map(|i| i as f32)));
    }

    #[test]
    fn new_kinds_are_checked() {
        #[track_caller]
        fn refused<T>(result: Result<T>) {
            let error = result.err().expect("no error").to_string();
            assert!(error.contains('x'), "{error}");
        }
        let int8 = open_record("a", 6, &[3, 64], &[0; 8 * 64 + 32]).unwrap();
        assert!(int8.int8("x", [3, 64]).is_ok());
        refused(int8.int8("x", [3, 65]));
        refused(int8.int8("x", [4, 64]));
        refused(int8.halves("x", 272));
        refused(open_record("b", 6, &[3, 64], &[0; 8 * 64 + 28]).unwrap().int8("x", [3, 64]));
        refused(open_record("c", 6, &[u32::MAX, u32::MAX], &[0; 64]).unwrap().int8("x", [u32::MAX as usize; 2]));
        let packed = open_record("d", 4, &[3, 2, 5], &[0; 160]).unwrap();
        refused(packed.packed_halves("x", [3, 2, 4]));
        refused(packed.packed("x"));
        refused(open_record("e", 4, &[3, 2, 5], &[0; 158]).unwrap().packed_halves("x", [3, 2, 5]));
        refused(open_record("f", 5, &[4], &[0; 8]).unwrap().halves("x", 3));
        let cut = open("cut", |file| {
            file[HEADER + NAME] = 5;
            file.truncate(196);
        });
        let error = cut.err().unwrap().to_string();
        assert!(error.contains("pair") && error.contains("bokbok-weights"), "{error}");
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
