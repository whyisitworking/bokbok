//! Activation tensors with zero halos, and the recycling allocator behind them.
//!
//! A [`Tensor`] holds `channels` rows of `len` time steps, one row per channel. Every row has [`PAD`] zeros on
//! both sides, so a convolution can read past either end without bounds checks or edge cases. Only the `len`
//! real elements can be written through the public API, so the halos stay zero.
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::marker::PhantomData;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Zeros on each side of every row.
pub const PAD: usize = 64;

/// Bytes per cache line; also the alignment of every block.
const LINE: usize = 64;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u16 {}
    impl Sealed for i8 {}
}

/// What a [`Tensor`] can hold: `f32`, half-precision floats as their bits (`u16`), or `i8`.
///
/// Sealed, because tensors rely on every bit pattern being a valid value.
pub trait Element: sealed::Sealed + Copy + Default + Send + Sync + 'static {}
impl Element for f32 {}
impl Element for u16 {}
impl Element for i8 {}

/// A cache-line aligned heap block, zeroed when first allocated.
struct Block {
    ptr: NonNull<u8>,
    lines: usize,
    /// The round this block was last handed out in, see [`Scratch::end_round`].
    round: u64,
}

// SAFETY: a block is uniquely owned plain memory.
unsafe impl Send for Block {}
// SAFETY: a shared block gives out no access by itself; `Tensor` ties reads to `&self` and writes to `&mut self`.
unsafe impl Sync for Block {}

impl Block {
    fn layout(lines: usize) -> Layout {
        Layout::from_size_align(lines * LINE, LINE).expect("tensor size overflows")
    }

    fn new(lines: usize) -> Self {
        let layout = Self::layout(lines);
        // A panic rather than an abort: the C API reports it, and the app lives on.
        // SAFETY: callers never ask for zero lines, so the layout has a non-zero size.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).expect("out of memory");
        Self { ptr, lines, round: 0 }
    }

    fn bytes(&self) -> usize {
        self.lines * LINE
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout, and freed only here.
        unsafe { dealloc(self.ptr.as_ptr(), Self::layout(self.lines)) }
    }
}

#[derive(Default)]
struct Heap {
    free: Vec<Block>,
    round: u64,
    live_bytes: usize,
    peak_bytes: usize,
}

/// Recycles tensor memory: once warmed up, synthesis allocates only small buffers from the system.
///
/// Cloning gives another handle to the same memory.
#[derive(Clone, Default)]
pub struct Scratch(Arc<Mutex<Heap>>);

impl Scratch {
    /// An empty heap.
    pub fn new() -> Self {
        Self::default()
    }

    fn heap(&self) -> MutexGuard<'_, Heap> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn take(&self, bytes: usize) -> Block {
        let lines = bytes.div_ceil(LINE).max(1);
        let mut heap = self.heap();
        let round = heap.round;
        // Best fit, unless even the best is wastefully large.
        let best = (0..heap.free.len())
            .filter(|&i| (lines..=2 * lines + 256).contains(&heap.free[i].lines))
            .min_by_key(|&i| heap.free[i].lines);
        let mut block = match best {
            Some(i) => heap.free.swap_remove(i),
            None => Block::new(lines),
        };
        block.round = round;
        heap.live_bytes += block.bytes();
        heap.peak_bytes = heap.peak_bytes.max(heap.live_bytes);
        block
    }

    fn give_back(&self, block: Block) {
        let mut heap = self.heap();
        heap.live_bytes -= block.bytes();
        heap.free.push(block);
    }

    /// Returns all unused memory to the system.
    pub fn trim(&self) {
        self.heap().free.clear();
    }

    /// Marks the end of one synthesis: frees the blocks it did not need, which were sized for earlier texts.
    pub fn end_round(&self) {
        let mut heap = self.heap();
        let round = heap.round;
        heap.free.retain(|block| block.round == round);
        heap.round += 1;
    }

    /// The most memory in use at once since [`Scratch::reset_peak`].
    pub fn peak_bytes(&self) -> usize {
        self.heap().peak_bytes
    }

    /// Restarts peak tracking from what is in use now.
    pub fn reset_peak(&self) {
        let mut heap = self.heap();
        heap.peak_bytes = heap.live_bytes;
    }
}

/// `channels` rows of `len` elements with zero halos. See the [module docs](self).
///
/// The contents of a new tensor are unspecified (but initialised) until written.
pub struct Tensor<T: Element = f32> {
    block: Option<Block>,
    scratch: Scratch,
    channels: usize,
    len: usize,
    stride: usize,
    _elements: PhantomData<T>,
}

impl<T: Element> Tensor<T> {
    /// A tensor whose memory comes from, and returns to, `scratch`.
    pub fn new(scratch: &Scratch, channels: usize, len: usize) -> Self {
        // Whole cache lines per row, and an odd number of them: consecutive rows then start in different
        // cache sets, where a round stride would make a convolution's input rows evict each other.
        let per_line = LINE / size_of::<T>();
        let lines = (len + 2 * PAD).div_ceil(per_line) | 1;
        let stride = lines * per_line;
        // One extra halo on each end keeps reads around the first and last row inside the block.
        let elements = channels.checked_mul(stride).and_then(|n| n.checked_add(2 * PAD));
        let bytes = elements.and_then(|n| n.checked_mul(size_of::<T>())).expect("tensor size overflows");
        let block = scratch.take(bytes);
        let mut tensor =
            Self { block: Some(block), scratch: scratch.clone(), channels, len, stride, _elements: PhantomData };
        tensor.zero_halos();
        tensor
    }

    /// A tensor with `f(channel, row)` applied to every row.
    pub fn from_rows(scratch: &Scratch, channels: usize, len: usize, mut f: impl FnMut(usize, &mut [T])) -> Self {
        let mut tensor = Self::new(scratch, channels, len);
        for c in 0..channels {
            f(c, tensor.row_mut(c));
        }
        tensor
    }

    fn zero_halos(&mut self) {
        let (channels, len, stride) = (self.channels, self.len, self.stride);
        let all = self.storage_mut();
        for row in all[..channels * stride].chunks_exact_mut(stride) {
            row[..PAD].fill(T::default());
            row[PAD + len..].fill(T::default());
        }
        all[channels * stride..].fill(T::default());
    }

    fn base(&self) -> *mut T {
        self.block.as_ref().map_or(NonNull::dangling(), |b| b.ptr.cast()).as_ptr()
    }

    fn storage_len(&self) -> usize {
        self.channels * self.stride + 2 * PAD
    }

    /// Everything, halos included.
    pub(crate) fn storage_mut(&mut self) -> &mut [T] {
        // SAFETY: the block holds `storage_len` elements, zero-initialised at allocation, borrowed through
        // `&mut self`; any bit pattern left by an earlier use is a valid `Element`.
        unsafe { std::slice::from_raw_parts_mut(self.base(), self.storage_len()) }
    }

    /// Everything, halos included.
    pub(crate) fn storage(&self) -> &[T] {
        // SAFETY: as in `storage_mut`, borrowed through `&self`.
        unsafe { std::slice::from_raw_parts(self.base(), self.storage_len()) }
    }

    /// Number of rows.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Elements per row.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Distance between the starts of consecutive rows, in elements.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Pointer to time step `t` of the first row, where `t` may lie in the halo. Valid for reads anywhere in the
    /// tensor's storage.
    pub(crate) fn element_ptr(&self, t: isize) -> *const T {
        assert!(-(PAD as isize) <= t && t <= (self.stride) as isize);
        self.base().wrapping_offset(PAD as isize + t)
    }

    /// Row `c`, without its halos.
    pub fn row(&self, c: usize) -> &[T] {
        &self.padded_row(c)[PAD..PAD + self.len]
    }

    /// Row `c` with [`PAD`] zeros in front, and at least as many behind.
    pub fn padded_row(&self, c: usize) -> &[T] {
        assert!(c < self.channels, "row {c} of {}", self.channels);
        &self.storage()[c * self.stride..(c + 1) * self.stride + PAD]
    }

    /// Row `c`, without its halos.
    pub fn row_mut(&mut self, c: usize) -> &mut [T] {
        assert!(c < self.channels, "row {c} of {}", self.channels);
        let start = c * self.stride + PAD;
        let len = self.len;
        &mut self.storage_mut()[start..start + len]
    }

    /// All rows in order.
    pub fn rows(&self) -> impl Iterator<Item = &[T]> {
        (0..self.channels).map(|c| self.row(c))
    }

    /// All rows in order.
    pub fn rows_mut(&mut self) -> impl Iterator<Item = &mut [T]> {
        let (len, stride, channels) = (self.len, self.stride, self.channels);
        self.storage_mut()[..channels * stride].chunks_exact_mut(stride).map(move |row| &mut row[PAD..PAD + len])
    }

    /// A few consecutive rows.
    pub(crate) fn row_range(&self, rows: Range<usize>) -> Rows<'_, T> {
        Rows {
            rows: &self.storage()[rows.start * self.stride..rows.end * self.stride],
            len: self.len,
            stride: self.stride,
        }
    }

    /// The rows in groups of `size` (the last group may be smaller), for tasks that each own a few.
    pub fn row_groups_mut(&mut self, size: usize) -> impl Iterator<Item = RowsMut<'_, T>> {
        let (len, stride, channels) = (self.len, self.stride, self.channels);
        self.storage_mut()[..channels * stride].chunks_mut(size * stride).map(move |rows| RowsMut { rows, len, stride })
    }

    /// The tensor cut along time into pieces of `size` steps (the last may be shorter), each with all rows.
    pub fn column_groups_mut(&mut self, size: usize) -> impl Iterator<Item = ColumnsMut<'_, T>> {
        let tensor = self.shared();
        (0..tensor.len)
            .step_by(size)
            .map(move |start| ColumnsMut { tensor, steps: start..tensor.len.min(start + size) })
    }

    /// Copies all rows of `source` to the rows from `first` on.
    pub fn copy_rows(&mut self, first: usize, source: &Self) {
        for (c, row) in source.rows().enumerate() {
            self.row_mut(first + c).copy_from_slice(row);
        }
    }

    /// A view that parallel tasks can share to write disjoint parts of the tensor.
    pub fn shared(&mut self) -> SharedTensor<'_, T> {
        SharedTensor {
            origin: self.base().wrapping_add(PAD),
            channels: self.channels,
            len: self.len,
            stride: self.stride,
            _tensor: PhantomData,
        }
    }
}

impl<T: Element> Drop for Tensor<T> {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            self.scratch.give_back(block);
        }
    }
}

/// Shared access to a few consecutive rows of a [`Tensor`].
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a, T: Element = f32> {
    rows: &'a [T],
    len: usize,
    stride: usize,
}

impl<'a, T: Element> Rows<'a, T> {
    /// Number of rows.
    pub fn count(self) -> usize {
        self.rows.len() / self.stride
    }

    /// Elements per row.
    pub fn len(self) -> usize {
        self.len
    }

    /// Distance between the starts of consecutive rows, in elements.
    pub fn stride(self) -> usize {
        self.stride
    }

    /// Row `i` from its first element on, with at least [`PAD`] zeros behind it.
    pub fn padded_row(self, i: usize) -> &'a [T] {
        &self.rows[i * self.stride..][PAD..self.stride]
    }

    /// Everything from the first element of the first row to the end of the last row's halo.
    pub fn storage(self) -> &'a [T] {
        &self.rows[PAD..]
    }
}

/// Exclusive access to a few consecutive rows of a [`Tensor`].
pub struct RowsMut<'a, T: Element = f32> {
    rows: &'a mut [T],
    len: usize,
    stride: usize,
}

impl<T: Element> RowsMut<'_, T> {
    /// The same rows, for reading.
    pub(crate) fn as_rows(&self) -> Rows<'_, T> {
        Rows { rows: self.rows, len: self.len, stride: self.stride }
    }

    /// The rows in order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut [T]> {
        let len = self.len;
        self.rows.chunks_exact_mut(self.stride).map(move |row| &mut row[PAD..PAD + len])
    }
}

/// Exclusive access to a range of time steps in all rows of a [`Tensor`].
pub struct ColumnsMut<'a, T: Element = f32> {
    /// Used only within `steps`, which no other piece of the same tensor shares.
    tensor: SharedTensor<'a, T>,
    steps: Range<usize>,
}

impl<T: Element> ColumnsMut<'_, T> {
    /// These steps of every row in order.
    pub fn rows_mut(&mut self) -> impl Iterator<Item = &mut [T]> {
        let (tensor, steps) = (self.tensor, self.steps.clone());
        // SAFETY: `steps` belongs to this piece alone, and the slices are of different rows and borrow `self`.
        (0..tensor.channels).map(move |c| unsafe { &mut *std::ptr::from_mut(tensor.slice_mut(c, steps.clone())) })
    }
}

/// Exclusive access to a tensor, split by hand between parallel tasks.
#[derive(Clone, Copy)]
pub struct SharedTensor<'a, T: Element = f32> {
    origin: *mut T,
    channels: usize,
    len: usize,
    stride: usize,
    _tensor: PhantomData<&'a mut T>,
}

// SAFETY: the view only hands out memory through `slice_mut`, whose contract rules out overlapping access.
unsafe impl<T: Element> Send for SharedTensor<'_, T> {}
// SAFETY: as above.
unsafe impl<T: Element> Sync for SharedTensor<'_, T> {}

impl<T: Element> SharedTensor<'_, T> {
    /// Number of rows.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Elements per row.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Elements `range` of row `c`.
    ///
    /// # Safety
    /// No other slice obtained from this tensor may overlap this one while it is alive.
    #[inline]
    #[expect(clippy::mut_from_ref, reason = "splitting one exclusive borrow is this type's purpose")]
    pub unsafe fn slice_mut(&self, c: usize, range: Range<usize>) -> &mut [T] {
        assert!(c < self.channels && range.start <= range.end && range.end <= self.len);
        // SAFETY: in bounds by the assertion; exclusive by this function's contract.
        unsafe { std::slice::from_raw_parts_mut(self.origin.add(c * self.stride + range.start), range.len()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halos_are_zero_even_in_recycled_memory() {
        let scratch = Scratch::new();
        let mut dirty = Tensor::<f32>::new(&scratch, 4, 1000);
        dirty.rows_mut().for_each(|row| row.fill(7.0));
        drop(dirty);
        let tensor = Tensor::<f32>::new(&scratch, 5, 700);
        for c in 0..5 {
            let row = tensor.padded_row(c);
            assert!(row[..PAD].iter().chain(&row[PAD + 700..][..PAD]).all(|&v| v == 0.0));
        }
    }

    #[test]
    fn memory_is_reused_and_released() {
        let scratch = Scratch::new();
        let first = Tensor::<f32>::new(&scratch, 8, 100);
        let address = first.row(0).as_ptr();
        drop(first);
        assert_eq!(Tensor::<f32>::new(&scratch, 8, 100).row(0).as_ptr(), address);
        scratch.end_round();
        scratch.end_round();
        assert!(scratch.heap().free.is_empty());
        assert_eq!(scratch.heap().live_bytes, 0);
    }

    #[test]
    fn empty_tensors_are_fine() {
        let scratch = Scratch::new();
        assert_eq!(Tensor::<f32>::new(&scratch, 0, 10).rows().count(), 0);
        assert_eq!(Tensor::<u16>::new(&scratch, 3, 0).row(2), &[] as &[u16]);
    }
}
