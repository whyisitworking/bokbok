//! Activation tensors with zero halos, and the recycling allocator behind them.
//!
//! A [`Tensor`] holds `channels` rows of `len` time steps, one row per channel. Every row has [`PAD`] zeros on
//! both sides, so a convolution can read past either end without bounds checks or edge cases. Only the `len`
//! real elements can be written through the public API, so the halos stay zero.
use crate::weights::{mmap, munmap, MAP_FAILED};
use std::ffi::c_int;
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

/// Lines per slab, 512 MB: enough for the longest piece of [`BokbokTts`](crate::BokbokTts) with any model. Two slabs
/// cost more than one, because a tensor cannot reach from one into the next.
const SLAB: usize = (512 << 20) / LINE;

/// Memory lent to one tensor: whole cache lines of a [`Slab`].
struct Block {
    ptr: NonNull<u8>,
    lines: usize,
}

// SAFETY: a block is uniquely owned plain memory.
unsafe impl Send for Block {}
// SAFETY: a shared block gives out no access by itself; `Tensor` ties reads to `&self` and writes to `&mut self`.
unsafe impl Sync for Block {}

impl Block {
    fn bytes(&self) -> usize {
        self.lines * LINE
    }
}

/// A large range of zeroed memory that blocks are cut from, lowest address first.
///
/// It comes straight from the system, which only provides its pages once they are written. Filling it from the
/// bottom therefore keeps its cost near the most memory in use at once, however large the range is.
/// (`std::alloc` would write all of it, to zero it.)
struct Slab {
    ptr: NonNull<u8>,
    lines: usize,
    /// The gaps between blocks, in lines: sorted, not empty, and never adjacent.
    free: Vec<Range<usize>>,
    /// The end of the highest block of this round, see [`Scratch::end_round`].
    used: usize,
    /// The end of the highest block ever: what the slab costs.
    touched: usize,
}

// SAFETY: a slab is uniquely owned plain memory; the blocks cut from it do not overlap.
unsafe impl Send for Slab {}

impl Slab {
    /// `None` if the system refuses.
    fn new(lines: usize) -> Option<Self> {
        const PROT_READ_WRITE: c_int = 1 | 2;
        const MAP_PRIVATE: c_int = 2;
        const MAP_ANONYMOUS: c_int = if cfg!(target_vendor = "apple") { 0x1000 } else { 0x20 };

        let bytes = lines.checked_mul(LINE).expect("tensor size overflows");
        // SAFETY: asks for new memory, which starts at a page and so at a cache line.
        let ptr = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_READ_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
        if ptr.addr() == MAP_FAILED {
            return None;
        }
        let ptr = NonNull::new(ptr.cast())?;
        Some(Self { ptr, lines, free: std::iter::once(0..lines).collect(), used: 0, touched: 0 })
    }

    /// Cuts a block from the lowest gap that is large enough.
    fn take(&mut self, lines: usize) -> Option<Block> {
        let i = self.free.iter().position(|gap| gap.len() >= lines)?;
        let gap = &mut self.free[i];
        let start = gap.start;
        gap.start += lines;
        if gap.start == gap.end {
            self.free.remove(i);
        }
        self.used = self.used.max(start + lines);
        self.touched = self.touched.max(self.used);
        // SAFETY: the gap held `lines` lines from `start` on, all inside the slab.
        Some(Block { ptr: unsafe { self.ptr.add(start * LINE) }, lines })
    }

    /// Takes back a block of this slab, and joins it with the gaps around it.
    fn give_back(&mut self, block: Block) {
        let start = (block.ptr.addr().get() - self.ptr.addr().get()) / LINE;
        let mut gap = start..start + block.lines;
        let mut i = self.free.partition_point(|other| other.start < start);
        if self.free.get(i).is_some_and(|next| next.start == gap.end) {
            gap.end = self.free.remove(i).end;
        }
        if i > 0 && self.free[i - 1].end == gap.start {
            i -= 1;
            gap.start = self.free.remove(i).start;
        }
        self.free.insert(i, gap);
    }

    fn owns(&self, block: &Block) -> bool {
        let start = self.ptr.addr().get();
        (start..start + self.lines * LINE).contains(&block.ptr.addr().get())
    }

    fn is_unused(&self) -> bool {
        self.free.first().is_some_and(|gap| gap.len() == self.lines)
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        // SAFETY: unmaps what `new` mapped. No block is left: the heap drops only unused slabs while it lives, and
        // every tensor keeps the heap alive.
        unsafe { munmap(self.ptr.as_ptr().cast(), self.lines * LINE) };
    }
}

#[derive(Default)]
struct Heap {
    slabs: Vec<Slab>,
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
        let block = heap.slabs.iter_mut().find_map(|slab| slab.take(lines)).unwrap_or_else(|| {
            // A system that limits address space may refuse the full size. A panic rather than an abort: the C
            // API reports it, and the app lives on.
            let slab = [SLAB, SLAB / 2, 0].into_iter().find_map(|size| Slab::new(lines.max(size)));
            let mut slab = slab.expect("out of memory");
            let block = slab.take(lines).expect("a new slab has room");
            heap.slabs.push(slab);
            block
        });
        heap.live_bytes += block.bytes();
        heap.peak_bytes = heap.peak_bytes.max(heap.live_bytes);
        block
    }

    fn give_back(&self, block: Block) {
        let mut heap = self.heap();
        heap.live_bytes -= block.bytes();
        let slab = heap.slabs.iter_mut().find(|slab| slab.owns(&block)).expect("the block came from this heap");
        slab.give_back(block);
    }

    /// Whether `a` comes before `b` in the order in which gaps are filled.
    fn is_before(&self, a: &Block, b: &Block) -> bool {
        let heap = self.heap();
        let place = |block: &Block| (heap.slabs.iter().position(|slab| slab.owns(block)), block.ptr);
        place(a) < place(b)
    }

    /// Returns all unused memory to the system.
    pub fn trim(&self) {
        self.heap().slabs.retain(|slab| !slab.is_unused());
    }

    /// Marks the end of one synthesis. If it needed less than half of a slab's memory, which an earlier, longer text
    /// had filled, the slab goes back to the system. Smaller differences are kept, as getting new memory takes time.
    pub fn end_round(&self) {
        self.heap().slabs.retain_mut(|slab| {
            let used = std::mem::take(&mut slab.used);
            !slab.is_unused() || used >= slab.touched / 2
        });
    }

    /// The most memory in use at once since [`Scratch::reset_peak`]. Gaps between tensors come on top.
    pub fn peak_bytes(&self) -> usize {
        self.heap().peak_bytes
    }

    /// What the slabs cost: [`Scratch::peak_bytes`] and the gaps.
    #[cfg(test)]
    pub fn touched_bytes(&self) -> usize {
        self.heap().slabs.iter().map(|slab| slab.touched * LINE).sum()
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

    /// Moves to the first gap in memory that is large enough, unless that comes later.
    pub fn moved_down(self) -> Self {
        let mut moved = Self::new(&self.scratch, self.channels, self.len);
        let is_lower = moved.block.as_ref().zip(self.block.as_ref()).is_some_and(|(a, b)| self.scratch.is_before(a, b));
        if !is_lower {
            return self;
        }
        moved.copy_rows(0, &self);
        moved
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
        assert_eq!(scratch.heap().slabs.len(), 1);
        scratch.end_round();
        assert!(scratch.heap().slabs.is_empty());
        assert_eq!(scratch.heap().live_bytes, 0);
    }

    #[test]
    fn a_much_shorter_text_frees_the_memory_of_a_long_one() {
        let scratch = Scratch::new();
        for (len, kept) in [(100_000, true), (60_000, true), (40_000, false)] {
            drop(Tensor::<f32>::new(&scratch, 8, len));
            scratch.end_round();
            assert_eq!(scratch.touched_bytes() >= 8 * 100_000 * 4, kept, "after {len} steps");
        }
    }

    /// The pages of a slab that are in memory, in bytes.
    fn resident_bytes(slab: &Slab) -> usize {
        extern "C" {
            fn mincore(at: *mut std::ffi::c_void, len: usize, resident: *mut u8) -> c_int;
            fn getpagesize() -> c_int;
        }
        // Enough entries for the smallest page size, 4 KB. The system fills one per page, whatever their size.
        let mut pages = vec![0_u8; slab.lines * LINE / 4096];
        // SAFETY: the slab is mapped, and `pages` has an entry for each of its pages.
        assert_eq!(unsafe { mincore(slab.ptr.as_ptr().cast(), slab.lines * LINE, pages.as_mut_ptr()) }, 0);
        // SAFETY: only returns a number. It is 16 KB on Apple devices and some of Android's.
        let page_size = unsafe { getpagesize() } as usize;
        pages.iter().filter(|&page| page & 1 != 0).count() * page_size
    }

    #[test]
    fn a_slab_costs_only_what_is_written() {
        let scratch = Scratch::new();
        let tensor = Tensor::<f32>::from_rows(&scratch, 8, 250_000, |_, row| row.fill(1.0));
        let resident = resident_bytes(&scratch.heap().slabs[0]);
        let written = tensor.storage_len() * 4;
        assert!((written..written + (1 << 20)).contains(&resident), "{resident} bytes for {written}");
    }

    #[test]
    fn the_lowest_gap_is_filled_first() {
        let scratch = Scratch::new();
        let tensor = |len| Tensor::<f32>::new(&scratch, 4, len);
        let address = |tensor: &Tensor| tensor.row(0).as_ptr();
        let (low, _between, high, _above) = (tensor(5000), tensor(100), tensor(1000), tensor(100));
        let (low_address, high_address) = (address(&low), address(&high));
        // The high gap fits better, and is freed last.
        drop(low);
        drop(high);
        let first = tensor(1000);
        assert_eq!(address(&first), low_address);
        assert!(address(&tensor(4500)) > high_address, "no gap is large enough");
    }

    #[test]
    fn a_tensor_moves_down_but_never_up() {
        let scratch = Scratch::new();
        let below = Tensor::<f32>::new(&scratch, 3, 1000);
        let tensor = Tensor::<f32>::from_rows(&scratch, 3, 900, |c, row| row.fill(c as f32));
        let (bottom, start) = (below.base(), tensor.base());
        let tensor = tensor.moved_down();
        assert_eq!(tensor.base(), start, "the only gap is above");
        drop(below);
        let tensor = tensor.moved_down();
        assert_eq!(tensor.base(), bottom);
        assert!(tensor.rows().enumerate().all(|(c, row)| row.iter().all(|&v| v == c as f32)));
    }

    #[test]
    fn a_tensor_moves_to_the_first_slab_wherever_that_is() {
        let scratch = Scratch::new();
        let filler = Tensor::<f32>::new(&scratch, 1, (SLAB - 1000) * LINE / 4);
        let mut tensor = Tensor::<f32>::from_rows(&scratch, 3, 50_000, |c, row| row.fill(c as f32));
        drop(filler);
        // One of the two moves goes to a higher address.
        for _ in 0..2 {
            let is_in = |slab: usize, tensor: &Tensor| scratch.heap().slabs[slab].owns(tensor.block.as_ref().unwrap());
            assert!(is_in(1, &tensor));
            tensor = tensor.moved_down();
            assert!(is_in(0, &tensor));
            assert!(tensor.rows().enumerate().all(|(c, row)| row.iter().all(|&v| v == c as f32)));
            scratch.heap().slabs.reverse();
        }
    }

    #[test]
    fn a_small_tensor_after_a_large_one_does_not_hide_it() {
        let scratch = Scratch::new();
        for _ in 0..2 {
            drop(Tensor::<f32>::new(&scratch, 8, 100_000));
            drop(Tensor::<f32>::new(&scratch, 1, 10));
            scratch.end_round();
            assert_eq!(scratch.heap().slabs.len(), 1);
        }
    }

    #[test]
    fn trimming_keeps_memory_in_use() {
        let scratch = Scratch::new();
        let mut tensor = Tensor::<f32>::new(&scratch, 2, 1000);
        tensor.row_mut(1).fill(3.0);
        scratch.trim();
        scratch.end_round();
        scratch.end_round();
        assert!(tensor.row(1).iter().all(|&v| v == 3.0));
        drop(tensor);
        scratch.trim();
        assert!(scratch.heap().slabs.is_empty());
    }

    #[test]
    fn blocks_never_overlap_and_gaps_join_up() {
        let scratch = Scratch::new();
        // Nearly fills the first slab, without touching much of it, so that the others need more.
        let filler = Tensor::<f32>::new(&scratch, 1, (SLAB - (32 << 20) / LINE) * LINE / 4);
        let mut random = 1_u32;
        let mut next = |below: u32| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (random >> 8) % below
        };
        let mut tensors: Vec<(f32, Tensor)> = Vec::new();
        for id in 0..2000 {
            let (channels, len) = (1 + next(60) as usize, 1 + next(20_000) as usize);
            let id = id as f32;
            tensors.push((id, Tensor::from_rows(&scratch, channels, len, |_, row| row.fill(id))));
            if tensors.len() > 12 {
                let (id, tensor) = tensors.swap_remove(next(13) as usize);
                assert!(tensor.rows().flatten().all(|&v| v == id), "tensor {id} was overwritten");
            }
        }
        assert_eq!(scratch.heap().slabs.len(), 2);
        drop((filler, tensors));
        assert!(scratch.heap().slabs.iter().all(Slab::is_unused));
        assert_eq!(scratch.heap().live_bytes, 0);
    }

    #[test]
    fn empty_tensors_are_fine() {
        let scratch = Scratch::new();
        assert_eq!(Tensor::<f32>::new(&scratch, 0, 10).rows().count(), 0);
        assert_eq!(Tensor::<u16>::new(&scratch, 3, 0).row(2), &[] as &[u16]);
    }
}
