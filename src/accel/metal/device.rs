//! The little of Metal that a compute backend needs. All of the backend's `unsafe` code is here.
//!
//! One list of dispatches runs at a time. [`Gpu::submit`] starts it, and nothing here gives access to what the GPU may
//! be using before it has ended. Metal itself keeps alive what the GPU uses, so anything can be dropped at any time.
use crate::check;
use crate::error::{Error, Result};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLDispatchType, MTLGPUFamily, MTLLanguageVersion, MTLLibrary, MTLMathMode, MTLResourceOptions, MTLSharedEvent,
    MTLSize,
};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How long to wait at least for something that should have been ready long ago, for example because the system
/// had suspended the app in between.
const LAST_CHANCE: Duration = Duration::from_millis(50);

/// The offset of any binding must be a multiple of this many bytes. More than any type in the kernels needs.
pub const ALIGNMENT: usize = 256;

/// Invocations that Apple's GPUs run in lockstep.
pub const SIMD_WIDTH: usize = 32;
/// The most invocations in a threadgroup, if the GPU can take that many for the kernel.
const GROUP: usize = 256;

/// An opened GPU. To be used from one thread at a time, along with all that is made from it; only [`Library::kernel`]
/// may run on several at once.
pub struct Gpu {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Reaches the number of a submission when its work is done.
    done: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    submissions: u64,
    /// What the GPU may still be working on, and when to give up on it.
    running: Option<(Submission, Instant)>,
    /// Set when a submission failed or took too long. Nothing more is submitted then.
    failed: bool,
}

struct Submission(Retained<ProtocolObject<dyn MTLCommandBuffer>>);

// SAFETY: once committed, which it is by the time it gets here, a command buffer is only asked for its status and
// waited for. Metal allows that on any thread.
unsafe impl Send for Submission {}

/// Compiled source code.
pub struct Library {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    raw: Retained<ProtocolObject<dyn MTLLibrary>>,
}

pub struct Kernel(Retained<ProtocolObject<dyn MTLComputePipelineState>>);

/// Memory that the CPU and the GPU share. Starts as zeros.
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    gpu: Arc<Gpu>,
}

// SAFETY: Metal's buffers can be used and released on any thread. Access to the contents follows Rust's rules for
// borrowing the `Buffer`, besides waiting for the GPU.
unsafe impl Send for Buffer {}
// SAFETY: as above; a shared `Buffer` gives no access to the contents at all.
unsafe impl Sync for Buffer {}

/// What the kernels know as `Push`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Push {
    pub len: i32,
    pub dilation: i32,
    pub pad: i32,
    pub stride: i32,
    pub shift: i32,
    pub flag: i32,
    pub groups: i32,
    pub width: i32,
    pub scale: f32,
    pub start: i32,
    pub input_width: i32,
}

/// How often to run a kernel.
#[derive(Debug, Clone, Copy)]
pub enum Grid {
    /// So many invocations in two dimensions.
    Invocations([usize; 2]),
    /// So many times one SIMD group, whose invocations work together.
    SimdGroups(usize),
}

/// One run of a kernel.
pub struct Dispatch<'a> {
    pub kernel: &'a Kernel,
    /// Buffers, each from an offset in bytes. The [`Push`] is bound after them.
    pub bindings: Vec<(&'a Buffer, usize)>,
    pub push: Push,
    pub grid: Grid,
}

impl From<Retained<NSError>> for Error {
    fn from(error: Retained<NSError>) -> Self {
        Self::new(format!("Metal: {}", error.localizedDescription()))
    }
}

fn missing(what: &str) -> Error {
    Error::new(format!("Metal: no {what}"))
}

impl Gpu {
    /// Opens the default GPU, if it can run Metal 4, whose matrix products the kernels need.
    pub fn open() -> Result<Arc<Self>> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or_else(|| missing("GPU"))?;
            // False too on systems that are too old to know of it.
            check!(
                device.supportsFamily(MTLGPUFamily::Metal4),
                "the GPU needs Metal 4: iOS 26 or macOS 26, and an A14, M1 or later chip"
            );
            let queue = device.newCommandQueue().ok_or_else(|| missing("command queue"))?;
            let done = device.newSharedEvent().ok_or_else(|| missing("event"))?;
            Ok(Arc::new(Self { device, queue, done, state: Mutex::default() }))
        })
    }

    /// Whether a buffer can be this large, in bytes.
    pub fn fits(&self, size: usize) -> bool {
        size <= self.device.maxBufferLength()
    }

    pub fn buffer(self: &Arc<Self>, size: usize) -> Result<Buffer> {
        check!(size > 0 && self.fits(size), "too much data for this GPU");
        let raw = self.device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared);
        Ok(Buffer { raw: raw.ok_or_else(|| Error::new("out of GPU memory"))?, gpu: Arc::clone(self) })
    }

    /// Compiles source code. The system remembers the result, also for later runs of the program.
    pub fn library(&self, source: &str) -> Result<Library> {
        autoreleasepool(|_| {
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version4_0);
            // Fast mathematics may assume that nothing is infinite or not a number, and then hide it.
            options.setMathMode(MTLMathMode::Safe);
            let raw = self.device.newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))?;
            Ok(Library { device: self.device.clone(), raw })
        })
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts to do the work. The dispatches of a step may run at the same time, so none may write what another one
    /// uses; the steps run one after another. If all this takes longer than `patience`, it has failed.
    pub fn submit(&self, steps: &[Vec<Dispatch>], patience: Duration) -> Result<()> {
        // Held to the end, so that no other thread submits in between and this one's work goes unwatched.
        let mut state = self.state();
        self.wait_for(&mut state)?;
        for dispatch in steps.iter().flatten() {
            let fits =
                |&(buffer, offset): &(&Buffer, usize)| offset < buffer.size() && offset.is_multiple_of(ALIGNMENT);
            check!(dispatch.bindings.iter().all(fits), "bad part of a buffer");
        }
        autoreleasepool(|_| {
            let commands = self.queue.commandBuffer().ok_or_else(|| missing("command buffer"))?;
            let encoder = commands.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent);
            let encoder = encoder.ok_or_else(|| missing("command encoder"))?;
            for step in steps {
                step.iter().for_each(|dispatch| dispatch.encode(&encoder));
                encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
            encoder.endEncoding();
            state.submissions += 1;
            commands.encodeSignalEvent_value(ProtocolObject::from_ref(&*self.done), state.submissions);
            commands.commit();
            state.running = Some((Submission(commands), Instant::now() + patience));
            Ok(())
        })
    }

    /// Waits for what was submitted, if anything. After a failure, all else fails too.
    pub fn wait(&self) -> Result<()> {
        self.wait_for(&mut self.state())
    }

    fn wait_for(&self, state: &mut State) -> Result<()> {
        check!(!state.failed, "the GPU has stopped working");
        let Some((submission, deadline)) = state.running.take() else { return Ok(()) };
        let last = deadline.max(Instant::now() + LAST_CHANCE);
        let commands = &submission.0;
        loop {
            // In small steps, because nothing promises the event if the work fails.
            let left = last.saturating_duration_since(Instant::now()).min(LAST_CHANCE).as_millis() as u64;
            if self.done.waitUntilSignaledValue_timeoutMS(state.submissions, left) {
                // A formality, now that the work is done.
                commands.waitUntilCompleted();
            }
            let status = commands.status();
            if status == MTLCommandBufferStatus::Completed {
                return Ok(());
            }
            state.failed = status == MTLCommandBufferStatus::Error || Instant::now() >= last;
            if status == MTLCommandBufferStatus::Error {
                return Err(autoreleasepool(|_| commands.error().map_or_else(|| missing("reason"), Error::from)));
            }
            if state.failed {
                state.running = Some((submission, deadline));
                return Err(Error::new("the GPU took too long"));
            }
        }
    }

    /// Waits for the GPU. False if it is still not done, and may go on using its memory.
    fn idle(&self) -> bool {
        self.wait().is_ok() || self.state().running.is_none()
    }
}

impl Library {
    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        autoreleasepool(|_| {
            let function = self.raw.newFunctionWithName(&NSString::from_str(name));
            let function = function.ok_or_else(|| missing(name))?;
            let raw = self.device.newComputePipelineStateWithFunction_error(&function)?;
            check!(raw.threadExecutionWidth() == SIMD_WIDTH, "a GPU with SIMD groups of another size");
            check!(raw.maxTotalThreadsPerThreadgroup() >= SIMD_WIDTH, "a GPU with too small threadgroups");
            Ok(Kernel(raw))
        })
    }
}

impl Dispatch<'_> {
    fn encode(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        encoder.setComputePipelineState(&self.kernel.0);
        for (i, (buffer, offset)) in self.bindings.iter().enumerate() {
            // SAFETY: the offset is inside the buffer, as `submit` has checked, and the command buffer keeps the
            // buffer alive. What the kernels read and write from there on is up to them, as with any GPU code.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&buffer.raw), *offset, i) };
        }
        let push = NonNull::from(&self.push).cast();
        // SAFETY: copies `Push` out of a live reference to it. All its fields have four bytes, so there is no padding.
        unsafe { encoder.setBytes_length_atIndex(push, size_of::<Push>(), self.bindings.len()) };
        let size = |[width, height]: [usize; 2]| MTLSize { width, height, depth: 1 };
        match self.grid {
            Grid::Invocations(count) => {
                // Whole rows, for the sake of the caches.
                let group = self.kernel.0.maxTotalThreadsPerThreadgroup().min(GROUP);
                let width = count[0].clamp(1, group);
                encoder.dispatchThreads_threadsPerThreadgroup(size(count), size([width, group / width]));
            }
            Grid::SimdGroups(count) => {
                encoder.dispatchThreadgroups_threadsPerThreadgroup(size([count, 1]), size([SIMD_WIDTH, 1]));
            }
        }
    }
}

impl Buffer {
    /// In bytes.
    pub fn size(&self) -> usize {
        self.raw.length()
    }

    /// The contents as single-precision numbers, once the GPU is done with them. Empty if it hangs. Borrows the buffer
    /// for writing, so that nobody can have the GPU use it meanwhile.
    pub fn singles(&mut self) -> &[f32] {
        self.singles_mut()
    }

    /// The contents as single-precision numbers, to write.
    pub fn singles_mut(&mut self) -> &mut [f32] {
        if !self.gpu.idle() {
            return &mut [];
        }
        // SAFETY: shared memory of this size, aligned to a page, for as long as the buffer lives. Any bits are valid.
        // The GPU is idle, and cannot be given this buffer while the slice borrows it.
        unsafe { std::slice::from_raw_parts_mut(self.raw.contents().cast().as_ptr(), self.size() / 4) }
    }

    /// The contents as half-precision numbers, to write.
    pub fn halves_mut(&mut self) -> &mut [u16] {
        let singles = self.singles_mut();
        // SAFETY: the same memory, seen as twice as many numbers with half the size and alignment.
        unsafe { std::slice::from_raw_parts_mut(singles.as_mut_ptr().cast(), 2 * singles.len()) }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use objc2_metal::MTLEvent;

    fn gpu() -> Option<Arc<Gpu>> {
        let gpu = Gpu::open();
        assert!(gpu.is_ok() || std::env::var_os("BB_REQUIRE_GPU").is_none());
        gpu.inspect_err(|error| eprintln!("skipped: {error}")).ok()
    }

    const PATIENCE: Duration = Duration::from_secs(5);

    /// Kernels that add `scale` to every number, one per invocation or 32 per SIMD group.
    const SOURCE: &str = "
        struct Push { int len, dilation, pad, stride, shift, flag, groups, width; float scale; };
        kernel void one(device float* x [[buffer(0)]], constant Push& p [[buffer(1)]],
                        uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
          x[id.y * grid.x + id.x] += p.scale;
        }
        kernel void group(device float* x [[buffer(0)]], constant Push& p [[buffer(1)]],
                          uint id [[thread_position_in_grid]]) {
          x[id] += p.scale;
        }";

    fn add<'a>(kernel: &'a Kernel, buffer: &'a Buffer, offset: usize, grid: Grid) -> Dispatch<'a> {
        Dispatch { kernel, bindings: vec![(buffer, offset)], push: Push { scale: 1.0, ..Push::default() }, grid }
    }

    #[test]
    fn bad_sizes_are_errors() {
        let Some(gpu) = gpu() else { return };
        assert!(gpu.buffer(0).is_err() && gpu.buffer(usize::MAX).is_err());
        assert!(gpu.fits(1) && !gpu.fits(usize::MAX));
        let mut buffer = gpu.buffer(1024).unwrap();
        assert_eq!((buffer.size(), buffer.singles().len(), buffer.halves_mut().len()), (1024, 256, 512));
        assert!(buffer.singles().iter().all(|x| *x == 0.0));
    }

    #[test]
    fn bad_source_and_unknown_kernels_are_errors() {
        let Some(gpu) = gpu() else { return };
        let error = gpu.library("kernel void broken(").err().unwrap().to_string();
        assert!(error.starts_with("Metal: "), "{error}");
        assert!(gpu.library(SOURCE).unwrap().kernel("nobody").is_err());
    }

    #[test]
    fn grids_cover_what_they_say_and_steps_run_in_order() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let library = gpu.library(SOURCE).unwrap();
        let (one, group) = (library.kernel("one").unwrap(), library.kernel("group").unwrap());
        for grid in [[1, 1], [3, 7], [12, 1000], [300, 5]] {
            let count = grid[0] * grid[1];
            let mut buffer = gpu.buffer(4 * count + 4).unwrap();
            // Every step reads what the one before has written.
            let steps: Vec<_> = (0..50).map(|_| vec![add(&one, &buffer, 0, Grid::Invocations(grid))]).collect();
            gpu.submit(&steps, PATIENCE).unwrap();
            let values = buffer.singles();
            assert!(values[..count].iter().all(|x| *x == 50.0) && values[count] == 0.0, "{grid:?}");
        }
        for count in [1, 2, 33] {
            let mut buffer = gpu.buffer(4 * (SIMD_WIDTH * count + 1)).unwrap();
            gpu.submit(&[vec![add(&group, &buffer, 0, Grid::SimdGroups(count))]], PATIENCE).unwrap();
            let values = buffer.singles();
            let changed = SIMD_WIDTH * count;
            assert!(values[..changed].iter().all(|x| *x == 1.0) && values[changed] == 0.0, "{count}");
        }
    }

    #[test]
    fn bad_offsets_are_errors_and_right_ones_work_afterwards() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let kernel = gpu.library(SOURCE).unwrap().kernel("one").unwrap();
        let mut buffer = gpu.buffer(1024).unwrap();
        let submit = |buffer: &Buffer, offset| {
            gpu.submit(&[vec![add(&kernel, buffer, offset, Grid::Invocations([1, 1]))]], PATIENCE)
        };
        for offset in [4, 255, 1024, 4096] {
            assert!(submit(&buffer, offset).is_err(), "{offset}");
        }
        submit(&buffer, 768).unwrap();
        let values = buffer.singles();
        assert_eq!((values[0], values[191], values[192], values[193]), (0.0, 0.0, 1.0, 0.0));
    }

    /// Has the GPU wait for an event that nobody signals.
    pub fn hang(gpu: &Gpu, patience: Duration) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
        let never = gpu.device.newSharedEvent().unwrap();
        let commands = gpu.queue.commandBuffer().unwrap();
        let mut state = gpu.state();
        state.submissions += 1;
        commands.encodeWaitForEvent_value(ProtocolObject::<dyn MTLEvent>::from_ref(&*never), 1);
        commands.encodeSignalEvent_value(ProtocolObject::from_ref(&*gpu.done), state.submissions);
        commands.commit();
        state.running = Some((Submission(commands), Instant::now() + patience));
        never
    }

    #[test]
    fn a_hang_ends_the_wait_and_hides_what_is_in_use() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let mut buffer = gpu.buffer(1024).unwrap();
        let never = hang(&gpu, Duration::from_millis(200));
        let start = Instant::now();
        assert!(gpu.wait().unwrap_err().to_string().contains("too long"));
        let waited = start.elapsed();
        assert!((150..2000).contains(&waited.as_millis()), "{waited:?}");
        let start = Instant::now();
        assert!(gpu.wait().is_err() && gpu.submit(&[], PATIENCE).is_err());
        assert!(buffer.singles().is_empty() && buffer.singles_mut().is_empty() && buffer.halves_mut().is_empty());
        assert!(start.elapsed().as_millis() < 100, "waits only once");
        drop(buffer);
        // A GPU that is opened anew works, and the old one stays out of use even if it comes to an end after all.
        let another = Gpu::open().unwrap();
        another.submit(&[], PATIENCE).unwrap();
        another.wait().unwrap();
        never.setSignaledValue(1);
        assert!(gpu.wait().is_err());
    }

    #[test]
    fn slow_work_is_waited_for_until_it_is_done() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let never = hang(&gpu, PATIENCE);
        // Longer than one round of the wait.
        let later = std::thread::spawn({
            let never = never.clone();
            move || {
                std::thread::sleep(3 * LAST_CHANCE);
                never.setSignaledValue(1);
            }
        });
        gpu.wait().unwrap();
        later.join().unwrap();
        gpu.wait().unwrap();
    }

    #[test]
    fn work_that_was_done_in_time_counts_however_late_one_asks() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        gpu.submit(&[], Duration::ZERO).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        gpu.wait().unwrap();
    }

    #[test]
    fn anything_can_be_dropped_while_the_gpu_works() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        for _ in 0..20 {
            let library = gpu.library(SOURCE).unwrap();
            let kernel = library.kernel("one").unwrap();
            let buffer = gpu.buffer(1 << 20).unwrap();
            let steps: Vec<_> =
                (0..20).map(|_| vec![add(&kernel, &buffer, 0, Grid::Invocations([256, 1024]))]).collect();
            gpu.submit(&steps, PATIENCE).unwrap();
        }
        gpu.wait().unwrap();
        let alive = Arc::downgrade(&gpu);
        drop(gpu);
        assert_eq!(alive.strong_count(), 0);
    }
}
