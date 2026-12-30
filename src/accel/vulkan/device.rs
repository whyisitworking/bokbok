//! The little of Vulkan that a compute backend needs. All of the backend's `unsafe` code is here.
//!
//! One list of dispatches runs at a time. [`Gpu::submit`] starts it, and everything here that touches or frees what
//! the GPU may be using first waits for it to end. That is what makes the rest simple, and safe.
//!
//! On an Adreno 830, long work came back as finished with nothing written. We assume that the driver had cancelled it,
//! because it took too long. So the list goes to the GPU in short parts, each of which leaves a sign at its end. A step
//! that is skipped inside a part which still gets to its end would go unnoticed.
use crate::check;
use crate::error::{Error, Result};
use ash::vk;
use std::cell::Cell;
use std::ffi::CStr;
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::AtomicU64;
#[cfg(any(test, feature = "probes"))]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// The system's Vulkan library. Never unloaded: a driver may have threads, and after a hang still has work.
static ENTRY: OnceLock<ash::Entry> = OnceLock::new();

/// How long to wait at least for something that should have been ready long ago, for example because the system
/// had suspended the app in between.
const LAST_CHANCE: Duration = Duration::from_millis(50);

/// What Vulkan guarantees to accept as the offset of any binding.
pub const ALIGNMENT: usize = 256;

/// Most dispatches, and most bindings, in one [`Gpu::submit`].
pub const MAX_DISPATCHES: u32 = 256;
const MAX_BINDINGS: u32 = 6 * MAX_DISPATCHES;

/// Most parts of one [`Gpu::submit`].
const MAX_PARTS: usize = 64;
/// About how much of [`Dispatch::work`] a part may have: a single dispatch can have a little more. By estimate, an
/// Adreno 830 needs 0.1 s for this, or 0.25 s when it is hot. A sound of 2 s is one part with the larger models, and
/// one of 31 s is 16.
const PART: u64 = 4_000_000_000;

impl From<vk::Result> for Error {
    fn from(result: vk::Result) -> Self {
        Self::new(format!("Vulkan: {result}"))
    }
}

/// An opened GPU. Threads that share it take turns to submit and to wait, but can make buffers and kernels at the same
/// time.
pub struct Gpu {
    device: ash::Device,
    instance: ash::Instance,
    memory: vk::PhysicalDeviceMemoryProperties,
    max_texels: usize,
    max_range: usize,
    priority: Priority,
    state: Mutex<State>,
    /// How many steps to leave out at the end of the next submission, as if the driver had cancelled it.
    #[cfg(test)]
    pub lost_steps: AtomicUsize,
    /// How many submissions to do in full before these two take effect.
    #[cfg(test)]
    pub lose_after: AtomicUsize,
    /// The part of the next submission to leave out, counted from 1, although those after it run.
    #[cfg(test)]
    pub lost_part: AtomicUsize,
    /// In place of [`PART`].
    #[cfg(test)]
    pub part: AtomicU64,
    /// See [`Game`].
    #[cfg(test)]
    game: Option<Game>,
}

/// A game that some tests pretend is running. Every submission of low priority counts down, and at zero, none gets done
/// any more, the last one included.
#[cfg(test)]
pub type Game = Arc<AtomicUsize>;

#[cfg(test)]
thread_local! {
    /// For what this thread opens at low priority from now on, as if the driver had priorities.
    pub static GAME: std::cell::RefCell<Option<Game>> = const { std::cell::RefCell::new(None) };
}

/// The submission, and what it is made with. Vulkan leaves it to its caller that only one thread at a time uses these.
struct State {
    queue: vk::Queue,
    commands: vk::CommandPool,
    /// One for each part of a submission.
    buffers: Vec<vk::CommandBuffer>,
    /// The GPU sets one at the end of each part.
    ends: Vec<vk::Event>,
    /// How many parts the last submission has.
    parts: usize,
    /// Signalled after the last part.
    fence: vk::Fence,
    descriptors: vk::DescriptorPool,
    /// Whether the GPU may still be using what was submitted.
    busy: bool,
    /// Set when a submission failed or took too long. Nothing more is submitted then.
    failed: bool,
    /// Whether the last wait was given up because it took too long.
    late: bool,
    /// Whether what was submitted only asks for a turn, and so uses nothing but what is here.
    asks: bool,
    /// What was dropped while the GPU could still be using it. Destroyed once that is over.
    left: Vec<Left>,
    /// When to give up on the submission.
    deadline: Instant,
}

/// The handles of something that was dropped. Null ones are allowed.
enum Left {
    Buffer {
        raw: vk::Buffer,
        memory: vk::DeviceMemory,
        texels: Option<vk::BufferView>,
        size: usize,
        #[cfg(feature = "probes")]
        allocated: usize,
    },
    Texels(vk::BufferView),
    Kernel(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout),
}

/// Where a buffer is best kept.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Only the GPU touches it.
    Device,
    /// The CPU writes it.
    Upload,
    /// The CPU reads it, which is very slow from memory that it does not cache.
    Readback,
}

/// Memory that the GPU can use.
pub struct Buffer {
    gpu: Arc<Gpu>,
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
    /// All of the buffer as halves, for shaders that read those.
    texels: Option<vk::BufferView>,
    size: usize,
    /// Null for [`Placement::Device`].
    host: *mut u8,
    /// Bytes of `memory`.
    #[cfg(feature = "probes")]
    allocated: usize,
}

/// Bytes that all buffers have together.
#[cfg(feature = "probes")]
pub static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

// SAFETY: `host` is the only field that is not `Send` by itself, and it points to memory that this buffer owns.
unsafe impl Send for Buffer {}
// SAFETY: as above; a shared `Buffer` gives no access to the contents at all.
unsafe impl Sync for Buffer {}

/// Halves inside a [`Buffer`], for shaders to read as elements of four. Shares the buffer, so that this stays alive,
/// and so that nobody can write to it any more.
pub struct Texels {
    buffer: Arc<Buffer>,
    raw: vk::BufferView,
}

/// How a shader sees a buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Texels,
    Storage,
}

/// What a dispatch binds. Which part of a storage buffer is in bytes.
pub enum Binding<'a> {
    Texels(&'a Texels),
    /// All of the buffer, which must have been made with texels.
    AllTexels(&'a Buffer),
    Storage(&'a Buffer, Range<usize>),
    AllStorage(&'a Buffer),
}

/// A compute shader, ready to run.
pub struct Kernel {
    gpu: Arc<Gpu>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSetLayout,
    kinds: &'static [Kind],
}

/// Parameters of a dispatch: `Push` in `common.glsl` and `text.glsl`.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Push {
    pub len: i32,
    pub stride: i32,
    pub outputs: i32,
    pub inputs: i32,
    pub input_stride: i32,
    pub taps: i32,
    pub dilation: i32,
    pub pad: i32,
    pub flag: i32,
    pub groups: i32,
    pub slope: f32,
    // Only for the text model.
    pub heads: i32,
    pub scale: f32,
}

/// One step of the GPU's work. Every step sees what the ones before it wrote.
pub struct Dispatch<'a> {
    pub kernel: &'a Kernel,
    pub bindings: Vec<Binding<'a>>,
    pub push: Push,
    pub workgroups: [u32; 3],
    /// How many products of 4x4 matrices each element of the output takes. Zero for what mostly moves memory.
    pub products: usize,
}

/// Whose work the GPU does first, when several programs want it.
#[derive(Clone, Copy, PartialEq)]
pub enum Priority {
    Normal,
    /// All others', such as the drawing of the screen. As `Normal` where the driver has no priorities.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    Low,
}

/// A physical device that can do what the shaders need.
struct Candidate {
    device: vk::PhysicalDevice,
    family: u32,
    limits: vk::PhysicalDeviceLimits,
    /// See [`low_priority_extension`].
    low_priority: Option<&'static CStr>,
}

impl Gpu {
    pub fn open(priority: Priority) -> Result<Arc<Self>> {
        let entry = match ENTRY.get() {
            Some(entry) => entry,
            None => {
                // SAFETY: loads the system's Vulkan library, whose initialisation has no requirements.
                let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::new(format!("no Vulkan: {e}")))?;
                ENTRY.get_or_init(|| entry)
            }
        };
        // SAFETY: valid structures. The instance is destroyed on failure, when nothing made from it is left.
        unsafe {
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
            let mut info = vk::InstanceCreateInfo::default().application_info(&app);
            // Macs have Vulkan only as a layer over Metal, which does not count as complete. Good enough for tests.
            let portable = [ash::khr::portability_enumeration::NAME.as_ptr()];
            if cfg!(target_vendor = "apple") {
                info =
                    info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR).enabled_extension_names(&portable);
            }
            let instance = entry.create_instance(&info, None)?;
            Self::open_device(&instance, priority).map(Arc::new).inspect_err(|_| instance.destroy_instance(None))
        }
    }

    /// # Safety
    /// If this fails, the caller must destroy the instance; otherwise it belongs to the result.
    unsafe fn open_device(instance: &ash::Instance, priority: Priority) -> Result<Self> {
        // SAFETY: throughout, every structure passed is valid for the call and its handles were made just before.
        unsafe {
            let candidates = instance.enumerate_physical_devices()?;
            let suitable = candidates.into_iter().find_map(|device| Candidate::check(instance, device));
            let Candidate { device: physical, family, limits, low_priority } =
                suitable.ok_or_else(|| Error::new("no GPU with the features needed"))?;
            let priorities = [1.0];
            let create = |low_priority: Option<&CStr>| {
                let mut queue =
                    vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities);
                let mut low = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
                    .global_priority(vk::QueueGlobalPriorityKHR::LOW);
                let mut storage = vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
                let mut halves = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
                let mut portability = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default().events(true);
                let mut extensions = vec![ash::khr::shader_float16_int8::NAME.as_ptr()];
                if cfg!(target_vendor = "apple") {
                    extensions.push(ash::khr::portability_subset::NAME.as_ptr());
                }
                if let Some(extension) = low_priority {
                    extensions.push(extension.as_ptr());
                    queue = queue.push_next(&mut low);
                }
                let queues = [queue];
                let mut info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&extensions)
                    .push_next(&mut storage)
                    .push_next(&mut halves);
                if cfg!(target_vendor = "apple") {
                    info = info.push_next(&mut portability);
                }
                instance.create_device(physical, &info, None)
            };
            // What the driver granted in the end.
            let granted = Cell::new(Priority::Normal);
            let device = or_without(low_priority.filter(|_| priority == Priority::Low), |extension| {
                granted.set(if extension.is_some() { Priority::Low } else { Priority::Normal });
                create(extension)
            })?;
            #[cfg(test)]
            let game = GAME.with_borrow(|game| game.clone().filter(|_| priority == Priority::Low));
            #[cfg(test)]
            granted.set(if game.is_some() { Priority::Low } else { granted.get() });

            let mut gpu = Self {
                state: Mutex::new(State {
                    queue: device.get_device_queue(family, 0),
                    commands: vk::CommandPool::null(),
                    buffers: Vec::new(),
                    ends: Vec::new(),
                    parts: 0,
                    fence: vk::Fence::null(),
                    descriptors: vk::DescriptorPool::null(),
                    busy: false,
                    failed: false,
                    late: false,
                    asks: false,
                    left: Vec::new(),
                    deadline: Instant::now(),
                }),
                memory: instance.get_physical_device_memory_properties(physical),
                max_texels: limits.max_texel_buffer_elements as usize,
                max_range: limits.max_storage_buffer_range as usize,
                priority: granted.get(),
                #[cfg(test)]
                lost_steps: AtomicUsize::new(0),
                #[cfg(test)]
                lose_after: AtomicUsize::new(0),
                #[cfg(test)]
                lost_part: AtomicUsize::new(0),
                #[cfg(test)]
                part: AtomicU64::new(PART),
                #[cfg(test)]
                game,
                device,
                instance: instance.clone(),
            };
            match gpu.make_pools(family) {
                Ok(()) => Ok(gpu),
                Err(error) => {
                    gpu.destroy_device();
                    // The caller destroys the instance.
                    std::mem::forget(gpu);
                    Err(error)
                }
            }
        }
    }

    fn make_pools(&mut self, family: u32) -> Result<()> {
        let sizes = [vk::DescriptorType::UNIFORM_TEXEL_BUFFER, vk::DescriptorType::STORAGE_BUFFER]
            .map(|ty| vk::DescriptorPoolSize { ty, descriptor_count: MAX_BINDINGS });
        let pool = vk::DescriptorPoolCreateInfo::default().max_sets(MAX_DISPATCHES).pool_sizes(&sizes);
        let commands = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        let Self { device, state, .. } = self;
        let state = state.get_mut().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: valid structures, and each handle belongs to `self` from when it exists.
        unsafe {
            state.commands = device.create_command_pool(&commands, None)?;
            let info = vk::CommandBufferAllocateInfo::default().command_pool(state.commands);
            state.buffers = device.allocate_command_buffers(&info.command_buffer_count(MAX_PARTS as u32))?;
            for _ in 0..MAX_PARTS {
                state.ends.push(device.create_event(&vk::EventCreateInfo::default(), None)?);
            }
            state.fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            state.descriptors = device.create_descriptor_pool(&pool, None)?;
        }
        Ok(())
    }

    /// # Safety
    /// The GPU must be idle, whatever was made from this device gone, and the device not used again.
    unsafe fn destroy_device(&self) {
        let state = self.state();
        // SAFETY: by this function's contract. Null handles are ignored.
        unsafe {
            self.device.destroy_descriptor_pool(state.descriptors, None);
            self.device.destroy_fence(state.fence, None);
            state.ends.iter().for_each(|&end| self.device.destroy_event(end, None));
            self.device.destroy_command_pool(state.commands, None);
            self.device.destroy_device(None);
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What it was opened with, or `Normal` if the driver has no priorities.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    pub fn priority(&self) -> Priority {
        self.priority
    }

    /// Whether shaders can read this many elements of four halves from one buffer.
    pub fn fits(&self, texels: usize) -> bool {
        texels <= self.max_texels
    }

    /// Whether one buffer can have this many elements of four singles.
    pub fn fits_singles(&self, elements: usize) -> bool {
        elements <= self.max_range / 16
    }

    /// A buffer of `size` bytes, and with `texels` one that shaders can read as halves. Its contents are
    /// unspecified.
    pub fn buffer(self: &Arc<Self>, size: usize, placement: Placement, texels: bool) -> Result<Buffer> {
        check!(size > 0 && size <= self.max_range, "too much data for this GPU");
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        if texels {
            usage |= vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER;
        }
        // SAFETY: valid structures, and handles made just before; `buffer` owns each from when it exists, and
        // frees them on every way out.
        unsafe {
            let raw =
                self.device.create_buffer(&vk::BufferCreateInfo::default().size(size as u64).usage(usage), None)?;
            let mut buffer = Buffer {
                gpu: Arc::clone(self),
                raw,
                memory: vk::DeviceMemory::null(),
                texels: None,
                size,
                host: std::ptr::null_mut(),
                #[cfg(feature = "probes")]
                allocated: 0,
            };
            let needs = self.device.get_buffer_memory_requirements(raw);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(self.memory_type(needs.memory_type_bits, placement)?);
            buffer.memory = self.device.allocate_memory(&info, None)?;
            #[cfg(feature = "probes")]
            {
                buffer.allocated = needs.size as usize;
                ALLOCATED.fetch_add(buffer.allocated, Ordering::Relaxed);
            }
            self.device.bind_buffer_memory(raw, buffer.memory, 0)?;
            if placement != Placement::Device {
                let whole = vk::MemoryMapFlags::empty();
                buffer.host = self.device.map_memory(buffer.memory, 0, vk::WHOLE_SIZE, whole)?.cast();
            }
            if texels {
                buffer.texels = Some(self.view(raw, 0..size)?);
            }
            Ok(buffer)
        }
    }

    fn view(&self, buffer: vk::Buffer, part: Range<usize>) -> Result<vk::BufferView> {
        check!(self.fits(part.len() / 8), "too much data for this GPU");
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .offset(part.start as u64)
            .range(part.len() as u64);
        // SAFETY: the callers pass a live buffer with texel usage and a part inside it.
        Ok(unsafe { self.device.create_buffer_view(&info, None) }?)
    }

    fn memory_type(&self, allowed: u32, placement: Placement) -> Result<u32> {
        use vk::MemoryPropertyFlags as Flags;
        let host = Flags::HOST_VISIBLE | Flags::HOST_COHERENT;
        let (needed, wanted) = match placement {
            Placement::Device => (Flags::empty(), Flags::DEVICE_LOCAL),
            Placement::Upload => (host, Flags::DEVICE_LOCAL),
            Placement::Readback => (host, Flags::HOST_CACHED),
        };
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let find = |flags| {
            types.iter().enumerate().position(|(i, kind)| allowed >> i & 1 == 1 && kind.property_flags.contains(flags))
        };
        let found = find(needed | wanted).or_else(|| find(needed));
        found.map(|i| i as u32).ok_or_else(|| Error::new("no suitable GPU memory"))
    }

    /// Prepares a shader. `constants` are its specialisation constants, from id 0.
    pub fn kernel(self: &Arc<Self>, spirv: &[u8], kinds: &'static [Kind], constants: &[i32]) -> Result<Kernel> {
        let code: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|&bytes| u32::from_le_bytes(bytes)).collect();
        let bindings: Vec<_> = (0..)
            .zip(kinds)
            .map(|(i, kind)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(kind.descriptor())
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let entries: Vec<_> = (0..constants.len() as u32)
            .map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4))
            .collect();
        let data: Vec<u8> = constants.iter().flat_map(|value| value.to_ne_bytes()).collect();
        let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        // SAFETY: valid structures, and handles made just before; `kernel` owns each from when it exists, and frees
        // them on every way out. The shaders are this crate's own, and match `kinds` and `Push`.
        unsafe {
            let set = self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let mut kernel = Kernel {
                gpu: Arc::clone(self),
                pipeline: vk::Pipeline::null(),
                layout: vk::PipelineLayout::null(),
                set,
                kinds,
            };
            let sets = [set];
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(size_of::<Push>() as u32)];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push);
            kernel.layout = self.device.create_pipeline_layout(&info, None)?;
            let module = self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&specialization);
            let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(kernel.layout)];
            let pipelines = self.device.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            self.device.destroy_shader_module(module, None);
            kernel.pipeline = pipelines.map_err(|(_, result)| result)?[0];
            Ok(kernel)
        }
    }

    /// Starts to do the work, one step after another. If it takes longer than `patience`, it has failed.
    pub fn submit(&self, steps: &[Dispatch], patience: Duration) -> Result<()> {
        // Held to the end, so that no other thread submits in between and this one's work goes unwatched.
        let state = &mut *self.state();
        self.wait_for(state)?;
        self.start(state, steps, patience)
    }

    /// As [`submit`](Self::submit), when the GPU has nothing of this device to do.
    fn start(&self, state: &mut State, steps: &[Dispatch], patience: Duration) -> Result<()> {
        check!(steps.len() <= MAX_DISPATCHES as usize, "too many steps");
        state.asks = false;
        #[cfg(test)]
        let [lost_steps, lost] = self.next_loss();
        #[cfg(test)]
        let steps = &steps[..steps.len().saturating_sub(lost_steps)];
        #[cfg(not(test))]
        let limit = PART;
        #[cfg(test)]
        let limit = self.part.load(Ordering::Relaxed);
        let parts = parts(steps, limit);
        let device = &self.device;
        // SAFETY: the GPU is idle after the wait, and no other thread has the state, so the pools, the events and the
        // fence can be reset. The other handles belong to objects that are alive now, and that wait for the GPU before
        // they free anything. Bindings match the kernels' layouts, as `bind` checks.
        unsafe {
            device.reset_descriptor_pool(state.descriptors, vk::DescriptorPoolResetFlags::empty())?;
            // Also ends a recording that an error cut short.
            device.reset_command_pool(state.commands, vk::CommandPoolResetFlags::empty())?;
            for ((&steps, &commands), &end) in parts.iter().zip(&state.buffers).zip(&state.ends) {
                device.reset_event(end)?;
                self.record(steps, state.descriptors, commands, end)?;
            }
            device.reset_fences(&[state.fence])?;
            state.parts = parts.len();
            for (i, commands) in state.buffers[..parts.len()].chunks(1).enumerate() {
                #[cfg(test)]
                let commands = if i + 1 == lost { &[] } else { commands };
                let fence = if i + 1 == parts.len() { state.fence } else { vk::Fence::null() };
                let submitted =
                    device.queue_submit(state.queue, &[vk::SubmitInfo::default().command_buffers(commands)], fence);
                state.failed = submitted.is_err();
                // The parts before may still run, and nothing will tell when they end.
                let is_lost = submitted == Err(vk::Result::ERROR_DEVICE_LOST);
                state.busy = !is_lost && (submitted.is_ok() || i > 0);
                submitted?;
            }
        }
        state.deadline = Instant::now() + patience;
        #[cfg(test)]
        if let Some(game) = self.game.as_ref().filter(|game| game.load(Ordering::Relaxed) > 0) {
            // One thread submits.
            game.fetch_sub(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Whether the last submission is one that the [`Game`] left no time for.
    #[cfg(test)]
    fn is_starved(&self) -> bool {
        self.game.as_ref().is_some_and(|game| game.load(Ordering::Relaxed) == 0)
    }

    /// # Safety
    /// As for [`Gpu::bind`]. The GPU must not be using `commands` and `end`, nor another thread; both must be this
    /// device's.
    unsafe fn record(
        &self,
        steps: &[Dispatch],
        descriptors: vk::DescriptorPool,
        commands: vk::CommandBuffer,
        end: vk::Event,
    ) -> Result<()> {
        let device = &self.device;
        // SAFETY: by this function's contract, and valid structures. What a barrier says holds for the parts that are
        // submitted after this one, too.
        unsafe {
            device.begin_command_buffer(
                commands,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for step in steps {
                let (compute, layout) = (vk::PipelineBindPoint::COMPUTE, step.kernel.layout);
                let set = self.bind(step, descriptors)?;
                device.cmd_bind_pipeline(commands, compute, step.kernel.pipeline);
                device.cmd_bind_descriptor_sets(commands, compute, layout, 0, &[set], &[]);
                device.cmd_push_constants(commands, layout, vk::ShaderStageFlags::COMPUTE, 0, step.push.bytes());
                let [x, y, z] = step.workgroups;
                device.cmd_dispatch(commands, x, y, z);
                let written =
                    [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::HOST_READ,
                    )];
                device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &written,
                    &[],
                    &[],
                );
            }
            device.cmd_set_event(commands, end, vk::PipelineStageFlags::COMPUTE_SHADER);
            device.end_command_buffer(commands)?;
        }
        Ok(())
    }

    /// Of [`Gpu::lost_steps`] and [`Gpu::lost_part`], for the submission that is being made.
    #[cfg(test)]
    fn next_loss(&self) -> [usize; 2] {
        // One thread submits.
        match self.lose_after.load(Ordering::Relaxed) {
            0 => [&self.lost_steps, &self.lost_part].map(|lost| lost.swap(0, Ordering::Relaxed)),
            after => {
                self.lose_after.store(after - 1, Ordering::Relaxed);
                [0, 0]
            }
        }
    }

    /// Waits for what was submitted, if anything. After a failure, all else fails too.
    pub fn wait(&self) -> Result<()> {
        self.wait_for(&mut self.state())
    }

    fn wait_for(&self, state: &mut State) -> Result<()> {
        check!(!state.failed, "the GPU has stopped working");
        if state.busy {
            let patience = state.deadline.saturating_duration_since(Instant::now()).max(LAST_CHANCE);
            let result = self.wait_for_fence(state, patience);
            // A lost device does nothing any more. Anything else that went wrong says nothing about the work.
            state.busy = !matches!(result, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST));
            state.asks &= state.busy;
            state.late = result == Err(vk::Result::TIMEOUT);
            // SAFETY: the events are this object's own.
            let ended = |&end: &vk::Event| unsafe { self.device.get_event_status(end) } == Ok(true);
            let complete = result.is_ok() && state.ends[..state.parts].iter().all(ended);
            state.failed = !complete;
            result?;
            check!(complete, "the GPU did not finish its work");
        }
        Ok(())
    }

    fn wait_for_fence(&self, state: &State, patience: Duration) -> ash::prelude::VkResult<()> {
        // SAFETY: the fence is this object's own.
        let result = unsafe { self.device.wait_for_fences(&[state.fence], true, patience.as_nanos() as u64) };
        #[cfg(test)]
        let result = if self.is_starved() { Err(vk::Result::TIMEOUT) } else { result };
        result
    }

    /// Whether the GPU gets to this device's work within `patience`, when it has none yet. If not, the question stays
    /// open: another call waits for the same turn, while any memory can be freed.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    pub fn gets_a_turn(&self, patience: Duration) -> Result<bool> {
        let state = &mut *self.state();
        if !state.asks {
            self.wait_for(state)?;
            // The end of an empty part is still something for the GPU to do.
            self.start(state, &[], patience)?;
            state.asks = true;
        }
        if self.wait_for_fence(state, patience) == Err(vk::Result::TIMEOUT) {
            return Ok(false);
        }
        self.wait_for(state).map(|()| true)
    }

    /// Whether the GPU was given up because it took too long, and not because something went wrong.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    pub fn is_late(&self) -> bool {
        self.state().late
    }

    /// Whether it can do no more work, for whatever reason.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    pub fn has_failed(&self) -> bool {
        self.state().failed
    }

    /// Whether it does nothing now that memory is needed for. If so, what was dropped meanwhile is free. Does not wait.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    pub fn is_done(&self) -> bool {
        let state = &mut *self.state();
        self.look_again(state);
        !state.busy || state.asks
    }

    /// Whether it does nothing at all, so that its device can go. Does not wait.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    pub fn is_idle(&self) -> bool {
        let state = &mut *self.state();
        self.look_again(state);
        !state.busy
    }

    /// Bytes of the buffers that were dropped, but that the GPU may still be using.
    #[cfg_attr(not(feature = "chatterbox"), allow(dead_code))]
    pub fn left_bytes(&self) -> usize {
        let size = |left: &Left| if let Left::Buffer { size, .. } = left { *size } else { 0 };
        self.state().left.iter().map(size).sum()
    }

    /// What the GPU was given up on may have come to an end since. Then nothing needs what was dropped.
    fn look_again(&self, state: &mut State) {
        #[cfg(test)]
        if self.is_starved() {
            return;
        }
        if state.busy {
            // SAFETY: the fence is this object's own.
            let status = unsafe { self.device.get_fence_status(state.fence) };
            state.busy = !matches!(status, Ok(true) | Err(vk::Result::ERROR_DEVICE_LOST));
            state.asks &= state.busy;
        }
        if !state.busy {
            // SAFETY: the GPU is done, and whoever had these handles is gone.
            state.left.drain(..).for_each(|left| unsafe { self.destroy(left) });
        }
    }

    /// Destroys what was dropped, now or when the GPU is done.
    ///
    /// # Safety
    /// The handles must be this device's, and nobody else may use them any more.
    unsafe fn give_back(&self, left: Left) {
        if self.may_free() {
            // SAFETY: the GPU is done with what only the caller had, and by this function's contract.
            unsafe { self.destroy(left) };
        } else {
            self.state().left.push(left);
        }
    }

    /// # Safety
    /// The handles must be this device's, and neither the GPU nor anybody else may use them any more.
    unsafe fn destroy(&self, left: Left) {
        let device = &self.device;
        // SAFETY: by this function's contract. Null handles are ignored.
        unsafe {
            match left {
                Left::Buffer { raw, memory, texels, .. } => {
                    if let Some(view) = texels {
                        device.destroy_buffer_view(view, None);
                    }
                    device.destroy_buffer(raw, None);
                    device.free_memory(memory, None);
                }
                Left::Texels(view) => device.destroy_buffer_view(view, None),
                Left::Kernel(pipeline, layout, set) => {
                    device.destroy_pipeline(pipeline, None);
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_descriptor_set_layout(set, None);
                }
            }
        }
        #[cfg(feature = "probes")]
        if let Left::Buffer { allocated, .. } = left {
            ALLOCATED.fetch_sub(allocated, Ordering::Relaxed);
        }
    }

    /// # Safety
    /// The descriptor pool must be this device's, and no other thread be using it.
    unsafe fn bind(&self, step: &Dispatch, descriptors: vk::DescriptorPool) -> Result<vk::DescriptorSet> {
        let kernel = step.kernel;
        check!(step.bindings.iter().map(Binding::kind).eq(kernel.kinds.iter().copied()), "wrong bindings");
        let layouts = [kernel.set];
        let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(descriptors).set_layouts(&layouts);
        // SAFETY: a valid structure with live handles, and by this function's contract.
        let set = unsafe { self.device.allocate_descriptor_sets(&info) }?[0];
        for (i, binding) in (0..).zip(&step.bindings) {
            let write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i);
            let storage = |buffer: &Buffer, part: Range<usize>| {
                let info = vk::DescriptorBufferInfo::default().buffer(buffer.raw);
                [info.offset(part.start as u64).range(part.len() as u64)]
            };
            let texels = |view| {
                let views = [view];
                let write = write.descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER).texel_buffer_view(&views);
                // SAFETY: the set is new, so not in use, and the view is alive.
                unsafe { self.device.update_descriptor_sets(&[write], &[]) };
            };
            let buffers = match binding {
                Binding::Texels(part) => {
                    texels(part.raw);
                    continue;
                }
                Binding::AllTexels(buffer) => {
                    texels(buffer.texels.ok_or_else(|| Error::new("a buffer without texels"))?);
                    continue;
                }
                Binding::Storage(buffer, part) => {
                    check!(part.end <= buffer.size && part.start % ALIGNMENT == 0, "bad part of a buffer");
                    storage(buffer, part.clone())
                }
                Binding::AllStorage(buffer) => storage(buffer, 0..buffer.size),
            };
            let write = write.descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffers);
            // SAFETY: as above.
            unsafe { self.device.update_descriptor_sets(&[write], &[]) };
        }
        Ok(set)
    }

    /// Waits for the GPU. False if it is still not done, and may go on using its memory. If true, it has no use any more
    /// for what the caller alone has access to: other threads may give it new work, but not with that.
    fn may_free(&self) -> bool {
        let state = &mut *self.state();
        if state.asks {
            return true;
        }
        if self.wait_for(state).is_err() {
            self.look_again(state);
        }
        !state.busy
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let is_free = self.may_free() && {
            // An open question for a turn needs the device, although nothing else.
            let state = &mut *self.state();
            self.look_again(state);
            !state.busy
        };
        if is_free {
            // SAFETY: the GPU is idle, and whatever was made from this device held an `Arc` to it, so is gone.
            unsafe {
                self.destroy_device();
                self.instance.destroy_instance(None);
            }
        }
    }
}

impl Candidate {
    /// # Safety
    /// `device` must come from `instance`.
    unsafe fn check(instance: &ash::Instance, device: vk::PhysicalDevice) -> Option<Self> {
        let mut subgroups = vk::PhysicalDeviceSubgroupProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroups);
        let mut storage = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut halves = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        // Incomplete implementations, as on Macs, may lack events.
        let mut portability = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
        // SAFETY: by this function's contract; the version and extension are checked before what depends on them.
        let (family, limits, low_priority) = unsafe {
            let base = instance.get_physical_device_properties(device);
            let extensions = instance.enumerate_device_extension_properties(device).ok()?;
            let has = |name: &CStr| extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
            // A software renderer is slower than this crate's own CPU code.
            if base.api_version < vk::API_VERSION_1_1
                || base.device_type == vk::PhysicalDeviceType::CPU
                || base.device_name_as_c_str().is_ok_and(names_a_software_renderer)
                || !has(ash::khr::shader_float16_int8::NAME)
            {
                return None;
            }
            instance.get_physical_device_properties2(device, &mut properties);
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut storage).push_next(&mut halves);
            if cfg!(target_vendor = "apple") {
                features = features.push_next(&mut portability);
            }
            instance.get_physical_device_features2(device, &mut features);
            let families = instance.get_physical_device_queue_family_properties(device);
            let family = families.iter().position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))?;
            (family as u32, base.limits, low_priority_extension(has))
        };
        let usable = storage.storage_buffer16_bit_access == vk::TRUE
            && halves.shader_float16 == vk::TRUE
            && (portability.events == vk::TRUE || !cfg!(target_vendor = "apple"))
            && subgroups.supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
            && subgroups.supported_operations.contains(vk::SubgroupFeatureFlags::ARITHMETIC);
        usable.then_some(Self { device, family, limits, low_priority })
    }
}

/// The extension with which a queue can have a low priority. Older drivers have it by its first name.
fn low_priority_extension(offers: impl Fn(&CStr) -> bool) -> Option<&'static CStr> {
    [ash::khr::global_priority::NAME, ash::ext::global_priority::NAME].into_iter().find(|name| offers(name))
}

/// Creates something with this extension, or without it if that fails: a driver may offer priorities and refuse one.
fn or_without<'a, T>(
    extension: Option<&'a CStr>,
    create: impl Fn(Option<&'a CStr>) -> ash::prelude::VkResult<T>,
) -> ash::prelude::VkResult<T> {
    create(extension).or_else(|error| if extension.is_some() { create(None) } else { Err(error) })
}

/// Whether this is Mesa's or Google's software renderer. Android's emulator passes them off as a virtual GPU, with
/// their name in its own: `Goldfish GFXStream (llvmpipe (LLVM 21.1.8, 128 bits))`.
fn names_a_software_renderer(device: &CStr) -> bool {
    let name = device.to_string_lossy().to_lowercase();
    ["llvmpipe", "lavapipe", "swiftshader"].iter().any(|renderer| name.contains(renderer))
}

impl Buffer {
    pub fn size(&self) -> usize {
        self.size
    }

    /// Halves in a part of it, given in bytes.
    pub fn texels(self: &Arc<Self>, part: Range<usize>) -> Result<Texels> {
        check!(part.end <= self.size && self.texels.is_some(), "not a part of the texels");
        Ok(Texels { raw: self.gpu.view(self.raw, part)?, buffer: Arc::clone(self) })
    }

    /// The contents as single-precision numbers, once the GPU is done with them. Empty if only the GPU can see them,
    /// or if it hangs. Borrows the buffer for writing, so that nobody can have the GPU use it meanwhile.
    pub fn singles(&mut self) -> &[f32] {
        let len = if self.host.is_null() || !self.gpu.may_free() { 0 } else { self.size / 4 };
        let start = if len == 0 { std::ptr::dangling() } else { self.host.cast_const().cast() };
        // SAFETY: mapped, `size` bytes long and aligned to more than 4 for as long as the buffer lives. Any bits
        // are valid, new memory included. The GPU is done with this buffer, and cannot be given it while the slice
        // borrows it.
        unsafe { std::slice::from_raw_parts(start, len) }
    }

    /// The contents as single-precision numbers, to write.
    pub fn singles_mut(&mut self) -> &mut [f32] {
        let len = self.singles().len();
        let start = if len == 0 { std::ptr::dangling_mut() } else { self.host.cast() };
        // SAFETY: as in `singles`, and exclusive like the borrow of `self`.
        unsafe { std::slice::from_raw_parts_mut(start, len) }
    }

    /// Makes the first `len` single-precision numbers invalid. The next submission must write all of them that are read
    /// afterwards. If it comes back as finished without having done so, what is still invalid gives it away.
    pub fn invalidate(&mut self, len: usize) {
        self.singles_mut().iter_mut().take(len).for_each(|x| *x = f32::NAN);
    }

    /// The contents in pieces of 16 bits, once the GPU is done with them, although others can use the buffer.
    #[cfg(all(test, feature = "chatterbox"))]
    pub fn for_tests(&self) -> Vec<u16> {
        assert!(!self.host.is_null() && self.gpu.may_free());
        // SAFETY: mapped, and `size` bytes long. The GPU is done, and the tests that share it have their own buffers.
        unsafe { std::slice::from_raw_parts(self.host.cast_const().cast(), self.size / 2) }.to_vec()
    }

    /// The contents as half-precision numbers, to write.
    pub fn halves_mut(&mut self) -> &mut [u16] {
        let singles = self.singles_mut();
        // SAFETY: the same memory, seen as twice as many numbers with half the size and alignment.
        unsafe { std::slice::from_raw_parts_mut(singles.as_mut_ptr().cast(), 2 * singles.len()) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let left = Left::Buffer {
            raw: self.raw,
            memory: self.memory,
            texels: self.texels,
            size: self.size,
            #[cfg(feature = "probes")]
            allocated: self.allocated,
        };
        // SAFETY: these handles are this buffer's own.
        unsafe { self.gpu.give_back(left) };
    }
}

impl Drop for Texels {
    fn drop(&mut self) {
        // SAFETY: the view is this object's own.
        unsafe { self.buffer.gpu.give_back(Left::Texels(self.raw)) };
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: these handles are this kernel's own.
        unsafe { self.gpu.give_back(Left::Kernel(self.pipeline, self.layout, self.set)) };
    }
}

impl Kind {
    fn descriptor(self) -> vk::DescriptorType {
        match self {
            Self::Texels => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            Self::Storage => vk::DescriptorType::STORAGE_BUFFER,
        }
    }
}

impl Binding<'_> {
    fn kind(&self) -> Kind {
        match self {
            Self::Texels(_) | Self::AllTexels(_) => Kind::Texels,
            Self::Storage(..) | Self::AllStorage(_) => Kind::Storage,
        }
    }
}

impl Dispatch<'_> {
    /// Roughly in proportion to the time it takes.
    fn work(&self) -> u64 {
        /// What an element costs besides, for the memory that it moves.
        const ELEMENT: u64 = 8;
        self.push.len as u64 * self.push.outputs as u64 * (self.products as u64 + ELEMENT)
    }
}

/// Cuts a list into parts of at most `limit` where possible, and at most [`MAX_PARTS`].
fn parts<'a, 'b>(steps: &'a [Dispatch<'b>], limit: u64) -> Vec<&'a [Dispatch<'b>]> {
    let total: u64 = steps.iter().map(Dispatch::work).sum();
    // Two neighbours together have more than the limit, so that this leaves room for all.
    let limit = limit.max(total.div_ceil(MAX_PARTS as u64 / 2 - 1));
    let (mut parts, mut start, mut work) = (Vec::new(), 0, 0);
    for (i, step) in steps.iter().enumerate() {
        if i > start && work + step.work() > limit {
            parts.push(&steps[start..i]);
            (start, work) = (i, 0);
        }
        work += step.work();
    }
    // Also if there is nothing to do.
    parts.push(&steps[start..]);
    parts
}

impl Push {
    fn bytes(&self) -> &[u8] {
        // SAFETY: thirteen fields of four bytes, so no padding.
        unsafe { std::slice::from_raw_parts(std::ptr::from_ref(self).cast(), size_of::<Self>()) }
    }
}

#[cfg(test)]
mod tests {
    use super::super::HALO;
    use super::*;

    fn gpu() -> Option<Arc<Gpu>> {
        let gpu = Gpu::open(Priority::Normal);
        assert!(gpu.is_ok() || std::env::var_os("BB_REQUIRE_GPU").is_none());
        gpu.inspect_err(|error| eprintln!("skipped: {error}")).ok()
    }

    #[test]
    fn knows_a_software_renderer_by_its_name() {
        for name in [c"Goldfish GFXStream (llvmpipe (LLVM 21.1.8, 128 bits))", c"SwiftShader Device (LLVM 16.0.0)"] {
            assert!(names_a_software_renderer(name), "{name:?}");
        }
        for name in [c"Adreno (TM) 830", c"Mali-G715", c"Goldfish GFXStream (Apple M5)", c""] {
            assert!(!names_a_software_renderer(name), "{name:?}");
        }
    }

    #[test]
    fn low_priority_has_two_names_and_may_be_missing() {
        let find = |offered: &[&CStr]| low_priority_extension(|name| offered.contains(&name));
        let [new, old] = [c"VK_KHR_global_priority", c"VK_EXT_global_priority"];
        assert_eq!(find(&[c"VK_KHR_swapchain", old, new]), Some(new));
        assert_eq!(find(&[c"VK_KHR_swapchain", old]), Some(old));
        assert_eq!(find(&[c"VK_KHR_swapchain"]), None);
    }

    #[test]
    fn a_refused_priority_does_not_cost_the_gpu() {
        let refused = Err(vk::Result::ERROR_NOT_PERMITTED_KHR);
        let name = Some(c"VK_KHR_global_priority");
        assert_eq!(or_without(name, |low| if low.is_some() { refused } else { Ok(1) }), Ok(1));
        assert_eq!(or_without(name, Ok::<_, vk::Result>), Ok(name), "not refused");
        assert_eq!(or_without::<i32>(name, |_| refused), refused);
        let calls = std::cell::Cell::new(0);
        let failing = |_: Option<_>| {
            calls.set(calls.get() + 1);
            refused
        };
        assert_eq!((or_without::<i32>(None, failing), calls.get()), (refused, 1), "nothing else to try");
    }

    #[test]
    fn work_of_low_priority_gets_done() {
        let _shared = crate::accel::tests::share_gpu();
        if gpu().is_none() {
            return;
        }
        let gpu = Gpu::open(Priority::Low).unwrap();
        let kernel = average(&gpu);
        let mut a = gpu.buffer(66 * 16, Placement::Upload, false).unwrap();
        a.singles_mut().fill(-3.0);
        let mut out = gpu.buffer(66 * 16, Placement::Readback, false).unwrap();
        let all = Binding::AllStorage;
        gpu.submit(&[step(&kernel, vec![all(&a), all(&a), all(&a), all(&out)])], PATIENCE).unwrap();
        gpu.wait().unwrap();
        assert_eq!(out.singles()[4 * HALO], -1.5);
    }

    #[test]
    fn a_turn_that_never_comes_holds_no_memory() {
        let _shared = crate::accel::tests::share_gpu();
        if gpu().is_none() {
            return;
        }
        let game = Game::new(1.into());
        GAME.set(Some(Arc::clone(&game)));
        let gpu = Gpu::open(Priority::Low).unwrap();
        assert!(gpu.priority() == Priority::Low);
        let buffer = Arc::new(gpu.buffer(4096, Placement::Upload, false).unwrap());
        for _ in 0..2 {
            assert!(!gpu.gets_a_turn(Duration::from_millis(1)).unwrap());
            assert!(gpu.is_done() && gpu.may_free() && !gpu.is_late());
        }
        drop(buffer);
        assert!(gpu.state().left.is_empty());
        // The turn comes when nobody waits for it. What follows is work again, and not another question.
        let other = Gpu::open(Priority::Low).unwrap();
        assert!(!other.gets_a_turn(Duration::ZERO).unwrap());
        // The game is over: the same question gets its answer, and then there can be work.
        game.store(usize::MAX, Ordering::Relaxed);
        for _ in 0..2 {
            assert!(gpu.gets_a_turn(PATIENCE).unwrap());
        }
        std::thread::sleep(Duration::from_millis(100));
        assert!(other.is_done() && !other.state().asks && !other.state().busy);
        other.state().asks = true;
        other.submit(&[], PATIENCE).unwrap();
        assert!(!other.state().asks);
        gpu.submit(&[], PATIENCE).unwrap();
        gpu.wait().unwrap();
        // Work that is given up does need its memory, until it is done after all.
        game.store(1, Ordering::Relaxed);
        gpu.submit(&[], Duration::ZERO).unwrap();
        assert!(gpu.wait().is_err() && gpu.is_late() && !gpu.is_done());
        assert!(gpu.gets_a_turn(PATIENCE).is_err());
        game.store(usize::MAX, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(100));
        assert!(gpu.is_done() && gpu.wait().is_err());
    }

    const PATIENCE: Duration = Duration::from_secs(5);
    const KINDS: [Kind; 4] = [Kind::Storage; 4];

    /// Averages the first two buffers into the last.
    fn average(gpu: &Arc<Gpu>) -> Kernel {
        gpu.kernel(include_bytes!("shaders/average.spv"), &KINDS, &[]).unwrap()
    }

    fn step<'a>(kernel: &'a Kernel, bindings: Vec<Binding<'a>>) -> Dispatch<'a> {
        // Two time steps of one group of channels.
        let push = Push { len: 2, stride: 66, outputs: 1, slope: 0.5, ..Push::default() };
        Dispatch { kernel, bindings, push, workgroups: [2, 1, 1], products: 0 }
    }

    #[test]
    fn bad_sizes_are_errors() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        for placement in [Placement::Device, Placement::Upload, Placement::Readback] {
            assert!(gpu.buffer(0, placement, false).is_err());
            assert!(gpu.buffer(usize::MAX, placement, false).is_err());
            let most = gpu.max_range / 16;
            assert!(gpu.fits_singles(most) && !gpu.fits_singles(most + 1));
            assert!(gpu.buffer(16 * (most + 1), placement, false).is_err());
        }
        let plain = Arc::new(gpu.buffer(1024, Placement::Device, false).unwrap());
        assert!(plain.texels(0..64).is_err(), "made without texels");
        let texels = Arc::new(gpu.buffer(1024, Placement::Device, true).unwrap());
        assert!(texels.texels(512..2048).is_err());
        assert!(texels.texels(512..1024).is_ok());
    }

    #[test]
    fn only_the_gpu_sees_device_buffers() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let mut buffer = gpu.buffer(1024, Placement::Device, false).unwrap();
        assert!(buffer.singles().is_empty() && buffer.singles_mut().is_empty() && buffer.halves_mut().is_empty());
        let mut buffer = gpu.buffer(1024, Placement::Upload, false).unwrap();
        assert_eq!((buffer.singles().len(), buffer.singles_mut().len(), buffer.halves_mut().len()), (256, 256, 512));
    }

    #[test]
    fn wrong_bindings_are_errors_and_right_ones_work_afterwards() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let kernel = average(&gpu);
        let submit = |steps: &[Dispatch]| gpu.submit(steps, PATIENCE);
        let mut a = gpu.buffer(66 * 16, Placement::Upload, false).unwrap();
        a.singles_mut().fill(-3.0);
        let texels = gpu.buffer(66 * 16, Placement::Upload, true).unwrap();
        let mut out = gpu.buffer(66 * 16, Placement::Readback, false).unwrap();
        let all = Binding::AllStorage;
        assert!(submit(&[step(&kernel, vec![all(&a), all(&a), all(&a)])]).is_err(), "too few");
        assert!(
            submit(&[step(&kernel, vec![all(&a), all(&a), all(&a), Binding::AllTexels(&texels)])]).is_err(),
            "kind"
        );
        assert!(submit(&[step(&kernel, vec![all(&a), all(&a), all(&a), Binding::Storage(&out, 4..64)])]).is_err());
        assert!(submit(&[step(&kernel, vec![all(&a), all(&a), all(&a), Binding::Storage(&out, 0..4096)])]).is_err());
        let many = || (0..=MAX_DISPATCHES).map(|_| step(&kernel, vec![all(&a), all(&a), all(&a), all(&out)]));
        assert!(submit(&many().collect::<Vec<_>>()).is_err(), "too many");
        submit(&many().skip(1).collect::<Vec<_>>()).unwrap();
        // Zeros in the halo, the leaky average inside.
        let values = out.singles();
        let (start, end) = (4 * HALO, 4 * (HALO + 2));
        assert_eq!((values[start - 1], values[start], values[end - 1], values[end]), (0.0, -1.5, -1.5, 0.0));
    }

    #[test]
    fn long_lists_are_cut_into_short_parts() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let kernel = average(&gpu);
        let cut = |works: &[i32], limit| -> Vec<usize> {
            // An element of the output is worth 8.
            let push = |&work: &i32| Push { len: work / 8, outputs: 1, ..Push::default() };
            let steps: Vec<_> =
                works.iter().map(|work| Dispatch { push: push(work), ..step(&kernel, vec![]) }).collect();
            parts(&steps, limit).iter().map(|part| part.len()).collect()
        };
        assert_eq!(cut(&[], 100), [0]);
        assert_eq!(cut(&[80], 100), [1]);
        assert_eq!(cut(&[40, 40, 16, 8], 100), [3, 1]);
        assert_eq!(cut(&[800, 8, 800, 800, 8, 8], 100), [1, 1, 1, 1, 2], "single steps stay whole");
        assert_eq!(cut(&[80; 7], u64::MAX), [7]);
        for works in [vec![80; 256], [800, 8].repeat(128), [8, 8, 8, 8000].repeat(64)] {
            let parts = cut(&works, 1);
            assert!((10..=MAX_PARTS).contains(&parts.len()) && parts.iter().sum::<usize>() == 256, "{parts:?}");
        }
    }

    #[test]
    fn a_hang_ends_the_wait_and_nothing_in_use_is_freed() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let kernel = average(&gpu);
        let mut buffer = gpu.buffer(66 * 16, Placement::Upload, false).unwrap();
        // Waiting for a fence that nobody will signal looks just like a hang.
        gpu.state().busy = true;
        gpu.state().deadline = Instant::now() + Duration::from_millis(200);
        let start = Instant::now();
        assert!(gpu.wait().is_err());
        let waited = start.elapsed();
        assert!((150..2000).contains(&waited.as_millis()), "{waited:?}");
        let start = Instant::now();
        assert!(gpu.wait().is_err() && gpu.submit(&[], PATIENCE).is_err());
        assert!(buffer.singles().is_empty() && buffer.halves_mut().is_empty());
        assert!(!gpu.may_free());
        drop((kernel, buffer));
        assert!(start.elapsed().as_millis() < 100, "waits only once");

        // That the drops freed nothing, only the validation layer can tell. The device must outlive what they left.
        assert_eq!(gpu.left_bytes(), 66 * 16);
        assert_eq!(gpu.state().left.len(), 2);

        // As if it had finished after all.
        gpu.state().busy = false;
        assert!(gpu.may_free() && gpu.wait().is_err(), "can be freed, but not used");
        assert!(gpu.state().left.is_empty());
    }

    #[test]
    fn threads_can_share_a_gpu() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let kernel = average(&gpu);
        std::thread::scope(|scope| {
            for i in 1..=4 {
                let (gpu, kernel) = (&gpu, &kernel);
                scope.spawn(move || {
                    for round in 1..=50 {
                        let value = (i * round) as f32;
                        let mut a = gpu.buffer(66 * 16, Placement::Upload, false).unwrap();
                        a.singles_mut().fill(value);
                        let mut out = gpu.buffer(66 * 16, Placement::Readback, false).unwrap();
                        let all = Binding::AllStorage;
                        gpu.submit(&[step(kernel, vec![all(&a), all(&a), all(&a), all(&out)])], PATIENCE).unwrap();
                        assert_eq!(out.singles()[4 * HALO..4 * (HALO + 2)], [value; 8]);
                    }
                });
            }
        });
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
    fn everything_is_freed() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        let kernel = average(&gpu);
        let buffer = Arc::new(gpu.buffer(4096, Placement::Upload, true).unwrap());
        let texels = buffer.texels(0..2048).unwrap();
        let storage = || Binding::AllStorage(&buffer);
        gpu.submit(&[step(&kernel, vec![storage(), storage(), storage(), storage()])], PATIENCE).unwrap();
        let (alive, shared) = (Arc::downgrade(&gpu), Arc::downgrade(&buffer));
        drop((gpu, kernel, buffer));
        assert!(shared.strong_count() == 1 && alive.strong_count() == 1, "the texels need both");
        drop(texels);
        assert_eq!((shared.strong_count(), alive.strong_count()), (0, 0));
    }

    #[test]
    fn waiting_for_nothing_returns_at_once() {
        let _shared = crate::accel::tests::share_gpu();
        let Some(gpu) = gpu() else { return };
        gpu.wait().unwrap();
        gpu.submit(&[], PATIENCE).unwrap();
        gpu.wait().unwrap();
        gpu.wait().unwrap();
    }
}
