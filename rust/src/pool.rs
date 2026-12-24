//! A small fork-join thread pool.
//!
//! One utterance runs through a few hundred short parallel regions, so handing out work has to cost
//! microseconds: workers spin briefly for the next job before they go to sleep.
use crate::error::{Error, Result};
use crate::tensor::{Element, Tensor};
use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// How long an idle worker spins before sleeping.
const SPIN: Duration = Duration::from_micros(200);

/// Tensors with fewer elements than this are not worth waking other threads for.
const MIN_PARALLEL_ELEMENTS: usize = 32_768;

type Task<'a> = dyn Fn(usize) + Sync + 'a;

#[derive(Clone, Copy)]
struct Job {
    task: *const Task<'static>,
    count: usize,
}

struct Shared {
    /// The current job. The caller writes it while all workers are idle, then publishes it through `epoch`.
    job: UnsafeCell<Option<Job>>,
    /// Counts jobs; a worker that sees it change has work to do.
    epoch: AtomicU64,
    next_index: AtomicUsize,
    /// Workers done with the current job.
    finished: AtomicUsize,
    stop: AtomicBool,
    panicked: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    affinity: Mutex<Affinity>,
    sleep: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `job` is the only field that is not `Sync` by itself. It is written only while every worker has
// finished the previous job, and read only after `epoch` moved.
unsafe impl Sync for Shared {}
// SAFETY: the raw pointer in `job` refers to a `Sync` closure.
unsafe impl Send for Shared {}

#[derive(Default)]
struct Affinity {
    cpus: Vec<usize>,
    version: u64,
    refused: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing here can be left half-updated by a panic.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn run_tasks(&self, task: &Task, count: usize) {
        while !self.panicked.load(Ordering::Relaxed) {
            let index = self.next_index.fetch_add(1, Ordering::Relaxed);
            if index >= count {
                break;
            }
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| task(index))) {
                match &mut *lock(&self.panic) {
                    // Dropping a payload could panic again, here where nothing catches it.
                    Some(_) => std::mem::forget(payload),
                    first => *first = Some(payload),
                }
                self.panicked.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Waits for `epoch` to move past `seen`, and returns its new value.
    fn next_epoch(&self, seen: u64) -> u64 {
        let start = Instant::now();
        while start.elapsed() < SPIN {
            let epoch = self.epoch.load(Ordering::Acquire);
            if epoch != seen {
                return epoch;
            }
            std::hint::spin_loop();
        }
        let guard = self
            .wake
            .wait_while(lock(&self.sleep), |()| self.epoch.load(Ordering::Acquire) == seen)
            .unwrap_or_else(PoisonError::into_inner);
        drop(guard);
        self.epoch.load(Ordering::Acquire)
    }

    fn work(&self, id: usize) {
        let (mut epoch, mut pinned) = (0, 0);
        loop {
            epoch = self.next_epoch(epoch);
            if self.stop.load(Ordering::Acquire) {
                return;
            }
            self.follow_affinity(id, &mut pinned);
            // SAFETY: published by `epoch`; the caller does not touch it until every worker has finished.
            if let Some(job) = unsafe { *self.job.get() } {
                // SAFETY: the caller keeps the closure alive until every worker has finished.
                self.run_tasks(unsafe { &*job.task }, job.count);
            }
            self.finished.fetch_add(1, Ordering::Release);
        }
    }

    fn follow_affinity(&self, id: usize, pinned: &mut u64) {
        let mut affinity = lock(&self.affinity);
        if affinity.version != *pinned {
            *pinned = affinity.version;
            let cpu = affinity.cpus[id % affinity.cpus.len()];
            affinity.refused |= !crate::cpu::pin_current_thread(cpu);
        }
    }

    fn publish(&self) {
        // Under the lock, so that a worker about to sleep cannot miss it.
        let _guard = lock(&self.sleep);
        self.epoch.fetch_add(1, Ordering::Release);
        self.wake.notify_all();
    }
}

/// Runs indexed tasks on the calling thread and a fixed set of workers.
pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    /// A pool of `threads` threads, counting the caller's.
    pub fn new(threads: usize) -> Result<Self> {
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(None),
            epoch: AtomicU64::new(0),
            next_index: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            panic: Mutex::new(None),
            affinity: Mutex::default(),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        // Built first and filled in place: if a thread cannot start, dropping the pool joins the others.
        let mut pool = Self { shared, workers: Vec::new() };
        for id in 1..threads {
            let shared = Arc::clone(&pool.shared);
            let worker = std::thread::Builder::new()
                .name(format!("bokbok-{id}"))
                .spawn(move || shared.work(id - 1))
                .map_err(|e| Error::new(format!("cannot start a worker thread: {e}")))?;
            pool.workers.push(worker);
        }
        Ok(pool)
    }

    /// Threads that take part in a job, counting the caller's.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Pins worker `i` to `cpus[i % cpus.len()]`; the calling thread is left alone. Returns whether the system
    /// accepted (always, on systems without CPU pinning).
    pub fn pin(&mut self, cpus: &[usize]) -> bool {
        if cpus.is_empty() || self.workers.is_empty() {
            return true;
        }
        {
            let mut affinity = lock(&self.shared.affinity);
            affinity.cpus = cpus.to_vec();
            affinity.version += 1;
            affinity.refused = false;
        }
        // Each worker applies the change before it takes part in the next job.
        self.fork_join(self.threads(), &|_| ());
        !lock(&self.shared.affinity).refused
    }

    /// Calls `task(i)` for every `i` in `0..count`, in any order and on any thread, and waits for all of them.
    ///
    /// # Panics
    /// If a task panics, the rest are skipped and the panic continues here. The pool stays usable.
    pub fn for_each(&mut self, count: usize, task: impl Fn(usize) + Sync) {
        if self.workers.is_empty() || count <= 1 {
            (0..count).for_each(task);
        } else {
            self.fork_join(count, &task);
        }
    }

    /// Calls `task(i, item)` for every item, in parallel.
    pub fn for_each_mut<T: Send>(&mut self, items: &mut [T], task: impl Fn(usize, &mut T) + Sync) {
        // The locks are never contended, since each index is handed out once; they are what lets safe code
        // give a `&mut` to another thread, for a few nanoseconds per item.
        let items: Vec<_> = items.iter_mut().map(Mutex::new).collect();
        self.for_each(items.len(), |i| task(i, &mut lock(&items[i])));
    }

    /// Calls `task(c, row)` for every row of `tensor`, in parallel if the tensor is large enough to gain.
    pub fn for_each_row<T: Element>(&mut self, tensor: &mut Tensor<T>, task: impl Fn(usize, &mut [T]) + Sync) {
        if tensor.channels() * tensor.len() < MIN_PARALLEL_ELEMENTS || self.workers.is_empty() {
            tensor.rows_mut().enumerate().for_each(|(c, row)| task(c, row));
        } else {
            let mut rows: Vec<_> = tensor.rows_mut().collect();
            self.for_each_mut(&mut rows, |c, row| task(c, row));
        }
    }

    // `&mut self`: one job at a time, and never from inside a task.
    fn fork_join<'a>(&mut self, count: usize, task: &'a Task<'a>) {
        let shared = &*self.shared;
        // SAFETY: only the lifetime changes. No worker uses the task after it reports `finished`, and this
        // function does not return before all of them have.
        let task_static = unsafe { std::mem::transmute::<&'a Task<'a>, &'static Task<'static>>(task) };
        // SAFETY: every worker has finished the previous job, so nobody is reading.
        unsafe { *shared.job.get() = Some(Job { task: task_static, count }) };
        shared.next_index.store(0, Ordering::Relaxed);
        shared.finished.store(0, Ordering::Relaxed);
        shared.panicked.store(false, Ordering::Relaxed);
        shared.publish();
        shared.run_tasks(task, count);
        let mut spins = 0;
        while shared.finished.load(Ordering::Acquire) < self.workers.len() {
            // Yield eventually, so a device with fewer free cores than threads still makes progress.
            if spins < 2000 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        if let Some(payload) = lock(&shared.panic).take() {
            resume_unwind(payload);
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.publish();
        for worker in self.workers.drain(..) {
            // Workers catch task panics, so a join error would carry nothing new.
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_exactly_once() {
        let mut pool = ThreadPool::new(4).unwrap();
        for round in 0..2000 {
            let mut hits = vec![0; 1 + round % 37];
            pool.for_each_mut(&mut hits, |i, hit| *hit += i + 1);
            assert!(hits.iter().enumerate().all(|(i, &h)| h == i + 1));
        }
    }

    #[test]
    fn a_panicking_task_reaches_the_caller_and_leaves_the_pool_usable() {
        let mut pool = ThreadPool::new(4).unwrap();
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.for_each(64, |i| assert_ne!(i, 37, "boom"));
        }));
        assert!(result.is_err());
        let sum = AtomicUsize::new(0);
        pool.for_each(100, |i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.into_inner(), 4950);
    }
}
