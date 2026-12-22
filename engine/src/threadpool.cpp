#include "threadpool.h"

#include <chrono>
#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

namespace kt {

static bool pin_self(int cpu) {
#if defined(__linux__) || defined(__ANDROID__)
  if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  return sched_setaffinity(0, sizeof(set), &set) == 0;
#else
  (void)cpu;
  return true;
#endif
}

// Short busy wait, then yield, so an oversubscribed device (more threads than free cores) still progresses.
template <class Pred>
static void spin_until(Pred done) {
  for (int i = 0; !done(); ++i) {
    if (i > 2000) std::this_thread::yield();
  }
}

ThreadPool::ThreadPool(int n_threads) {
  if (n_threads < 1) n_threads = 1;
  try {
    for (int i = 1; i < n_threads; ++i) workers_.emplace_back([this, i] { worker(i); });
  } catch (...) {
    stop_workers();  // join the ones already running, then report
    throw;
  }
}

void ThreadPool::stop_workers() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
    gen_.fetch_add(1);
  }
  cv_.notify_all();
  for (auto& t : workers_)
    if (t.joinable()) t.join();
  workers_.clear();
}

ThreadPool::~ThreadPool() { stop_workers(); }

bool ThreadPool::pin(const std::vector<int>& cpus) {
  if (cpus.empty() || workers_.empty()) return true;
  pin_ = cpus;
  pin_failures_ = 0;
  pin_gen_.fetch_add(1);
  parallel_for(size(), [](int) {});  // every worker wakes and re-pins before checking in
  return pin_failures_.load() == 0;
}

void ThreadPool::run_tasks() {
  for (;;) {
    if (failed_.load(std::memory_order_relaxed)) break;
    int i = next_.fetch_add(1, std::memory_order_relaxed);
    if (i >= n_) break;
    try {
      (*fn_)(i);
    } catch (...) {
      std::lock_guard<std::mutex> lk(err_mu_);
      if (!error_) error_ = std::current_exception();
      failed_ = true;
    }
  }
}

void ThreadPool::worker(int id) {
  uint64_t seen = 0, pinned_gen = 0;
  for (;;) {
    auto t0 = std::chrono::steady_clock::now();
    while (gen_.load(std::memory_order_acquire) == seen) {
      if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(200)) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gen_.load() != seen; });
        break;
      }
    }
    seen = gen_.load(std::memory_order_acquire);
    if (stop_) return;
    uint64_t pg = pin_gen_.load(std::memory_order_acquire);
    if (pg != pinned_gen) {
      if (!pin_self(pin_[(size_t)(id - 1) % pin_.size()])) pin_failures_.fetch_add(1);
      pinned_gen = pg;
    }
    run_tasks();
    checked_in_.fetch_add(1, std::memory_order_acq_rel);
  }
}

void ThreadPool::parallel_for(int n, const std::function<void(int)>& fn) {
  if (n <= 0) return;
  if (workers_.empty() || n == 1) {
    for (int i = 0; i < n; ++i) fn(i);
    return;
  }
  fn_ = &fn;
  n_ = n;
  next_.store(0);
  checked_in_.store(0);
  failed_ = false;
  error_ = nullptr;
  {
    std::lock_guard<std::mutex> lk(mu_);
    gen_.fetch_add(1, std::memory_order_acq_rel);
  }
  cv_.notify_all();
  run_tasks();
  // Every worker checks in for every job, so none can still be inside run_tasks (or wake late into the next
  // job) after we return, and fn stays alive while anyone may call it.
  const int nw = (int)workers_.size();
  spin_until([&] { return checked_in_.load(std::memory_order_acquire) >= nw; });
  if (error_) std::rethrow_exception(error_);
}

}  // namespace kt
