// A minimal fork-join pool: parallel_for(n, fn) runs fn(i) for i in [0, n) on the caller plus workers.
// Workers spin briefly before sleeping, which matters for the many small parallel regions per utterance.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace bb {

class ThreadPool {
 public:
  explicit ThreadPool(int n_threads);  // throws if a thread cannot be started (nothing is leaked)
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  int size() const { return (int)workers_.size() + 1; }
  // fn(i) for i in [0, n); returns when all are done. Not reentrant. An exception thrown by fn is rethrown
  // here after every worker has left the job (the first one wins; the remaining tasks are skipped).
  void parallel_for(int n, const std::function<void(int)>& fn);
  // Pin worker w to cpus[w % n] (Linux/Android). The calling thread is not touched. Returns false if the OS
  // refused any pin. An empty list un-pins nothing and returns true.
  bool pin(const std::vector<int>& cpus);

 private:
  void worker(int id);
  void run_tasks();
  void stop_workers();
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_;
  const std::function<void(int)>* fn_ = nullptr;
  int n_ = 0;
  std::atomic<int> next_{0};
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> checked_in_{0};
  std::atomic<bool> stop_{false};
  std::atomic<bool> failed_{false};
  std::exception_ptr error_;
  std::mutex err_mu_;
  // pinning: workers re-pin when pin_gen_ moves
  std::vector<int> pin_;
  std::atomic<uint64_t> pin_gen_{0};
  std::atomic<int> pin_failures_{0};
};

}  // namespace bb
