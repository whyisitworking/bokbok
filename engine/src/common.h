// Shared types: activation tensors with zero halos, a reusing scratch allocator, small helpers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace kt {

[[noreturn]] void fail(const std::string& msg);
#define KT_CHECK(cond, msg)                                    \
  do {                                                         \
    if (!(cond)) ::kt::fail(std::string(msg) + " (" #cond ")"); \
  } while (0)

// Activations are channel-major: element (c, t) lives at p[c * ld + t]. Every row carries PAD floats of
// halo on both sides, so convolutions read x[t + k*d - pad] without bounds checks. The left halo is always
// zero; the right halo is zero too (kernels only write [0, L)), and is wide enough for a full micro-tile
// overrun. Halos are zeroed when a tensor is allocated.
constexpr int PAD = 64;

struct Act {
  float* p = nullptr;  // element (0, 0)
  int C = 0, L = 0, ld = 0;
  float* row(int c) const { return p + (size_t)c * ld; }
  float& at(int c, int t) const { return p[(ptrdiff_t)c * ld + t]; }
};

inline int round_up(int x, int m) { return (x + m - 1) / m * m; }

// Scratch memory. Blocks are kept after free() and reused (best fit), so steady-state synthesis does no
// system allocation; peak memory is the sum of live blocks. trim() returns everything to the system.
class Scratch {
 public:
  ~Scratch() { trim(); }
  float* alloc(size_t n_floats);
  void free(float* p);
  void trim();
  // Release free blocks that were not handed out since the last call to end_round(): keeps the blocks one
  // synthesis needs and drops the ones sized for earlier, different-length utterances.
  void end_round();
  size_t live_bytes() const { return live_; }
  size_t peak_bytes() const { return peak_; }
  size_t held_bytes() const { return held_; }
  void reset_peak() { peak_ = live_; }

 private:
  struct Block { float* p; size_t n; uint64_t round; };
  std::vector<Block> free_;
  uint64_t round_ = 0;
  std::map<float*, size_t> used_;
  size_t live_ = 0, peak_ = 0, held_ = 0;
};

// RAII activation from a Scratch.
class Tensor {
 public:
  Tensor() = default;
  Tensor(Scratch& s, int C, int L) { reset(s, C, L); }
  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  Tensor(Tensor&& o) noexcept : s_(o.s_), base_(o.base_), a_(o.a_) { o.base_ = nullptr; o.s_ = nullptr; }
  Tensor& operator=(Tensor&& o) noexcept {
    if (this != &o) { release(); s_ = o.s_; base_ = o.base_; a_ = o.a_; o.base_ = nullptr; o.s_ = nullptr; }
    return *this;
  }
  ~Tensor() { release(); }
  void reset(Scratch& s, int C, int L);
  void release() { if (base_ && s_) s_->free(base_); base_ = nullptr; }
  const Act& a() const { return a_; }
  operator const Act&() const { return a_; }
  int C() const { return a_.C; }
  int L() const { return a_.L; }

 private:
  Scratch* s_ = nullptr;
  float* base_ = nullptr;
  Act a_;
};

// fp16 activations (IEEE half stored as uint16_t so headers stay portable): same layout and halo rules as
// Act, with ld counted in halves. Used only as the input of the fp16 convolutions.
struct Act16 {
  uint16_t* p = nullptr;
  int C = 0, L = 0, ld = 0;
  uint16_t* row(int c) const { return p + (size_t)c * ld; }
};

class Tensor16 {
 public:
  Tensor16() = default;
  Tensor16(Scratch& s, int C, int L) { reset(s, C, L); }
  Tensor16(const Tensor16&) = delete;
  Tensor16& operator=(const Tensor16&) = delete;
  ~Tensor16() { release(); }
  void reset(Scratch& s, int C, int L);
  void release() { if (base_ && s_) s_->free(base_); base_ = nullptr; }
  const Act16& a() const { return a_; }
  operator const Act16&() const { return a_; }

 private:
  Scratch* s_ = nullptr;
  float* base_ = nullptr;
  Act16 a_;
};

// Plain float vector from scratch (no halos).
class Buf {
 public:
  Buf() = default;
  Buf(Scratch& s, size_t n) : s_(&s), p_(s.alloc(n)), n_(n) {}
  Buf(const Buf&) = delete;
  Buf(Buf&& o) noexcept : s_(o.s_), p_(o.p_), n_(o.n_) { o.p_ = nullptr; }
  Buf& operator=(Buf&& o) noexcept {
    if (this != &o) { if (p_) s_->free(p_); s_ = o.s_; p_ = o.p_; n_ = o.n_; o.p_ = nullptr; }
    return *this;
  }
  ~Buf() { if (p_) s_->free(p_); }
  float* p() const { return p_; }
  size_t n() const { return n_; }
  float& operator[](size_t i) const { return p_[i]; }

 private:
  Scratch* s_ = nullptr;
  float* p_ = nullptr;
  size_t n_ = 0;
};

}  // namespace kt
