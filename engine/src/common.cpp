#include "common.h"

#include <algorithm>

namespace kt {

void fail(const std::string& msg) { throw std::runtime_error("kitten: " + msg); }

float* Scratch::alloc(size_t n) {
  n = (n + 15) / 16 * 16;
  // best fit among free blocks
  size_t best = (size_t)-1;
  for (size_t i = 0; i < free_.size(); ++i)
    if (free_[i].n >= n && (best == (size_t)-1 || free_[i].n < free_[best].n)) best = i;
  Block b;
  if (best != (size_t)-1 && free_[best].n <= n * 2 + 4096) {
    b = free_[best];
    free_.erase(free_.begin() + (long)best);
  } else {
    void* p = nullptr;
    if (posix_memalign(&p, 64, n * sizeof(float)) != 0 || !p) fail("out of memory");
    b = {static_cast<float*>(p), n, round_};
    held_ += n * sizeof(float);
  }
  b.round = round_;
  used_[b.p] = b.n;
  live_ += b.n * sizeof(float);
  peak_ = std::max(peak_, live_);
  return b.p;
}

void Scratch::free(float* p) {
  auto it = used_.find(p);
  if (it == used_.end()) fail("scratch: free of unknown block");
  live_ -= it->second * sizeof(float);
  free_.push_back({p, it->second, round_});
  used_.erase(it);
}

void Scratch::end_round() {
  std::vector<Block> keep;
  for (auto& b : free_) {
    if (b.round == round_) keep.push_back(b);
    else { std::free(b.p); held_ -= b.n * sizeof(float); }
  }
  free_.swap(keep);
  ++round_;
}

void Scratch::trim() {
  for (auto& b : free_) std::free(b.p);
  for (auto& b : free_) held_ -= b.n * sizeof(float);
  free_.clear();
}

void Tensor::reset(Scratch& s, int C, int L) {
  release();
  s_ = &s;
  a_.C = C;
  a_.L = L;
  // Row stride: whole 64-byte lines, and an odd number of them, so consecutive rows fall in different cache
  // sets (a power-of-two-ish stride makes a conv's Cin input rows thrash a few L1 sets).
  a_.ld = round_up(L + 2 * PAD, 16);
  if ((a_.ld / 16) % 2 == 0) a_.ld += 16;
  base_ = s.alloc((size_t)C * a_.ld + 2 * PAD);
  a_.p = base_ + PAD;
  // zero halos: left PAD and everything right of L in each row (plus slack after the last row)
  for (int c = 0; c < C; ++c) {
    float* r = a_.row(c);
    std::memset(r - PAD, 0, PAD * sizeof(float));
    std::memset(r + L, 0, (size_t)(a_.ld - PAD - L) * sizeof(float));
  }
  std::memset(a_.row(C) - PAD, 0, 2 * PAD * sizeof(float));
}



void Tensor16::reset(Scratch& s, int C, int L) {
  release();
  s_ = &s;
  a_.C = C;
  a_.L = L;
  // 32 halves per 64-byte line; odd number of lines per row (see Tensor::reset)
  a_.ld = round_up(L + 2 * PAD, 32);
  if ((a_.ld / 32) % 2 == 0) a_.ld += 32;
  size_t halves = (size_t)C * a_.ld + 2 * PAD;
  base_ = s.alloc((halves + 1) / 2);
  a_.p = reinterpret_cast<uint16_t*>(base_) + PAD;
  for (int c = 0; c < C; ++c) {
    uint16_t* r = a_.row(c);
    std::memset(r - PAD, 0, PAD * sizeof(uint16_t));
    std::memset(r + L, 0, (size_t)(a_.ld - PAD - L) * sizeof(uint16_t));
  }
  std::memset(a_.row(C) - PAD, 0, 2 * PAD * sizeof(uint16_t));
}

}  // namespace kt
