// .ktw weight file: mmapped, tensors used in place (see engine/tools/convert_weights.py for the layout).
#pragma once
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common.h"

namespace kt {

// A conv / linear weight packed for the micro-kernel: [ceil(Cout/8)][K][Cin][8].
struct ConvW {
  const float* w = nullptr;
  const float* b = nullptr;  // may be null
  int Cout = 0, Cin = 0, K = 0;
  const float* rm = nullptr;  // optional row-major per-tap copy [K][Cout][Cin] (Accelerate path)
};

struct TensorRec {
  uint32_t kind = 0, ndim = 0;
  uint32_t shape[4] = {1, 1, 1, 1};
  const void* data = nullptr;
  size_t nbytes = 0;
};

class Weights {
 public:
  explicit Weights(const std::string& path);
  ~Weights();
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  bool has(const std::string& name) const { return recs_.count(name) != 0; }
  const TensorRec& rec(const std::string& name) const;
  // Plain f32 tensor of exactly n elements.
  const float* f32(const std::string& name, size_t n) const;
  ConvW conv(const std::string& name, int Cout = -1, int Cin = -1, int K = -1, bool bias = true) const;
  std::vector<int32_t> i32(const std::string& name) const;
  // Raw bytes record (kind 3), used by the text front end's data file.
  std::string_view raw(const std::string& name) const;
  size_t bytes() const { return size_; }

 private:
  // row-major copies for the Accelerate path, owned by (and freed with) this model
  mutable std::mutex rm_mu_;
  mutable std::unordered_map<std::string, std::vector<float>> rm_;
  void* map_ = nullptr;
  size_t size_ = 0;
  std::unordered_map<std::string, TensorRec> recs_;
};

}  // namespace kt
