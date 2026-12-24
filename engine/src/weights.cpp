#include "weights.h"

#include "kernels.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

namespace bb {

namespace {
#pragma pack(push, 1)
struct Rec {
  char name[80];
  uint32_t kind, ndim, shape[4];
  uint64_t offset, nbytes, reserved;
};
#pragma pack(pop)
static_assert(sizeof(Rec) == 128, "record size");
}  // namespace

Weights::Weights(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("cannot open weights " + path);
  struct stat st {};
  if (fstat(fd, &st) != 0) { ::close(fd); fail("cannot stat " + path); }
  size_ = (size_t)st.st_size;
  map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) { map_ = nullptr; fail("mmap failed for " + path); }
  const auto* base = static_cast<const uint8_t*>(map_);
  BB_CHECK(size_ >= 16 && std::memcmp(base, "KTW1", 4) == 0, "not a .ktw file: " + path);
  uint32_t version, n;
  std::memcpy(&version, base + 4, 4);
  std::memcpy(&n, base + 8, 4);
  BB_CHECK(version == 1, "unsupported .ktw version");
  BB_CHECK(16 + (size_t)n * sizeof(Rec) <= size_, "truncated header");
  for (uint32_t i = 0; i < n; ++i) {
    Rec r;
    std::memcpy(&r, base + 16 + (size_t)i * sizeof(Rec), sizeof(Rec));
    r.name[79] = 0;
    BB_CHECK(r.offset % 64 == 0 && r.offset <= size_ && r.nbytes <= size_ - r.offset && r.ndim <= 4,
             std::string("bad record ") + r.name);
    TensorRec t;
    t.kind = r.kind;
    t.ndim = r.ndim;
    std::memcpy(t.shape, r.shape, sizeof(t.shape));
    t.data = base + r.offset;
    t.nbytes = r.nbytes;
    recs_[r.name] = t;
  }
}

Weights::~Weights() {
  if (map_) munmap(map_, size_);
}

const TensorRec& Weights::rec(const std::string& name) const {
  auto it = recs_.find(name);
  if (it == recs_.end()) fail("missing weight " + name);
  return it->second;
}

const float* Weights::f32(const std::string& name, size_t n) const {
  const auto& r = rec(name);
  BB_CHECK(r.kind == 0, "weight is not plain f32: " + name);
  BB_CHECK(r.nbytes == n * sizeof(float), "weight size mismatch: " + name);
  return static_cast<const float*>(r.data);
}

ConvW Weights::conv(const std::string& name, int Cout, int Cin, int K, bool bias) const {
  const auto& r = rec(name + ".w");
  BB_CHECK(r.kind == 1 && r.ndim == 3, "weight is not a packed conv: " + name);
  ConvW c;
  c.Cout = (int)r.shape[0];
  c.Cin = (int)r.shape[1];
  c.K = (int)r.shape[2];
  if (Cout >= 0) BB_CHECK(c.Cout == Cout, "Cout mismatch: " + name);
  if (Cin >= 0) BB_CHECK(c.Cin == Cin, "Cin mismatch: " + name);
  if (K >= 0) BB_CHECK(c.K == K, "K mismatch: " + name);
  BB_CHECK(r.nbytes == (size_t)round_up(c.Cout, 8) * c.Cin * c.K * sizeof(float), "packed size: " + name);
  c.w = static_cast<const float*>(r.data);
  if (bias) c.b = f32(name + ".b", (size_t)c.Cout);
  else BB_CHECK(!has(name + ".b"), "unexpected bias: " + name);
  if (accelerate_enabled()) {
    std::lock_guard<std::mutex> lk(rm_mu_);
    auto it = rm_.find(name);
    if (it == rm_.end()) {
      std::vector<float> m((size_t)c.K * c.Cout * c.Cin);
      for (int k = 0; k < c.K; ++k)
        for (int co = 0; co < c.Cout; ++co)
          for (int ci = 0; ci < c.Cin; ++ci)
            m[((size_t)k * c.Cout + co) * c.Cin + ci] = c.w[(((size_t)(co / 8) * c.K + k) * c.Cin + ci) * 8 + co % 8];
      it = rm_.emplace(name, std::move(m)).first;
    }
    c.rm = it->second.data();
  }
  return c;
}

std::vector<int32_t> Weights::i32(const std::string& name) const {
  const auto& r = rec(name);
  BB_CHECK(r.kind == 2, "weight is not i32: " + name);
  const auto* p = static_cast<const int32_t*>(r.data);
  return std::vector<int32_t>(p, p + r.nbytes / 4);
}

std::string_view Weights::raw(const std::string& name) const {
  const auto& r = rec(name);
  BB_CHECK(r.kind == 3, "record is not raw bytes: " + name);
  return std::string_view(static_cast<const char*>(r.data), r.nbytes);
}

}  // namespace bb
