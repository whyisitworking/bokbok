// The English front end's data file (.ktf, written by tools/convert_frontend.py): mmapped, read in place.
#pragma once
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>

#include "../weights.h"

namespace bb::fe {

// A sorted "STB1" string table viewed in place: binary search on UTF-8 bytes.
class StrTable {
 public:
  StrTable() = default;
  explicit StrTable(std::string_view blob);
  std::optional<std::string_view> get(std::string_view key) const;
  uint32_t size() const { return n_; }
  std::string_view key(uint32_t i) const { return slice(koff_, kbase_, i); }
  std::string_view value(uint32_t i) const { return slice(voff_, vbase_, i); }

 private:
  static uint32_t rd(const char* p, uint32_t i) {
    uint32_t v;
    std::memcpy(&v, p + 4 * (size_t)i, 4);
    return v;
  }
  std::string_view slice(const char* off, const char* base, uint32_t i) const {
    uint32_t a = rd(off, i), b = rd(off, i + 1);
    return std::string_view(base + a, b - a);
  }
  uint32_t n_ = 0;
  const char* koff_ = nullptr;
  const char* voff_ = nullptr;
  const char* kbase_ = nullptr;
  const char* vbase_ = nullptr;
};

class FeData {
 public:
  explicit FeData(const std::string& path);
  const Weights& w() const { return w_; }
  // Validates the table once; keep the returned view (it points into the mapping).
  StrTable table(const std::string& name) const { return StrTable(w_.raw(name)); }

 private:
  Weights w_;
};

}  // namespace bb::fe
