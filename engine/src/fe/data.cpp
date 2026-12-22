#include "data.h"

#include "../common.h"

namespace kt::fe {

StrTable::StrTable(std::string_view blob) {
  KT_CHECK(blob.size() >= 8 && std::memcmp(blob.data(), "STB1", 4) == 0, "bad string table");
  uint32_t n;
  std::memcpy(&n, blob.data() + 4, 4);
  size_t head = 8 + 8 * ((size_t)n + 1);
  KT_CHECK(head <= blob.size(), "truncated string table");
  n_ = n;
  koff_ = blob.data() + 8;
  voff_ = koff_ + 4 * ((size_t)n + 1);
  kbase_ = blob.data() + head;
  uint32_t klen = rd(koff_, n);
  vbase_ = kbase_ + klen;
  KT_CHECK(head + (size_t)klen + rd(voff_, n) <= blob.size(), "truncated string table data");
  // offsets must be monotonic so every slice stays inside the blob
  for (uint32_t i = 0; i < n; ++i)
    KT_CHECK(rd(koff_, i) <= rd(koff_, i + 1) && rd(voff_, i) <= rd(voff_, i + 1), "bad string table offsets");
}

std::optional<std::string_view> StrTable::get(std::string_view key) const {
  uint32_t lo = 0, hi = n_;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2;
    std::string_view k = this->key(mid);
    // bytewise (unsigned) comparison, matching Python's sort of the encoded keys
    int c = k.compare(key);
    if (c < 0) lo = mid + 1;
    else hi = mid;
  }
  if (lo < n_ && this->key(lo) == key) return value(lo);
  return std::nullopt;
}

FeData::FeData(const std::string& path) : w_(path) {}

}  // namespace kt::fe
