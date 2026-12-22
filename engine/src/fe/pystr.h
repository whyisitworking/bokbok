// Python str idioms on code-point strings, so ported code reads like its source.
#pragma once
#include <string>
#include <vector>

#include "unicode.h"

namespace kt::fe::py {

inline bool startswith(U32V s, U32V p) { return s.size() >= p.size() && s.substr(0, p.size()) == p; }
inline bool endswith(U32V s, U32V p) { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }
inline bool contains(U32V s, U32V sub) { return s.find(sub) != U32V::npos; }
inline bool contains(U32V s, char32_t c) { return s.find(c) != U32V::npos; }

inline U32 replace(U32V s, U32V a, U32V b) {
  U32 out;
  if (a.empty()) return U32(s);  // never used with an empty needle
  size_t p = 0;
  for (;;) {
    size_t q = s.find(a, p);
    if (q == U32V::npos) break;
    out.append(s.substr(p, q - p));
    out.append(b);
    p = q + a.size();
  }
  out.append(s.substr(p));
  return out;
}

inline size_t count(U32V s, char32_t c) {
  size_t n = 0;
  for (char32_t x : s) n += x == c;
  return n;
}

// str.split(sep) with a one-character separator
inline std::vector<U32> split(U32V s, char32_t sep) {
  std::vector<U32> out;
  size_t p = 0;
  for (;;) {
    size_t q = s.find(sep, p);
    if (q == U32V::npos) {
      out.emplace_back(s.substr(p));
      break;
    }
    out.emplace_back(s.substr(p, q - p));
    p = q + 1;
  }
  return out;
}

inline U32 join(const std::vector<U32>& parts, U32V sep) {
  U32 out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) out.append(sep);
    out.append(parts[i]);
  }
  return out;
}

inline U32 slice(U32V s, long a, long b) {  // s[a:b] with Python's negative indices and clamping
  long n = (long)s.size();
  if (a < 0) a += n;
  if (b < 0) b += n;
  if (a < 0) a = 0;
  if (b > n) b = n;
  if (a >= b) return U32();
  return U32(s.substr((size_t)a, (size_t)(b - a)));
}

inline bool all_in(U32V s, U32V set) {
  for (char32_t c : s)
    if (set.find(c) == U32V::npos) return false;
  return true;
}

}  // namespace kt::fe::py
