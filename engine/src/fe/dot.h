// Float dot product with 8 independent partial sums (vectorised by the compiler without -ffast-math),
// for the front end's small networks. Like numpy / PyTorch, it accumulates in float32.
#pragma once
#include <cstddef>

namespace bb::fe {
inline float dot(const float* a, const float* b, size_t n) {
  float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    for (int k = 0; k < 8; ++k) s[k] += a[i + k] * b[i + k];
  for (; i < n; ++i) s[i & 7] += a[i] * b[i];
  return ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
}
// R dot products of rows a[r] (stride lda) against the same x at once: independent chains for the CPU,
// each result bit-identical to dot(a + r * lda, x, n).
template <int R>
inline void dot_rows(const float* a, size_t lda, const float* x, size_t n, float* out) {
  float s[R][8] = {};
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < 8; ++k) s[r][k] += a[r * lda + i + k] * x[i + k];
  for (; i < n; ++i)
    for (int r = 0; r < R; ++r) s[r][i & 7] += a[r * lda + i] * x[i];
  for (int r = 0; r < R; ++r)
    out[r] = ((s[r][0] + s[r][4]) + (s[r][1] + s[r][5])) + ((s[r][2] + s[r][6]) + (s[r][3] + s[r][7]));
}

// out[o] = dot(W[o], x) + b[o] for o < rows (b may be null)
inline void matvec_rows(const float* W, const float* b, size_t rows, size_t n, const float* x, float* out) {
  size_t o = 0;
  for (; o + 4 <= rows; o += 4) dot_rows<4>(W + o * n, n, x, n, out + o);
  for (; o < rows; ++o) out[o] = dot(W + o * n, x, n);
  if (b)
    for (size_t k = 0; k < rows; ++k) out[k] += b[k];
}
}  // namespace bb::fe
