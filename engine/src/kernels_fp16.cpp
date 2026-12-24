// fp16 direct convolution (ARMv8.2 FEAT_FP16). Compiled with +fp16 on its own; only called after
// fp16_supported() (kernels.cpp) said yes, so the rest of the library stays ARMv8.0.
//
// Micro-tile: 8 output channels x 24 time steps = 24 float16x8 accumulators, by-element FMLA with one
// 8-half weight vector per input channel (full rate on Oryon and Apple cores, unlike fp32 by-element on
// Oryon). Partial sums are kept in fp16 for `flush` input-channel steps, then converted and added to fp32
// accumulators, which bounds fp16 rounding growth; bias, residual and scale are applied in fp32.
#include "kernels.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if (defined(__ARM_NEON) || defined(__aarch64__)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#include <arm_neon.h>
#define BB_F16 1
#endif

namespace bb {

#if BB_F16
namespace {
constexpr int MR = 8, NR = 24;

inline void flush_acc(float16x8_t a[24], float acc[MR][NR]) {
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 3; ++j) {
      float16x8_t v = a[r * 3 + j];
      float* p = &acc[r][8 * j];
      vst1q_f32(p, vaddq_f32(vld1q_f32(p), vcvt_f32_f16(vget_low_f16(v))));
      vst1q_f32(p + 4, vaddq_f32(vld1q_f32(p + 4), vcvt_high_f32_f16(v)));
      a[r * 3 + j] = vdupq_n_f16(0);
    }
}

template <bool DUP>
inline void tile16(const __fp16* wblk, const __fp16* x, int ld, int Cin, int K, int dil, int flush,
                   float acc[MR][NR]) {
  std::memset(acc, 0, sizeof(float) * MR * NR);
  float16x8_t a[24];
  for (int i = 0; i < 24; ++i) a[i] = vdupq_n_f16(0);
  const __fp16* wp = wblk;
  int cnt = 0;
  for (int k = 0; k < K; ++k) {
    const __fp16* xk = x + k * dil;
    for (int ci = 0; ci < Cin; ++ci) {
      const __fp16* xr = xk + (size_t)ci * ld;
      float16x8_t x0 = vld1q_f16(xr), x1 = vld1q_f16(xr + 8), x2 = vld1q_f16(xr + 16);
      if (DUP) {
#define BB_ROW16D(r)                                                \
  {                                                                 \
    float16x8_t w = vld1q_dup_f16(wp + (r));                        \
    a[(r) * 3 + 0] = vfmaq_f16(a[(r) * 3 + 0], x0, w);              \
    a[(r) * 3 + 1] = vfmaq_f16(a[(r) * 3 + 1], x1, w);              \
    a[(r) * 3 + 2] = vfmaq_f16(a[(r) * 3 + 2], x2, w);              \
  }
        BB_ROW16D(0) BB_ROW16D(1) BB_ROW16D(2) BB_ROW16D(3) BB_ROW16D(4) BB_ROW16D(5) BB_ROW16D(6) BB_ROW16D(7)
#undef BB_ROW16D
      } else {
        float16x8_t w = vld1q_f16(wp);
#define BB_ROW16(r)                                         \
  a[(r) * 3 + 0] = vfmaq_laneq_f16(a[(r) * 3 + 0], x0, w, r); \
  a[(r) * 3 + 1] = vfmaq_laneq_f16(a[(r) * 3 + 1], x1, w, r); \
  a[(r) * 3 + 2] = vfmaq_laneq_f16(a[(r) * 3 + 2], x2, w, r);
        BB_ROW16(0) BB_ROW16(1) BB_ROW16(2) BB_ROW16(3) BB_ROW16(4) BB_ROW16(5) BB_ROW16(6) BB_ROW16(7)
#undef BB_ROW16
      }
      wp += 8;
      if (++cnt == flush) {
        flush_acc(a, acc);
        cnt = 0;
      }
    }
  }
  if (cnt) flush_acc(a, acc);
}

bool g_dup16 = false;

void tile_and_store(const ConvW16& w, const Act16& x, const Act& y, int dil, int pad, const Epilogue& e, int flush,
                    int cb, int t0, double* part = nullptr) {
  float acc[MR][NR];
  const __fp16* wblk = reinterpret_cast<const __fp16*>(w.w) + (size_t)cb * MR * w.K * w.Cin;
  const __fp16* xp = reinterpret_cast<const __fp16*>(x.p) + t0 - pad;
  if (g_dup16) tile16<true>(wblk, xp, x.ld, w.Cin, w.K, dil, flush, acc);
  else tile16<false>(wblk, xp, x.ld, w.Cin, w.K, dil, flush, acc);
  int rows = std::min(MR, w.Cout - cb * MR), cols = std::min(NR, y.L - t0);
  for (int r = 0; r < rows; ++r) {
    int co = cb * MR + r;
    float b = w.b ? w.b[co] : 0.f;
    float* yr = y.row(co) + t0;
    const float* rr = e.res ? e.res->row(co) + t0 : nullptr;
    for (int j = 0; j < cols; ++j) {
      float v = acc[r][j] + b;
      if (rr) v = v + rr[j];
      if (e.divide) v = v / e.scale;
      else if (e.scale != 1.f) v = v * e.scale;
      yr[j] = v;
    }
    if (part) {
      double s1 = 0, s2 = 0;
      for (int j = 0; j < cols; ++j) {
        double v = yr[j];
        s1 += v;
        s2 += v * v;
      }
      part[2 * co] += s1;
      part[2 * co + 1] += s2;
    }
  }
}
}  // namespace

// Time both fp16 variants once on a generator-like shape (as kernels.cpp does for fp32).
static void pick_variant16() {
  if (const char* v = std::getenv("BB_KERNEL16")) {
    g_dup16 = std::string(v) == "dup";
    return;
  }
  Scratch s;
  const int C = 48, L = 2400, K = 3;
  std::vector<uint16_t> wv((size_t)C * C * K, 0x2000);  // small positive halves
  ConvW16 w{wv.data(), nullptr, C, C, K};
  Tensor16 x(s, C, L);
  Tensor y(s, C, L);
  for (int c = 0; c < C; ++c) std::fill(x.a().row(c), x.a().row(c) + L, (uint16_t)0x3800);  // 0.5
  double best[2] = {1e30, 1e30};
  for (int rep = 0; rep < 3; ++rep)
    for (int v = 0; v < 2; ++v) {
      g_dup16 = v == 1;
      auto t0 = std::chrono::steady_clock::now();
      for (int tt = 0; tt < L / NR; ++tt) tile_and_store(w, x, y, 1, 1, {}, 16, tt % (C / MR), tt * NR);
      best[v] = std::min(best[v], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
  g_dup16 = best[1] < best[0];
}

void conv1d_f16(ThreadPool& tp, const ConvW16& w, const Act16& x, const Act& y, int dil, int pad, const Epilogue& e,
                int flush) {
  BB_CHECK(fp16_supported(), "conv1d_f16: CPU lacks fp16 arithmetic");
  static std::once_flag once;
  std::call_once(once, pick_variant16);
  BB_CHECK(x.C == w.Cin && y.C == w.Cout, "conv1d_f16: channel mismatch");
  BB_CHECK(pad <= PAD && (w.K - 1) * dil - pad + NR <= PAD, "conv1d_f16: halo too small for this kernel");
  BB_CHECK(y.L - 1 + (w.K - 1) * dil - pad < x.L + PAD, "conv1d_f16: output reads past the input halo");
  if (flush < 1) flush = 1;
  const int nCB = (w.Cout + MR - 1) / MR, nTT = (y.L + NR - 1) / NR;
  const int want = 4 * tp.size();
  int span = std::max(1, std::min(nTT, 8));
  int nSpan = (nTT + span - 1) / span;
  int grp = nCB;
  if (nSpan < want) {
    grp = std::max(1, nCB * nSpan / want);
    if (nSpan * ((nCB + grp - 1) / grp) < want) grp = std::max(1, std::min(grp, 2));
  }
  int nGrp = (nCB + grp - 1) / grp;
  static const bool fz16 = !std::getenv("BB_NO_FZ16");
  std::vector<double> parts(e.stats ? (size_t)nGrp * nSpan * 2 * w.Cout : 0, 0.0);
  tp.parallel_for(nGrp * nSpan, [&](int task) {
    double* part = e.stats ? &parts[(size_t)task * 2 * w.Cout] : nullptr;
    // FPCR.FZ16 (bit 19): flush fp16 subnormals to zero. Subnormal halves (< 6.1e-5) show up in partial sums
    // and small activations; some cores take a slow path on them. Their contribution is below the fp16
    // rounding error already accepted here. Restored after the task.
    uint64_t fpcr = 0;
    if (fz16) {
      __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
      __asm__ volatile("msr fpcr, %0" ::"r"(fpcr | (1ull << 19)));
    }
    int g = task / nSpan, sp = task % nSpan;
    int cb0 = g * grp, cb1 = std::min(nCB, cb0 + grp);
    int tt0 = sp * span, tt1 = std::min(nTT, tt0 + span);
    for (int cb = cb0; cb < cb1; ++cb)
      for (int tt = tt0; tt < tt1; ++tt) tile_and_store(w, x, y, dil, pad, e, flush, cb, tt * NR, part);
    if (fz16) __asm__ volatile("msr fpcr, %0" ::"r"(fpcr));
  });
  if (e.stats) reduce_parts(parts, nGrp * nSpan, w.Cout, e.stats);
}

const char* conv_variant16() { return g_dup16 ? "dup" : "lane"; }

#else

const char* conv_variant16() { return "none"; }

void conv1d_f16(ThreadPool&, const ConvW16&, const Act16&, const Act&, int, int, const Epilogue&, int) {
  fail("conv1d_f16: this build has no fp16 kernels");
}

#endif

}  // namespace bb
