#include "kernels.h"

#include <unordered_map>
#if defined(KT_ACCELERATE) && KT_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
#include "vmath.h"

#include <algorithm>
#include <chrono>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <string>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define KT_NEON 1
#endif

namespace kt {

static constexpr int MR = 8;   // output channels per micro-tile
static constexpr int NR = 12;  // time steps per micro-tile

// ---------------------------------------------------------------------------------------------------------
// conv1d
// ---------------------------------------------------------------------------------------------------------
namespace {

// acc[r][j] (r = 0..7 output channel, j = 0..11 time) = sum_k sum_ci wblk[k][ci][r] * x[ci][t + k*dil]
// x points at (ci = 0, time = t0 - pad).
#if KT_NEON
// Two micro-kernel variants, chosen per CPU at first use (see pick_variant):
//  * Dup:  weights broadcast with ld1r, plain vector FMLA. By-element FMLA runs at about half rate on
//          Qualcomm Oryon (Snapdragon 8 Elite), so this wins there.
//  * Lane: weights loaded as two vectors, by-element FMLA (vfmaq_laneq): fewer loads; wins on Apple cores.
template <bool DUP>
inline void tile(const float* wblk, const float* x, int ld, int Cin, int K, int dil, float32x4_t acc[24]) {
  for (int i = 0; i < 24; ++i) acc[i] = vdupq_n_f32(0.f);
  const float* wp = wblk;
  for (int k = 0; k < K; ++k) {
    const float* xk = x + k * dil;
    for (int ci = 0; ci < Cin; ++ci) {
      const float* xr = xk + (size_t)ci * ld;
      float32x4_t x0 = vld1q_f32(xr), x1 = vld1q_f32(xr + 4), x2 = vld1q_f32(xr + 8);
      if (DUP) {
#define KT_ROW(r)                                          \
  {                                                        \
    float32x4_t w = vld1q_dup_f32(wp + (r));               \
    acc[(r) * 3 + 0] = vfmaq_f32(acc[(r) * 3 + 0], x0, w); \
    acc[(r) * 3 + 1] = vfmaq_f32(acc[(r) * 3 + 1], x1, w); \
    acc[(r) * 3 + 2] = vfmaq_f32(acc[(r) * 3 + 2], x2, w); \
  }
        KT_ROW(0) KT_ROW(1) KT_ROW(2) KT_ROW(3) KT_ROW(4) KT_ROW(5) KT_ROW(6) KT_ROW(7)
#undef KT_ROW
      } else {
        float32x4_t w0 = vld1q_f32(wp), w1 = vld1q_f32(wp + 4);
#define KT_ROW(r, wv, l)                                                 \
  acc[(r) * 3 + 0] = vfmaq_laneq_f32(acc[(r) * 3 + 0], x0, wv, l); \
  acc[(r) * 3 + 1] = vfmaq_laneq_f32(acc[(r) * 3 + 1], x1, wv, l); \
  acc[(r) * 3 + 2] = vfmaq_laneq_f32(acc[(r) * 3 + 2], x2, wv, l);
        KT_ROW(0, w0, 0) KT_ROW(1, w0, 1) KT_ROW(2, w0, 2) KT_ROW(3, w0, 3)
        KT_ROW(4, w1, 0) KT_ROW(5, w1, 1) KT_ROW(6, w1, 2) KT_ROW(7, w1, 3)
#undef KT_ROW
      }
      wp += 8;
    }
  }
}
#else
inline void tile(const float* wblk, const float* x, int ld, int Cin, int K, int dil, float acc[MR][NR]) {
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < NR; ++j) acc[r][j] = 0.f;
  const float* wp = wblk;
  for (int k = 0; k < K; ++k)
    for (int ci = 0; ci < Cin; ++ci) {
      const float* xr = x + k * dil + (size_t)ci * ld;
      for (int r = 0; r < MR; ++r)
        for (int j = 0; j < NR; ++j) acc[r][j] += wp[r] * xr[j];
      wp += MR;
    }
}
#endif

inline void store_tile(const float accs[MR][NR], const ConvW& w, int cb, int t0, const Act& y, const Epilogue& e,
                       double* part) {
  int rows = std::min(MR, w.Cout - cb * MR);
  int cols = std::min(NR, y.L - t0);
  for (int r = 0; r < rows; ++r) {
    int co = cb * MR + r;
    float b = w.b ? w.b[co] : 0.f;
    float* yr = y.row(co) + t0;
    const float* rr = e.res ? e.res->row(co) + t0 : nullptr;
    for (int j = 0; j < cols; ++j) {
      float v = accs[r][j] + b;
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

bool g_dup = false;

void conv_tile(const ConvW& w, const Act& x, const Act& y, int dil, int pad, const Epilogue& e, int cb, int t0,
               double* part = nullptr) {
  const float* wblk = w.w + (size_t)cb * MR * w.K * w.Cin;
  const float* xp = x.p + t0 - pad;
  float accs[MR][NR];
#if KT_NEON
  float32x4_t acc[24];
  if (g_dup) tile<true>(wblk, xp, x.ld, w.Cin, w.K, dil, acc);
  else tile<false>(wblk, xp, x.ld, w.Cin, w.K, dil, acc);
  for (int r = 0; r < MR; ++r)
    for (int j = 0; j < 3; ++j) vst1q_f32(&accs[r][4 * j], acc[r * 3 + j]);
#else
  tile(wblk, xp, x.ld, w.Cin, w.K, dil, accs);
#endif
  store_tile(accs, w, cb, t0, y, e, part);
}

}  // namespace

// Time both micro-kernel variants once on a generator-like shape and keep the faster one.
static void pick_variant() {
#if KT_NEON
  if (const char* v = std::getenv("KT_KERNEL")) {
    g_dup = std::string(v) == "dup";
    return;
  }
  Scratch s;
  const int C = 48, L = 2400, K = 3;
  std::vector<float> wv((size_t)C * C * K, 0.01f);
  ConvW w{wv.data(), nullptr, C, C, K};
  Tensor x(s, C, L), y(s, C, L);
  for (int c = 0; c < C; ++c) std::fill(x.a().row(c), x.a().row(c) + L, 0.5f);
  double best[2] = {1e30, 1e30};
  for (int rep = 0; rep < 3; ++rep)
    for (int v = 0; v < 2; ++v) {
      g_dup = v == 1;
      auto t0 = std::chrono::steady_clock::now();
      for (int tt = 0; tt < L / NR; ++tt) conv_tile(w, x.a(), y.a(), 1, 1, {}, tt % (C / MR), tt * NR);
      best[v] = std::min(best[v], std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
  g_dup = best[1] < best[0];
#endif
}

const char* conv_variant() { return g_dup ? "dup" : "lane"; }

static void row_sums(const float* r, int L, double& s, double& s2);

void reduce_parts(const std::vector<double>& parts, int n, int C, double* out) {
  std::fill(out, out + 2 * C, 0.0);
  for (int t = 0; t < n; ++t)
    for (int i = 0; i < 2 * C; ++i) out[i] += parts[(size_t)t * 2 * C + i];
}

void sums_pass(const Act& y, double* out) {
  for (int c = 0; c < y.C; ++c) row_sums(y.row(c), y.L, out[2 * c], out[2 * c + 1]);
}

void stats_to_norm(const double* sums, int C, int L, float eps, float* mean, float* rstd) {
  for (int c = 0; c < C; ++c) {
    double m = sums[2 * c] / L;
    double var = std::max(0.0, sums[2 * c + 1] / L - m * m);
    mean[c] = (float)m;
    rstd[c] = (float)(1.0 / std::sqrt(var + (double)eps));
  }
}

#if KT_ACCELERATE
// ---- Apple: route convolutions through Accelerate (cblas_sgemm runs on the CPU's matrix unit) ----
// Measured on the M5: 575-840 GMAC/s on ALBERT's projections and 190-630 on the vocoder convs, against
// about 63 for the NEON micro-kernel. A conv is a sum of per-tap GEMMs over shifted rows of the input
// (row-major [Cin][ld] with zero halos), so no im2col is needed. fp32 throughout.
bool accelerate_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("KT_ACCELERATE");
    return !e || std::atoi(e) != 0;
  }();
  return on;
}

// Row-major per-tap copy [K][Cout][Cin] of a packed weight (when the caller did not supply ConvW::rm).
static std::vector<float> rowmajor(const ConvW& w) {
  std::vector<float> r((size_t)w.K * w.Cout * w.Cin);
  for (int k = 0; k < w.K; ++k)
    for (int co = 0; co < w.Cout; ++co)
      for (int ci = 0; ci < w.Cin; ++ci)
        r[((size_t)k * w.Cout + co) * w.Cin + ci] = w.w[(((size_t)(co / MR) * w.K + k) * w.Cin + ci) * MR + co % MR];
  return r;
}

static void conv1d_accel(const ConvW& w, const Act& x, const Act& y, int dil, int pad, const Epilogue& e) {
  std::vector<float> tmp;
  if (!w.rm) tmp = rowmajor(w);
  const float* W = w.rm ? w.rm : tmp.data();
  // y = bias (+ residual), then y += W_k * x_shifted for every tap, then the scale
  for (int co = 0; co < w.Cout; ++co) {
    float* yr = y.row(co);
    const float b = w.b ? w.b[co] : 0.f;
    if (e.res && e.res->p != y.p) {
      const float* rr = e.res->row(co);
      for (int t = 0; t < y.L; ++t) yr[t] = rr[t] + b;
    } else if (e.res) {
      for (int t = 0; t < y.L; ++t) yr[t] += b;
    } else {
      std::fill(yr, yr + y.L, b);
    }
  }
  for (int k = 0; k < w.K; ++k)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, w.Cout, y.L, w.Cin, 1.f, W + (size_t)k * w.Cout * w.Cin,
                w.Cin, x.p + k * dil - pad, x.ld, 1.f, y.p, y.ld);
  if (e.divide || e.scale != 1.f)
    for (int co = 0; co < w.Cout; ++co) {
      float* yr = y.row(co);
      if (e.divide) for (int t = 0; t < y.L; ++t) yr[t] = yr[t] / e.scale;
      else for (int t = 0; t < y.L; ++t) yr[t] = yr[t] * e.scale;
    }
}
#else
bool accelerate_enabled() { return false; }
#endif

void conv1d(ThreadPool& tp, const ConvW& w, const Act& x, const Act& y, int dil, int pad, const Epilogue& e) {
#if KT_ACCELERATE
  if (accelerate_enabled()) {
    KT_CHECK(x.C == w.Cin && y.C == w.Cout && y.p != x.p, "conv1d: shape / aliasing");
    KT_CHECK(pad <= PAD && y.L - 1 + (w.K - 1) * dil - pad < x.L + PAD, "conv1d: halo too small");
    conv1d_accel(w, x, y, dil, pad, e);
    if (e.stats) sums_pass(y, e.stats);
    return;
  }
#endif
  static std::once_flag once;
  std::call_once(once, pick_variant);
  KT_CHECK(x.C == w.Cin && y.C == w.Cout, "conv1d: channel mismatch");
  KT_CHECK(pad <= PAD && (w.K - 1) * dil - pad + NR <= PAD, "conv1d: halo too small for this kernel");
  KT_CHECK(y.L - 1 + (w.K - 1) * dil - pad < x.L + PAD, "conv1d: output reads past the input halo");
  KT_CHECK(y.p != x.p, "conv1d: output aliases input");
  const int nCB = (w.Cout + MR - 1) / MR;
  const int nTT = (y.L + NR - 1) / NR;
  // Task = (group of co-blocks) x (span of time tiles). Aim for >= 4 tasks per thread.
  const int want = 4 * tp.size();
  int span = std::max(1, std::min(nTT, 16));       // up to 192 time steps per task
  int nSpan = (nTT + span - 1) / span;
  int grp = nCB;
  if (nSpan < want) {                               // short sequence: split channels too
    grp = std::max(1, nCB * nSpan / want);
    if (nSpan * ((nCB + grp - 1) / grp) < want) grp = std::max(1, std::min(grp, 2));
  }
  int nGrp = (nCB + grp - 1) / grp;
  std::vector<double> parts(e.stats ? (size_t)nGrp * nSpan * 2 * w.Cout : 0, 0.0);
  tp.parallel_for(nGrp * nSpan, [&](int task) {
    int g = task / nSpan, sp = task % nSpan;
    int cb0 = g * grp, cb1 = std::min(nCB, cb0 + grp);
    int tt0 = sp * span, tt1 = std::min(nTT, tt0 + span);
    double* part = e.stats ? &parts[(size_t)task * 2 * w.Cout] : nullptr;
    for (int cb = cb0; cb < cb1; ++cb)
      for (int tt = tt0; tt < tt1; ++tt) conv_tile(w, x, y, dil, pad, e, cb, tt * NR, part);
  });
  if (e.stats) reduce_parts(parts, nGrp * nSpan, w.Cout, e.stats);
}

void conv1d_ref(const ConvW& w, const Act& x, const Act& y, int dil, int pad, const Epilogue& e) {
  for (int co = 0; co < w.Cout; ++co) {
    int cb = co / MR, r = co % MR;
    for (int t = 0; t < y.L; ++t) {
      double acc = 0;
      for (int k = 0; k < w.K; ++k)
        for (int ci = 0; ci < w.Cin; ++ci) {
          int ti = t + k * dil - pad;
          if (ti < 0 || ti >= x.L) continue;
          acc += (double)w.w[(((size_t)cb * w.K + k) * w.Cin + ci) * MR + r] * x.at(ci, ti);
        }
      float v = (float)acc + (w.b ? w.b[co] : 0.f);
      if (e.res) v += e.res->at(co, t);
      y.at(co, t) = e.divide ? v / e.scale : v * e.scale;
    }
  }
  if (e.stats) sums_pass(y, e.stats);
}

// ---------------------------------------------------------------------------------------------------------
// elementwise / normalisation
// ---------------------------------------------------------------------------------------------------------
static void for_channels(ThreadPool& tp, int C, int L, const std::function<void(int)>& fn) {
  if ((size_t)C * L < 32768 || tp.size() == 1) {
    for (int c = 0; c < C; ++c) fn(c);
    return;
  }
  tp.parallel_for(C, fn);
}

// sum and sum of squares of one row, accumulated in double (NEON: 4 interleaved float64x2 accumulators)
static void row_sums(const float* r, int L, double& s, double& s2) {
  s = 0;
  s2 = 0;
  int t = 0;
#if KT_NEON
  float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0, q0 = a0, q1 = a0, q2 = a0, q3 = a0;
  for (; t + 8 <= L; t += 8) {
    float32x4_t u = vld1q_f32(r + t), w = vld1q_f32(r + t + 4);
    float64x2_t d0 = vcvt_f64_f32(vget_low_f32(u)), d1 = vcvt_high_f64_f32(u);
    float64x2_t d2 = vcvt_f64_f32(vget_low_f32(w)), d3 = vcvt_high_f64_f32(w);
    a0 = vaddq_f64(a0, d0); a1 = vaddq_f64(a1, d1); a2 = vaddq_f64(a2, d2); a3 = vaddq_f64(a3, d3);
    q0 = vfmaq_f64(q0, d0, d0); q1 = vfmaq_f64(q1, d1, d1); q2 = vfmaq_f64(q2, d2, d2); q3 = vfmaq_f64(q3, d3, d3);
  }
  s = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
  s2 = vaddvq_f64(vaddq_f64(vaddq_f64(q0, q1), vaddq_f64(q2, q3)));
#endif
  for (; t < L; ++t) {
    double v = r[t];
    s += v;
    s2 += v * v;
  }
}

void channel_stats(ThreadPool& tp, const Act& x, float eps, float* mean, float* rstd) {
  for_channels(tp, x.C, x.L, [&](int c) {
    double s, s2;
    row_sums(x.row(c), x.L, s, s2);
    double m = s / x.L;
    double var = std::max(0.0, s2 / x.L - m * m);
    mean[c] = (float)m;
    rstd[c] = (float)(1.0 / std::sqrt(var + (double)eps));
  });
}

void affine_act(ThreadPool& tp, const Act& x, const Act& y, const float* A, const float* B, Act1 act, float slope,
                const float* alpha) {
  KT_CHECK(x.C == y.C && x.L == y.L, "affine_act shape");
  for_channels(tp, x.C, x.L, [&](int c) {
    const float* xr = x.row(c);
    float* yr = y.row(c);
    const float a = A[c], b = B[c];
    switch (act) {
      case Act1::None:
        for (int t = 0; t < x.L; ++t) yr[t] = xr[t] * a + b;
        break;
      case Act1::Leaky:
        for (int t = 0; t < x.L; ++t) {
          float v = xr[t] * a + b;
          yr[t] = v >= 0.f ? v : v * slope;
        }
        break;
      case Act1::Snake: {
        const float al = alpha[c], inv = 1.f / al;
        int t0 = 0;
#if KT_NEON
        const float32x4_t va = vdupq_n_f32(a), vb = vdupq_n_f32(b), val = vdupq_n_f32(al), vinv = vdupq_n_f32(inv);
        for (; t0 + 4 <= x.L; t0 += 4) {
          float32x4_t v = vaddq_f32(vmulq_f32(vld1q_f32(xr + t0), va), vb);
          float32x4_t sn = vsin(vmulq_f32(val, v));
          vst1q_f32(yr + t0, vaddq_f32(v, vmulq_f32(vinv, vmulq_f32(sn, sn))));
        }
#endif
        for (int t = t0; t < x.L; ++t) {
          float v = xr[t] * a + b;
          float s = std::sin(al * v);
          yr[t] = v + inv * (s * s);
        }
        break;
      }
    }
  });
}

// ---- fp16 helpers (base ARMv8: only conversions, no fp16 arithmetic) -----------------------------------
bool fp16_supported() {
#if defined(__aarch64__)
#if defined(__APPLE__)
  return true;  // every Apple arm64 core has FEAT_FP16
#elif defined(__linux__) || defined(__ANDROID__)
  static const bool ok = (getauxval(AT_HWCAP) & (1UL << 10)) != 0;  // HWCAP_ASIMDHP
  return ok;
#else
  return false;
#endif
#else
  return false;
#endif
}

bool i8mm_supported() {
#if defined(__aarch64__)
#if defined(__APPLE__)
  static const bool ok = [] {
    int v = 0;
    size_t n = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &n, nullptr, 0) == 0 && v == 1;
  }();
  return ok;
#elif defined(__linux__) || defined(__ANDROID__)
  static const bool ok = (getauxval(AT_HWCAP2) & (1UL << 13)) != 0;  // HWCAP2_I8MM
  return ok;
#else
  return false;
#endif
#else
  return false;
#endif
}

// IEEE float -> half, round to nearest even (portable; used for tails and weights).
static inline uint16_t f2h(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7fffffu;
  int exp = (int)((x >> 23) & 0xff);
  if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));  // inf / nan
  int e = exp - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);                            // overflow -> inf
  if (e <= 0) {                                                              // subnormal or zero
    if (e < -10) return (uint16_t)sign;
    mant |= 0x800000u;
    int shift = 14 - e;
    uint32_t h = mant >> shift, rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return (uint16_t)(sign | h);
  }
  uint32_t h = ((uint32_t)e << 10) | (mant >> 13), rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;  // may carry into the exponent: still correct
  return (uint16_t)(sign | h);
}

void to_f16(const float* src, uint16_t* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) dst[i] = f2h(src[i]);
}

void affine_act_f16(ThreadPool& tp, const Act& x, const Act16& y, const float* A, const float* B, Act1 act, float slope,
                    const float* alpha) {
  KT_CHECK(x.C == y.C && x.L == y.L, "affine_act_f16 shape");
  for_channels(tp, x.C, x.L, [&](int c) {
    const float* xr = x.row(c);
    uint16_t* yr = y.row(c);
    const float a = A[c], b = B[c];
    const float al = alpha ? alpha[c] : 1.f, inv = 1.f / al;
    int t = 0;
#if KT_NEON
    const float32x4_t va = vdupq_n_f32(a), vb = vdupq_n_f32(b), val = vdupq_n_f32(al), vinv = vdupq_n_f32(inv),
                      vs = vdupq_n_f32(slope), zero = vdupq_n_f32(0.f);
    for (; t + 4 <= x.L; t += 4) {
      float32x4_t v = vaddq_f32(vmulq_f32(vld1q_f32(xr + t), va), vb);
      if (act == Act1::Snake) {
        float32x4_t sn = vsin(vmulq_f32(val, v));
        v = vaddq_f32(v, vmulq_f32(vinv, vmulq_f32(sn, sn)));
      } else if (act == Act1::Leaky) {
        v = vbslq_f32(vcgeq_f32(v, zero), v, vmulq_f32(v, vs));
      }
      vst1_u16(yr + t, vreinterpret_u16_f16(vcvt_f16_f32(v)));
    }
#endif
    for (; t < x.L; ++t) {
      float v = xr[t] * a + b;
      if (act == Act1::Snake) {
        float sn = std::sin(al * v);
        v = v + inv * (sn * sn);
      } else if (act == Act1::Leaky) {
        v = v >= 0.f ? v : v * slope;
      }
      yr[t] = f2h(v);
    }
  });
}

void leaky(ThreadPool& tp, const Act& x, const Act& y, float slope) {
  for_channels(tp, x.C, x.L, [&](int c) {
    const float* xr = x.row(c);
    float* yr = y.row(c);
    for (int t = 0; t < x.L; ++t) yr[t] = xr[t] >= 0.f ? xr[t] : xr[t] * slope;
  });
}

void layernorm_c(ThreadPool& tp, const Act& x, const Act& y, const float* g, const float* b, float eps) {
  // Columns are independent; split time into blocks of 64 so the column sums stay in registers/L1.
  const int TB = 64;
  int nb = (x.L + TB - 1) / TB;
  auto run = [&](int blk) {
    int t0 = blk * TB, t1 = std::min(x.L, t0 + TB), n = t1 - t0;
    float mean[TB], var[TB];
    for (int j = 0; j < n; ++j) mean[j] = var[j] = 0.f;
    for (int c = 0; c < x.C; ++c) {
      const float* r = x.row(c) + t0;
      for (int j = 0; j < n; ++j) mean[j] += r[j];
    }
    for (int j = 0; j < n; ++j) mean[j] /= (float)x.C;
    for (int c = 0; c < x.C; ++c) {
      const float* r = x.row(c) + t0;
      for (int j = 0; j < n; ++j) {
        float d = r[j] - mean[j];
        var[j] += d * d;
      }
    }
    for (int j = 0; j < n; ++j) var[j] = 1.f / std::sqrt(var[j] / (float)x.C + eps);
    for (int c = 0; c < x.C; ++c) {
      const float* r = x.row(c) + t0;
      float* o = y.row(c) + t0;
      float gc = g ? g[c] : 1.f, bc = b ? b[c] : 0.f;
      for (int j = 0; j < n; ++j) o[j] = (r[j] - mean[j]) * var[j] * gc + bc;
    }
  };
  if (nb == 1 || tp.size() == 1) {
    for (int i = 0; i < nb; ++i) run(i);
  } else {
    tp.parallel_for(nb, run);
  }
}

void gelu_new(float* p, int n) {
  const float k0 = (float)std::sqrt(2.0 / M_PI);
  int i = 0;
#if KT_NEON
  const float32x4_t vk = vdupq_n_f32(k0), vc = vdupq_n_f32(0.044715f), half = vdupq_n_f32(0.5f), one = vdupq_n_f32(1.f);
  for (; i + 4 <= n; i += 4) {
    float32x4_t x = vld1q_f32(p + i);
    float32x4_t x3 = vmulq_f32(vmulq_f32(x, x), x);
    float32x4_t th = vtanh(vmulq_f32(vk, vaddq_f32(x, vmulq_f32(vc, x3))));
    vst1q_f32(p + i, vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, th)));
  }
#endif
  for (; i < n; ++i) {
    float x = p[i];
    p[i] = 0.5f * x * (1.f + std::tanh(k0 * (x + 0.044715f * (x * x * x))));
  }
}

void softmax_scaled(float* p, int n, float scale) {
  float mx = -INFINITY;
  for (int j = 0; j < n; ++j) { p[j] *= scale; mx = std::max(mx, p[j]); }
  int j = 0;
  float sum = 0.f;
#if KT_NEON
  float32x4_t vs = vdupq_n_f32(0.f), vm = vdupq_n_f32(mx);
  for (; j + 4 <= n; j += 4) {
    float32x4_t e = vexp(vsubq_f32(vld1q_f32(p + j), vm));
    vst1q_f32(p + j, e);
    vs = vaddq_f32(vs, e);
  }
  sum = vaddvq_f32(vs);
#endif
  for (; j < n; ++j) { p[j] = std::exp(p[j] - mx); sum += p[j]; }
  const float inv = 1.f / sum;
  for (j = 0; j < n; ++j) p[j] *= inv;
}

float dot(const float* a, const float* b, int n) {
  int i = 0;
  float acc = 0.f;
#if KT_NEON
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0, s2 = s0, s3 = s0;
  for (; i + 16 <= n; i += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
  acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#endif
  for (; i < n; ++i) acc += a[i] * b[i];
  return acc;
}

void matvec(const float* W, const float* b, const float* v, int N, int K, float* out) {
  for (int n = 0; n < N; ++n) {
    const float* w = W + (size_t)n * K;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += w[k] * v[k];
    out[n] = acc + (b ? b[n] : 0.f);
  }
}

// ---------------------------------------------------------------------------------------------------------
// LSTM
// ---------------------------------------------------------------------------------------------------------
static inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }

void bilstm(ThreadPool& tp, Scratch& s, const ConvW& ih, const float* hhT, int H, const Act& x, const Act& y) {
  KT_CHECK(ih.Cout == 8 * H && ih.Cin == x.C && y.C == 2 * H && y.L == x.L, "bilstm shapes");
  const int T = x.L, G = 4 * H;
  Tensor gx(s, 8 * H, T);
  conv1d(tp, ih, x, gx.a(), 1, 0);
  // time-major copy of the input projections: [T][8H]
  Buf gt(s, (size_t)T * 8 * H);
  for (int r = 0; r < 8 * H; ++r) {
    const float* src = gx.a().row(r);
    for (int t = 0; t < T; ++t) gt[(size_t)t * 8 * H + r] = src[t];
  }
  gx.release();
  auto dir = [&](int d) {
    const float* WT = hhT + (size_t)d * H * G;
    std::vector<float> h(H, 0.f), c(H, 0.f), g(G);
    for (int step = 0; step < T; ++step) {
      int t = d == 0 ? step : T - 1 - step;
      const float* gxt = gt.p() + (size_t)t * 8 * H + (size_t)d * G;
      for (int i = 0; i < G; ++i) g[i] = gxt[i];
      for (int j = 0; j < H; ++j) {
        const float hj = h[j];
        const float* wr = WT + (size_t)j * G;
        for (int i = 0; i < G; ++i) g[i] += hj * wr[i];
      }
      for (int j = 0; j < H; ++j) {
        float ig = sigmoidf(g[j]), fg = sigmoidf(g[H + j]), gg = std::tanh(g[2 * H + j]), og = sigmoidf(g[3 * H + j]);
        c[j] = fg * c[j] + ig * gg;
        h[j] = og * std::tanh(c[j]);
        y.at(d * H + j, t) = h[j];
      }
    }
  };
  if (tp.size() >= 2) tp.parallel_for(2, dir);
  else { dir(0); dir(1); }
}

}  // namespace kt
