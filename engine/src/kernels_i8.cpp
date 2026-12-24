// int8 linear layers with I8MM (SMMLA), for ALBERT in the "fast" precision mode.
//
//   y[co, t] = s_w[co] * sum_g s_x[g, t] * sum_{k in g} q_w[co, k] q_x[k, t] + b[co]   (then the epilogue)
//
// Weights: symmetric int8, one scale per output channel (built at load from the fp32 weights).
// Activations: symmetric int8, one scale per token per group of 64 input channels (per call). The group
// scales are what keeps ALBERT's outlier channels from swamping a token's scale (Phase 0 harness: reduced tier
// 12/12, on par with KittenML's own int8 release). int32 sums cover one group (8 SMMLA k-steps), then are
// rescaled into fp32.
//
// Compiled for ARMv8.6 + i8mm on its own; called only after i8mm_supported() said yes.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "kernels.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
#include <arm_neon.h>
#define BB_I8 1
#endif

namespace bb {

static constexpr int G = 64;  // activation scale group (input channels)

#if BB_I8
namespace {

// QX layout: [Tp/2][Cin/8][16]: token pair, 8-channel step, then (token 0: 8 bytes, token 1: 8 bytes)
// S layout:  [Cin/G][Tp]
void quantize_x(ThreadPool& tp, const Act& x, int Tp, int8_t* qx, float* S) {
  const int Cin = x.C, T = x.L, ng = Cin / G, k8n = Cin / 8;
  tp.parallel_for(ng, [&](int g) {
    std::vector<float> mx(Tp, 0.f);
    for (int c = g * G; c < g * G + G; ++c) {
      const float* r = x.row(c);
      for (int t = 0; t < T; ++t) mx[t] = std::max(mx[t], std::fabs(r[t]));
    }
    std::vector<float> inv(Tp, 0.f);
    for (int t = 0; t < Tp; ++t) {
      float m = t < T ? mx[t] : 0.f;
      S[(size_t)g * Tp + t] = m > 0.f ? m / 127.f : 0.f;
      inv[t] = m > 0.f ? 127.f / m : 0.f;
    }
    for (int c = g * G; c < g * G + G; ++c) {
      const float* r = x.row(c);
      const int k8 = c / 8, kk = c % 8;
      for (int t = 0; t < Tp; ++t) {
        int q = t < T ? (int)std::nearbyint(r[t] * inv[t]) : 0;
        q = std::min(127, std::max(-127, q));
        qx[((size_t)(t / 2) * k8n + k8) * 16 + (t % 2) * 8 + kk] = (int8_t)q;
      }
    }
  });
}

void tile_i8(const LinearI8& w, const int8_t* qx, const float* S, int Tp, int cb, int t0, const Act& y,
             const Epilogue& e) {
  const int k8n = w.Cin / 8, ng = w.Cin / G;
  float32x4_t out[16];
  for (int i = 0; i < 16; ++i) out[i] = vdupq_n_f32(0.f);
  const int8_t* wa = w.w + (size_t)cb * k8n * 64;
  const int8_t* xb[4];
  for (int j = 0; j < 4; ++j) xb[j] = qx + (size_t)(t0 / 2 + j) * k8n * 16;
  for (int g = 0; g < ng; ++g) {
    int32x4_t a[16];
    for (int i = 0; i < 16; ++i) a[i] = vdupq_n_s32(0);
    for (int kk = 0; kk < G / 8; ++kk) {
      const int k8 = g * (G / 8) + kk;
      const int8_t* ap = wa + (size_t)k8 * 64;
      int8x16_t A0 = vld1q_s8(ap), A1 = vld1q_s8(ap + 16), A2 = vld1q_s8(ap + 32), A3 = vld1q_s8(ap + 48);
      int8x16_t B0 = vld1q_s8(xb[0] + k8 * 16), B1 = vld1q_s8(xb[1] + k8 * 16), B2 = vld1q_s8(xb[2] + k8 * 16),
                B3 = vld1q_s8(xb[3] + k8 * 16);
      a[0] = vmmlaq_s32(a[0], A0, B0); a[1] = vmmlaq_s32(a[1], A0, B1);
      a[2] = vmmlaq_s32(a[2], A0, B2); a[3] = vmmlaq_s32(a[3], A0, B3);
      a[4] = vmmlaq_s32(a[4], A1, B0); a[5] = vmmlaq_s32(a[5], A1, B1);
      a[6] = vmmlaq_s32(a[6], A1, B2); a[7] = vmmlaq_s32(a[7], A1, B3);
      a[8] = vmmlaq_s32(a[8], A2, B0); a[9] = vmmlaq_s32(a[9], A2, B1);
      a[10] = vmmlaq_s32(a[10], A2, B2); a[11] = vmmlaq_s32(a[11], A2, B3);
      a[12] = vmmlaq_s32(a[12], A3, B0); a[13] = vmmlaq_s32(a[13], A3, B1);
      a[14] = vmmlaq_s32(a[14], A3, B2); a[15] = vmmlaq_s32(a[15], A3, B3);
    }
    const float* sg = S + (size_t)g * Tp + t0;
    for (int j = 0; j < 4; ++j) {
      float sv[4] = {sg[2 * j], sg[2 * j + 1], sg[2 * j], sg[2 * j + 1]};
      float32x4_t s = vld1q_f32(sv);
      for (int p = 0; p < 4; ++p) out[p * 4 + j] = vfmaq_f32(out[p * 4 + j], vcvtq_f32_s32(a[p * 4 + j]), s);
    }
  }
  // out[p*4+j] = [row 2p: tok 2j, 2j+1 | row 2p+1: tok 2j, 2j+1]
  float o[16][4];
  for (int i = 0; i < 16; ++i) vst1q_f32(o[i], out[i]);
  for (int r = 0; r < 8; ++r) {
    const int co = cb * 8 + r;
    if (co >= w.Cout) break;
    const float sw = w.sw[co], b = w.b ? w.b[co] : 0.f;
    float* yr = y.row(co);
    const float* rr = e.res ? e.res->row(co) : nullptr;
    for (int c = 0; c < 8; ++c) {
      const int t = t0 + c;
      if (t >= y.L) break;
      float v = o[(r / 2) * 4 + c / 2][(r % 2) * 2 + c % 2] * sw + b;
      if (rr) v = v + rr[t];
      if (e.divide) v = v / e.scale;
      else if (e.scale != 1.f) v = v * e.scale;
      yr[t] = v;
    }
  }
}

}  // namespace

void linear_i8(ThreadPool& tp, Scratch& s, const LinearI8& w, const Act& x, const Act& y, const Epilogue& e) {
  BB_CHECK(i8mm_supported(), "linear_i8: CPU lacks I8MM");
  BB_CHECK(x.C == w.Cin && y.C == w.Cout && x.L == y.L && w.Cin % G == 0, "linear_i8: shape");
  const int T = x.L, Tp = round_up(T, 8), k8n = w.Cin / 8;
  Buf qbuf(s, ((size_t)Tp / 2 * k8n * 16 + 3) / 4), sbuf(s, (size_t)(w.Cin / G) * Tp);
  int8_t* qx = reinterpret_cast<int8_t*>(qbuf.p());
  quantize_x(tp, x, Tp, qx, sbuf.p());
  const int nCB = (w.Cout + 7) / 8, nTB = Tp / 8;
  const int want = 4 * tp.size();
  int grp = std::max(1, std::min(nCB, nCB * nTB / std::max(1, want)));
  int nGrp = (nCB + grp - 1) / grp;
  tp.parallel_for(nGrp * nTB, [&](int task) {
    int gi = task / nTB, tb = task % nTB;
    for (int cb = gi * grp; cb < std::min(nCB, gi * grp + grp); ++cb) tile_i8(w, qx, sbuf.p(), Tp, cb, tb * 8, y, e);
  });
}

#else

void linear_i8(ThreadPool&, Scratch&, const LinearI8&, const Act&, const Act&, const Epilogue&) {
  fail("linear_i8: this build has no I8MM kernels");
}

#endif

// Weight packing is plain C++ (no I8MM instructions), usable on any CPU.
void pack_i8(const ConvW& w32, std::vector<int8_t>& qw, std::vector<float>& sw) {
  BB_CHECK(w32.K == 1 && w32.Cin % 8 == 0, "pack_i8: linear weights with Cin % 8 == 0 only");
  const int Cout = w32.Cout, Cin = w32.Cin, nCB = (Cout + 7) / 8, k8n = Cin / 8;
  auto W = [&](int co, int ci) { return w32.w[((size_t)(co / 8) * Cin + ci) * 8 + co % 8]; };
  sw.assign((size_t)nCB * 8, 0.f);
  qw.assign((size_t)nCB * k8n * 64, 0);
  for (int co = 0; co < Cout; ++co) {
    float m = 0.f;
    for (int ci = 0; ci < Cin; ++ci) m = std::max(m, std::fabs(W(co, ci)));
    const float s = m > 0.f ? m / 127.f : 0.f, inv = m > 0.f ? 127.f / m : 0.f;
    sw[co] = s;
    const int cb = co / 8, p = (co % 8) / 2, i = co % 2;
    for (int ci = 0; ci < Cin; ++ci) {
      int q = std::min(127, std::max(-127, (int)std::nearbyint(W(co, ci) * inv)));
      qw[(((size_t)cb * k8n + ci / 8) * 4 + p) * 16 + i * 8 + ci % 8] = (int8_t)q;
    }
  }
}

}  // namespace bb
