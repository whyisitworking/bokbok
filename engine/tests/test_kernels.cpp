// Kernel unit tests: the NEON/tiled conv1d against the plain reference over the shapes the model uses,
// plus thread-pool sanity. Exit status 0 = pass.
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"
#include "vmath.h"

using namespace bb;

static int failures = 0;

static void check_conv(ThreadPool& tp, int Cout, int Cin, int K, int dil, int pad, int Lin, int Lout, bool res,
                       float scale, bool divide) {
  Scratch s;
  std::mt19937 rng(Cout * 131 + Cin * 7 + K + dil * 3 + Lin);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> packed((size_t)round_up(Cout, 8) * K * Cin, 0.f), bias(Cout);
  for (int co = 0; co < Cout; ++co)
    for (int ci = 0; ci < Cin; ++ci)
      for (int k = 0; k < K; ++k)
        packed[(((size_t)(co / 8) * K + k) * Cin + ci) * 8 + co % 8] = nd(rng) / std::sqrt((float)Cin * K);
  for (auto& b : bias) b = nd(rng);
  ConvW w{packed.data(), bias.data(), Cout, Cin, K};
  Tensor x(s, Cin, Lin), y(s, Cout, Lout), yr(s, Cout, Lout), r(s, Cout, Lout), r2(s, Cout, Lout);
  for (int c = 0; c < Cin; ++c)
    for (int t = 0; t < Lin; ++t) x.a().at(c, t) = nd(rng);
  for (int c = 0; c < Cout; ++c)
    for (int t = 0; t < Lout; ++t) r.a().at(c, t) = r2.a().at(c, t) = nd(rng);
  Epilogue e;
  e.scale = scale;
  e.divide = divide;
  if (res) e.res = &r.a();
  conv1d(tp, w, x, y, dil, pad, e);
  Epilogue e2 = e;
  if (res) e2.res = &r2.a();
  conv1d_ref(w, x, yr, dil, pad, e2);
  double err = 0, ref = 0;
  for (int c = 0; c < Cout; ++c)
    for (int t = 0; t < Lout; ++t) {
      double d = y.a().at(c, t) - yr.a().at(c, t);
      err += d * d;
      ref += (double)yr.a().at(c, t) * yr.a().at(c, t);
    }
  // halos must stay zero
  bool halo_ok = true;
  for (int c = 0; c < Cout; ++c) {
    for (int t = -PAD; t < 0; ++t) halo_ok &= y.a().at(c, t) == 0.f;
    for (int t = Lout; t < Lout + PAD; ++t) halo_ok &= y.a().at(c, t) == 0.f;
  }
  double rel = std::sqrt(err / (ref + 1e-30));
  bool ok = rel < 2e-6 && halo_ok;
  if (!ok) ++failures;
  std::printf("%s conv Cout=%d Cin=%d K=%d dil=%d pad=%d L=%d->%d res=%d: rel %.2e halo %s\n", ok ? "ok  " : "FAIL",
              Cout, Cin, K, dil, pad, Lin, Lout, res, rel, halo_ok ? "ok" : "DIRTY");
}

#include <chrono>
#include <cstring>
#include <string>
// fp16 conv vs the double-precision reference. Reports the total error (fp16 inputs + weights + partial
// sums) and the accumulation-only part (reference run on the same fp16-rounded inputs and weights).
static float h2f(uint16_t h) {
  uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, x;
  if (e == 0) { if (!m) x = s; else { e = 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3ff; x = s | ((e + 112) << 23) | (m << 13); } }
  else if (e == 31) x = s | 0x7f800000u | (m << 13);
  else x = s | ((e + 112) << 23) | (m << 13);
  float f; std::memcpy(&f, &x, 4); return f;
}
static void check_conv_f16(ThreadPool& tp, int C, int K, int dil, int L, int flush, double limit) {
  if (!fp16_supported()) return;
  Scratch s;
  std::mt19937 rng(C * 31 + K + dil + flush);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int pad = (K * dil - dil) / 2;
  std::vector<float> w32((size_t)C * K * C), b(C), wq(w32.size());
  for (auto& v : w32) v = nd(rng) / std::sqrt((float)C * K);
  for (auto& v : b) v = nd(rng) * 0.1f;
  std::vector<uint16_t> w16(w32.size());
  to_f16(w32.data(), w16.data(), w16.size());
  for (size_t i = 0; i < wq.size(); ++i) wq[i] = h2f(w16[i]);
  Tensor x(s, C, L), xq(s, C, L), y(s, C, L), yr(s, C, L), yq(s, C, L);
  Tensor16 x16(s, C, L);
  std::vector<float> one(C, 1.f), zero(C, 0.f);
  for (int c = 0; c < C; ++c) for (int t = 0; t < L; ++t) x.a().at(c, t) = nd(rng) * 3.f;
  affine_act_f16(tp, x, x16, one.data(), zero.data(), Act1::None);
  for (int c = 0; c < C; ++c) for (int t = 0; t < L; ++t) xq.a().at(c, t) = h2f(x16.a().row(c)[t]);
  conv1d_f16(tp, ConvW16{w16.data(), b.data(), C, C, K}, x16, y, dil, pad, {}, flush);
  conv1d_ref(ConvW{w32.data(), b.data(), C, C, K}, x, yr, dil, pad);
  conv1d_ref(ConvW{wq.data(), b.data(), C, C, K}, xq, yq, dil, pad);
  double e1 = 0, e2 = 0, r = 0;
  for (int c = 0; c < C; ++c) for (int t = 0; t < L; ++t) {
    double v = y.a().at(c, t);
    e1 += (v - yr.a().at(c, t)) * (v - yr.a().at(c, t));
    e2 += (v - yq.a().at(c, t)) * (v - yq.a().at(c, t));
    r += (double)yr.a().at(c, t) * yr.a().at(c, t);
  }
  double t1 = std::sqrt(e1 / r), t2 = std::sqrt(e2 / r);
  bool ok = t1 < limit;
  if (!ok) ++failures;
  std::printf("%s conv_f16 C=%d K=%d dil=%d flush=%4d: rel err total %.2e, accumulation only %.2e\n",
              ok ? "ok  " : "FAIL", C, K, dil, flush, t1, t2);
}

// int8 linear vs (a) an exact reference on the same quantised values, (b) the fp32 result.
static void check_linear_i8(ThreadPool& tp, int Cout, int Cin, int T) {
  if (!i8mm_supported()) return;
  Scratch s;
  std::mt19937 rng(Cout + Cin + T);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> packed((size_t)round_up(Cout, 8) * Cin, 0.f), b(Cout);
  for (int co = 0; co < Cout; ++co)
    for (int ci = 0; ci < Cin; ++ci) packed[((size_t)(co / 8) * Cin + ci) * 8 + co % 8] = nd(rng) / std::sqrt((float)Cin);
  for (auto& v : b) v = nd(rng) * 0.1f;
  ConvW w32{packed.data(), b.data(), Cout, Cin, 1};
  std::vector<int8_t> qw;
  std::vector<float> sw;
  pack_i8(w32, qw, sw);
  Tensor x(s, Cin, T), y(s, Cout, T), yf(s, Cout, T), res(s, Cout, T);
  for (int c = 0; c < Cin; ++c)
    for (int t = 0; t < T; ++t) x.a().at(c, t) = nd(rng) * (c % 97 == 0 ? 20.f : 1.f);  // a few outlier channels
  for (int c = 0; c < Cout; ++c)
    for (int t = 0; t < T; ++t) res.a().at(c, t) = nd(rng);
  Epilogue e;
  e.res = &res.a();
  linear_i8(tp, s, LinearI8{qw.data(), sw.data(), b.data(), Cout, Cin}, x, y, e);
  conv1d_ref(w32, x, yf, 1, 0, e);
  // exact reference: same quantisation, double accumulation
  double ee = 0, eq = 0, r = 0;
  for (int t = 0; t < T; ++t) {
    std::vector<double> sx(Cin / 64);
    std::vector<int> qx(Cin);
    for (int g = 0; g < Cin / 64; ++g) {
      float m = 0.f;
      for (int c = g * 64; c < g * 64 + 64; ++c) m = std::max(m, std::fabs(x.a().at(c, t)));
      sx[g] = m > 0 ? m / 127.f : 0.f;
      float inv = m > 0 ? 127.f / m : 0.f;
      for (int c = g * 64; c < g * 64 + 64; ++c) qx[c] = std::min(127, std::max(-127, (int)std::nearbyint(x.a().at(c, t) * inv)));
    }
    for (int co = 0; co < Cout; ++co) {
      double acc = 0;
      for (int g = 0; g < Cin / 64; ++g) {
        long long gs = 0;
        for (int c = g * 64; c < g * 64 + 64; ++c)
          gs += (long long)qw[(((size_t)(co / 8) * (Cin / 8) + c / 8) * 4 + (co % 8) / 2) * 16 + (co % 2) * 8 + c % 8] * qx[c];
        acc += (double)sx[g] * gs;
      }
      double ref = acc * sw[co] + b[co] + res.a().at(co, t);
      double v = y.a().at(co, t);
      ee += (v - ref) * (v - ref);
      eq += (v - yf.a().at(co, t)) * (v - yf.a().at(co, t));
      r += ref * ref;
    }
  }
  double re = std::sqrt(ee / r), rq = std::sqrt(eq / r);
  bool ok = re < 1e-5 && rq < 2e-2;
  if (!ok) ++failures;
  std::printf("%s linear_i8 %dx%d T=%d: vs exact-int8 reference %.1e, vs fp32 %.1e\n", ok ? "ok  " : "FAIL", Cout, Cin,
              T, re, rq);
}

static void bench(int threads) {
  ThreadPool tp(threads);
  struct S { const char* name; int Cout, Cin, K, dil, pad, L; };
  const S shapes[] = {{"albert qkv 2304x768 T=100", 2304, 768, 1, 1, 0, 100},
                      {"albert ffn 2048x768 T=300", 2048, 768, 1, 1, 0, 300},
                      {"gen1 48x48 k11 d5", 48, 48, 11, 5, 25, 48000},
                      {"gen1 48x48 k3 d1", 48, 48, 3, 1, 1, 48000},
                      {"gen0 96x96 k7 d3", 96, 96, 7, 3, 9, 8000},
                      {"pred 256x256 k3", 256, 256, 3, 1, 1, 400}};
  for (const auto& sh : shapes) {
    Scratch s;
    std::vector<float> w((size_t)round_up(sh.Cout, 8) * sh.K * sh.Cin, 0.01f), b(sh.Cout, 0.f);
    ConvW cw{w.data(), b.data(), sh.Cout, sh.Cin, sh.K};
    Tensor x(s, sh.Cin, sh.L), y(s, sh.Cout, sh.L);
    for (int c = 0; c < sh.Cin; ++c) for (int t = 0; t < sh.L; ++t) x.a().at(c, t) = 0.5f;
    conv1d(tp, cw, x, y, sh.dil, sh.pad);
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
      auto a = std::chrono::steady_clock::now();
      conv1d(tp, cw, x, y, sh.dil, sh.pad);
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
    }
    double macs = (double)sh.Cout * sh.Cin * sh.K * sh.L;
    if (i8mm_supported() && sh.K == 1) {
      std::vector<int8_t> qw;
      std::vector<float> sw;
      pack_i8(cw, qw, sw);
      double b8 = 1e30;
      for (int r = 0; r < 5; ++r) {
        auto a = std::chrono::steady_clock::now();
        linear_i8(tp, s, LinearI8{qw.data(), sw.data(), b.data(), sh.Cout, sh.Cin}, x, y);
        b8 = std::min(b8, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
      }
      std::printf("%-30s t=%d i8    %8.3f ms  %6.1f GMAC/s\n", sh.name, threads, b8 * 1e3,
                  (double)sh.Cout * sh.Cin * sh.L / b8 / 1e9);
    }
    if (fp16_supported() && sh.Cout <= 96) {
      std::vector<uint16_t> w16(w.size());
      to_f16(w.data(), w16.data(), w.size());
      Tensor16 x16(s, sh.Cin, sh.L);
      for (int c = 0; c < sh.Cin; ++c) std::fill(x16.a().row(c), x16.a().row(c) + sh.L, (uint16_t)0x3800);  // 0.5
      double b16 = 1e30;
      for (int r = 0; r < 5; ++r) {
        auto a = std::chrono::steady_clock::now();
        conv1d_f16(tp, ConvW16{w16.data(), b.data(), sh.Cout, sh.Cin, sh.K}, x16, y, sh.dil, sh.pad, {},
                   std::getenv("BB_F16_FLUSH") ? std::atoi(std::getenv("BB_F16_FLUSH")) : 16);
        b16 = std::min(b16, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
      }
      std::printf("%-30s t=%d f16-%s %8.3f ms  %6.1f GMAC/s\n", sh.name, threads, conv_variant16(), b16 * 1e3,
                  (double)sh.Cout * sh.Cin * sh.K * sh.L / b16 / 1e9);
    }
    std::printf("%-30s t=%d %s %8.3f ms  %6.1f GMAC/s\n", sh.name, threads, conv_variant(), best * 1e3, macs / best / 1e9);
  }
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "bench") {
    bench(argc > 2 ? std::atoi(argv[2]) : 1);
    return 0;
  }
  for (int threads : {1, 4}) {
    ThreadPool tp(threads);
    std::printf("-- threads %d\n", threads);
    // generator resblocks / noise_res (k 3, 7, 11; dilations 1, 3, 5), upsample phases, 1x1, ALBERT shapes
    check_conv(tp, 48, 48, 3, 1, 1, 1000, 1000, true, 1.f, false);
    check_conv(tp, 48, 48, 11, 5, 25, 997, 997, false, 1.f, false);
    check_conv(tp, 96, 96, 7, 3, 9, 333, 333, true, 0.5f, false);
    check_conv(tp, 22, 48, 7, 1, 3, 661, 661, false, 1.f, false);
    check_conv(tp, 96, 192, 2, 1, 1, 50, 51, false, 1.f, false);
    check_conv(tp, 96, 132, 2, 1, 0, 101, 100, false, 1.f, false);
    check_conv(tp, 2304, 768, 1, 1, 0, 37, 37, false, 1.f, false);
    check_conv(tp, 128, 256, 3, 1, 1, 13, 13, true, 1.41421356f, true);
    check_conv(tp, 1, 128, 1, 1, 0, 5, 5, false, 1.f, false);
    check_conv(tp, 50, 256, 1, 1, 0, 1, 1, false, 1.f, false);
  }
#if BB_VMATH_NEON
  // vector math against libm
  {
    double es = 0, ee = 0, et = 0;
    for (int i = -200000; i < 200000; ++i) {
      float x = i * 1e-3f;  // [-200, 200]
      float v[4] = {x, x * 0.5f, -x * 0.25f, x * 0.01f}, o[4];
      vst1q_f32(o, vsin(vld1q_f32(v)));
      for (int k = 0; k < 4; ++k) es = std::max(es, (double)std::fabs(o[k] - std::sin(v[k])));
      float w[4] = {x * 0.4f, -x * 0.4f, x * 0.01f, x * 0.001f};
      vst1q_f32(o, vexp(vld1q_f32(w)));
      for (int k = 0; k < 4; ++k) ee = std::max(ee, (double)std::fabs(o[k] - std::exp(w[k])) / std::exp(w[k]));
      float u[4] = {x * 0.05f, -x * 0.05f, x * 0.001f, x * 1e-5f};
      vst1q_f32(o, vtanh(vld1q_f32(u)));
      for (int k = 0; k < 4; ++k) et = std::max(et, (double)std::fabs(o[k] - std::tanh(u[k])));
    }
    // accurate sin (harmonic source): against double libm rounded to float, phases up to ~4e6 rad
    int mism = 0;
    double ea = 0;
    std::mt19937 rr(3);
    std::uniform_real_distribution<float> ud(-4e6f, 4e6f);
    for (int i = 0; i < 400000; ++i) {
      float v[4] = {ud(rr), ud(rr) * 1e-3f, ud(rr) * 1e-6f, (float)i * 0.37f}, o[4];
      vst1q_f32(o, vsin_accurate(vld1q_f32(v)));
      for (int k = 0; k < 4; ++k) {
        float ref = (float)std::sin((double)v[k]);
        if (o[k] != ref) ++mism;
        ea = std::max(ea, (double)std::fabs(o[k] - ref));
      }
    }
    std::printf("%s vsin_accurate: %d of 1600000 differ from correctly-rounded, max abs diff %.2e\n",
                mism < 200 && ea < 1.2e-7 ? "ok  " : "FAIL", mism, ea);
    if (!(mism < 200 && ea < 1.2e-7)) ++failures;
    bool ok = es < 2e-6 && ee < 4e-7 && et < 4e-7;
    if (!ok) ++failures;
    std::printf("%s vmath: sin abs %.2e, exp rel %.2e, tanh abs %.2e\n", ok ? "ok  " : "FAIL", es, ee, et);
  }
#endif
  {
    ThreadPool tp(4);
    for (int flush : {8, 16, 48, 100000}) {
      check_conv_f16(tp, 48, 11, 5, 2000, flush, flush > 64 ? 1e-2 : 2e-3);
      check_conv_f16(tp, 48, 3, 1, 2000, flush, flush > 64 ? 1e-2 : 2e-3);
      check_conv_f16(tp, 96, 7, 3, 500, flush, flush > 64 ? 1e-2 : 2e-3);
    }
  }
  {
    ThreadPool tp(4);
    check_linear_i8(tp, 2304, 768, 37);
    check_linear_i8(tp, 768, 2048, 13);
    check_linear_i8(tp, 768, 128, 1);
    check_linear_i8(tp, 2048, 768, 333);
  }
  // thread pool: many small jobs, results must be complete every time
  {
    ThreadPool tp(4);
    std::vector<int> v(1000);
    bool ok = true;
    for (int it = 0; it < 2000; ++it) {
      int n = 1 + it % 37;
      std::fill(v.begin(), v.begin() + n, 0);
      tp.parallel_for(n, [&](int i) { v[i] += i + 1; });
      for (int i = 0; i < n; ++i) ok &= v[i] == i + 1;
    }
    if (!ok) ++failures;
    std::printf("%s thread pool 2000 jobs\n", ok ? "ok  " : "FAIL");
  }
  // an exception in a parallel body is rethrown on the caller and the pool stays usable
  {
    ThreadPool tp(4);
    bool caught = false;
    try {
      tp.parallel_for(64, [&](int i) { if (i == 37) throw std::runtime_error("boom"); });
    } catch (const std::runtime_error&) { caught = true; }
    std::atomic<int> sum{0};
    tp.parallel_for(100, [&](int i) { sum += i; });
    bool ok = caught && sum == 4950;
    if (!ok) ++failures;
    std::printf("%s thread pool exception propagation\n", ok ? "ok  " : "FAIL");
  }
  std::printf(failures ? "%d FAILURES\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
