// Vectorised float math (NEON) with scalar fallbacks: sin, exp, tanh.
// Cephes single-precision polynomials; ~1-2 ulp for the argument ranges the model produces (|x| < ~1e4 for
// sin). NOT used where PyTorch's exact rounding matters (the harmonic source phase, the duration path's
// LSTMs); used in Snake, GELU and the attention softmax, whose stages tolerate it (see engine/README.md).
#pragma once
#include <cmath>
#include <cstdint>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define BB_VMATH_NEON 1
#endif

namespace bb {

#if BB_VMATH_NEON
inline float32x4_t vsin(float32x4_t x) {
  const float32x4_t two_over_pi = vdupq_n_f32(0.63661977236758134f);
  // j = round(x * 2/pi); r = x - j * pi/2 (three-part Cody-Waite)
  float32x4_t jf = vrndnq_f32(vmulq_f32(x, two_over_pi));
  int32x4_t j = vcvtq_s32_f32(jf);
  float32x4_t r = vfmsq_f32(x, jf, vdupq_n_f32(1.5703125f));
  r = vfmsq_f32(r, jf, vdupq_n_f32(4.837512969970703125e-4f));
  r = vfmsq_f32(r, jf, vdupq_n_f32(7.54978995489188216e-8f));
  float32x4_t z = vmulq_f32(r, r);
  // sin(r)
  float32x4_t ps = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), z, vdupq_n_f32(-1.9515295891e-4f));
  ps = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), z, ps);
  ps = vfmaq_f32(r, vmulq_f32(r, z), ps);
  // cos(r)
  float32x4_t pc = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), z, vdupq_n_f32(2.443315711809948e-5f));
  pc = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), z, pc);
  pc = vfmaq_f32(vdupq_n_f32(-0.5f), z, pc);
  pc = vfmaq_f32(vdupq_n_f32(1.f), z, pc);
  // quadrant: 0 sin, 1 cos, 2 -sin, 3 -cos
  uint32x4_t q = vreinterpretq_u32_s32(j);
  uint32x4_t use_cos = vtstq_u32(q, vdupq_n_u32(1));
  uint32x4_t neg = vtstq_u32(q, vdupq_n_u32(2));
  float32x4_t res = vbslq_f32(use_cos, pc, ps);
  res = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(res), vandq_u32(neg, vdupq_n_u32(0x80000000u))));
  // Accurate for |x| < ~1e5; beyond that the reduction loses precision, so at least stay bounded like sin.
  return vminq_f32(vmaxq_f32(res, vdupq_n_f32(-1.f)), vdupq_n_f32(1.f));
}

inline float32x4_t vexp(float32x4_t x) {
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
  float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), r, vdupq_n_f32(1.9875691500e-4f));
  p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), r, p);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), r, p);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), r, p);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), r, p);
  p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), vmulq_f32(r, r), p);
  int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

// tanh(x) = sign(x) * (1 - 2 / (exp(2|x|) + 1)); small |x| uses the odd polynomial for relative accuracy.
inline float32x4_t vtanh(float32x4_t x) {
  float32x4_t ax = vabsq_f32(x);
  float32x4_t e = vexp(vmulq_f32(vminq_f32(ax, vdupq_n_f32(9.f)), vdupq_n_f32(2.f)));
  float32x4_t big = vsubq_f32(vdupq_n_f32(1.f), vdivq_f32(vdupq_n_f32(2.f), vaddq_f32(e, vdupq_n_f32(1.f))));
  // |x| < 0.625: Cephes tanhf polynomial
  float32x4_t z = vmulq_f32(x, x);
  float32x4_t p = vfmaq_f32(vdupq_n_f32(2.06390887954e-2f), z, vdupq_n_f32(-5.70498872745e-3f));
  p = vfmaq_f32(vdupq_n_f32(-5.37397155531e-2f), z, p);
  p = vfmaq_f32(vdupq_n_f32(1.33314422036e-1f), z, p);
  p = vfmaq_f32(vdupq_n_f32(-3.33332819422e-1f), z, p);
  float32x4_t small = vfmaq_f32(ax, vmulq_f32(ax, z), p);
  float32x4_t r = vbslq_f32(vcltq_f32(ax, vdupq_n_f32(0.625f)), small, big);
  return vbslq_f32(vdupq_n_u32(0x80000000u), x, r);  // copy sign of x
}
// Accurate sin of float arguments up to |x| ~ 1e7 (the harmonic source's phases reach ~1e6 rad): computed in
// double (two-part Cody-Waite reduction by pi/2 with fdlibm's pio2_1 / pio2_1t, fdlibm kernel polynomials) and
// rounded to float, so it is correctly rounded in nearly every case: at least as accurate as libm sinf.
inline float64x2_t vsin_d(float64x2_t x) {
  const float64x2_t inv = vdupq_n_f64(6.36619772367581382433e-01);  // 2/pi
  float64x2_t j = vrndnq_f64(vmulq_f64(x, inv));
  float64x2_t r = vfmsq_f64(x, j, vdupq_n_f64(1.57079632673412561417e+00));  // pio2_1 (33 bits)
  r = vfmsq_f64(r, j, vdupq_n_f64(6.07710050650619224932e-11));               // pio2_1t
  float64x2_t z = vmulq_f64(r, r);
  float64x2_t ps = vfmaq_f64(vdupq_n_f64(-2.50507602534068634195e-08), z, vdupq_n_f64(1.58969099521155010221e-10));
  ps = vfmaq_f64(vdupq_n_f64(2.75573137070700676789e-06), z, ps);
  ps = vfmaq_f64(vdupq_n_f64(-1.98412698298579493134e-04), z, ps);
  ps = vfmaq_f64(vdupq_n_f64(8.33333333332248946124e-03), z, ps);
  ps = vfmaq_f64(vdupq_n_f64(-1.66666666666666324348e-01), z, ps);
  ps = vfmaq_f64(r, vmulq_f64(r, z), ps);
  float64x2_t pc = vfmaq_f64(vdupq_n_f64(2.08757232129817482790e-09), z, vdupq_n_f64(-1.13596475577881948265e-11));
  pc = vfmaq_f64(vdupq_n_f64(-2.75573143513906633035e-07), z, pc);
  pc = vfmaq_f64(vdupq_n_f64(2.48015872894767294178e-05), z, pc);
  pc = vfmaq_f64(vdupq_n_f64(-1.38888888888741095749e-03), z, pc);
  pc = vfmaq_f64(vdupq_n_f64(4.16666666666666019037e-02), z, pc);
  pc = vfmaq_f64(vdupq_n_f64(-0.5), z, pc);  // cos(r) = 1 + z (-0.5 + z C(z))
  pc = vfmaq_f64(vdupq_n_f64(1.0), z, pc);
  uint64x2_t q = vreinterpretq_u64_s64(vcvtq_s64_f64(j));
  uint64x2_t use_cos = vtstq_u64(q, vdupq_n_u64(1)), neg = vtstq_u64(q, vdupq_n_u64(2));
  float64x2_t res = vbslq_f64(use_cos, pc, ps);
  return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(res), vandq_u64(neg, vdupq_n_u64(0x8000000000000000ull))));
}
inline float32x4_t vsin_accurate(float32x4_t x) {
  float64x2_t lo = vsin_d(vcvt_f64_f32(vget_low_f32(x))), hi = vsin_d(vcvt_high_f64_f32(x));
  return vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi));
}
#endif

}  // namespace bb
