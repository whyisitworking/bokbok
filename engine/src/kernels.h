// Compute kernels. All activations are channel-major Act (see common.h).
#pragma once
#include "common.h"
#include "threadpool.h"
#include "weights.h"

#include <vector>

namespace kt {

// y = (conv(x) + b + res) * scale     or, with divide, (conv(x) + b + res) / scale
// (res optional; y may alias res, never x)
// conv(x)[co, t] = sum_{k, ci} W[co, ci, k] * x[ci, t + k*dil - pad], stride 1. y.L decides the output length.
struct Epilogue {
  const Act* res = nullptr;
  float scale = 1.f;
  bool divide = false;
  // Optional output: per-channel sums of the final y over [0, y.L): stats[2c] = sum y, stats[2c+1] = sum y^2
  // (double). Lets the next AdaIN skip its own pass over y.
  double* stats = nullptr;
};
// internal: sum per-task partials / compute sums with a pass over y
void reduce_parts(const std::vector<double>& parts, int n, int C, double* out);
void sums_pass(const Act& y, double* out);
// mean and 1/sqrt(var + eps) from Epilogue::stats sums (same formula as channel_stats)
void stats_to_norm(const double* sums, int C, int L, float eps, float* mean, float* rstd);
void conv1d(ThreadPool& tp, const ConvW& w, const Act& x, const Act& y, int dil, int pad, const Epilogue& e = {});

// Apple builds: conv1d goes through Accelerate (the CPU's matrix unit) unless KT_ACCELERATE=0.
bool accelerate_enabled();

// Which micro-kernel variant this CPU uses ("lane" or "dup"; decided on the first conv1d call).
const char* conv_variant();

// Plain reference implementation of the same op, for tests.
void conv1d_ref(const ConvW& w, const Act& x, const Act& y, int dil, int pad, const Epilogue& e = {});

enum class Act1 { None, Leaky, Snake };

// ---- fp16 path (ARMv8.2 FEAT_FP16; see kernels_fp16.cpp) ----
// True when this CPU can run the fp16 kernels (Android/Linux: HWCAP_ASIMDHP; Apple arm64: always).
bool fp16_supported();
// Packed fp16 weights, same layout as ConvW: [ceil(Cout/8)][K][Cin][8].
struct ConvW16 {
  const uint16_t* w = nullptr;
  const float* b = nullptr;
  int Cout = 0, Cin = 0, K = 0;
};
// y (fp32) = epilogue(conv(x16) + b): fp16 multiplies, fp16 partial sums flushed into fp32 every
// `flush` input channels (all taps count). Requires fp16_supported().
void conv1d_f16(ThreadPool& tp, const ConvW16& w, const Act16& x, const Act& y, int dil, int pad,
                const Epilogue& e = {}, int flush = 16);
// Which fp16 micro-kernel variant this CPU uses ("lane", "dup", or "none" before the first call).
const char* conv_variant16();
// affine_act with an fp16 output (computed in fp32, rounded to nearest half).
void affine_act_f16(ThreadPool& tp, const Act& x, const Act16& y, const float* A, const float* B, Act1 act,
                    float slope = 0.f, const float* alpha = nullptr);
// fp32 packed weights -> fp16 (round to nearest).
void to_f16(const float* src, uint16_t* dst, size_t n);

// ---- int8 path (ARMv8.6 FEAT_I8MM; see kernels_i8.cpp) ----
// True when this CPU has I8MM (Android/Linux: HWCAP2_I8MM; Apple: hw.optional.arm.FEAT_I8MM).
bool i8mm_supported();
// int8 linear layer packed for SMMLA: w [ceil(Cout/8)][Cin/8][4 row pairs][2 rows][8], per-row scale sw.
struct LinearI8 {
  const int8_t* w = nullptr;
  const float* sw = nullptr;
  const float* b = nullptr;
  int Cout = 0, Cin = 0;
};
// y = epilogue(dequant(int8(W) x int8(x)) + b), activations quantised per token per 64 input channels.
void linear_i8(ThreadPool& tp, Scratch& s, const LinearI8& w, const Act& x, const Act& y, const Epilogue& e = {});
// Quantise and pack a K=1 fp32 conv weight (any CPU).
void pack_i8(const ConvW& w32, std::vector<int8_t>& qw, std::vector<float>& sw);

// Per-channel mean and 1/sqrt(var + eps) over [0, L) (biased variance), accumulated in double.
void channel_stats(ThreadPool& tp, const Act& x, float eps, float* mean, float* rstd);

// y[c, t] = act(x[c, t] * A[c] + B[c]); Leaky uses `slope`, Snake uses alpha[c]: v + (1/a) sin(a v)^2.
void affine_act(ThreadPool& tp, const Act& x, const Act& y, const float* A, const float* B, Act1 act,
                float slope = 0.f, const float* alpha = nullptr);

// y = leaky_relu(x, slope) (y may alias x)
void leaky(ThreadPool& tp, const Act& x, const Act& y, float slope);

// LayerNorm over channels for every time step: y = (x - mean_c) / sqrt(var_c + eps) * (g ? g : 1) + (b ? b : 0)
// (y may alias x).
void layernorm_c(ThreadPool& tp, const Act& x, const Act& y, const float* g, const float* b, float eps);

// In place: gelu_new(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
void gelu_new(float* p, int n);
// In place: p = softmax(p * scale)
void softmax_scaled(float* p, int n, float scale);
// sum_i a[i] * b[i] (4 interleaved accumulators)
float dot(const float* a, const float* b, int n);

// out[n] = W[n, :] . v + b[n]   (W row major [N, K])
void matvec(const float* W, const float* b, const float* v, int N, int K, float* out);

// Bidirectional single-layer LSTM over x [In, T] -> y [2H, T] (rows 0..H-1 forward, H..2H-1 backward).
// `ih` is the fused input projection [8H, In] (b_ih + b_hh folded in), hhT is [2][H][4H].
void bilstm(ThreadPool& tp, Scratch& s, const ConvW& ih, const float* hhT, int H, const Act& x, const Act& y);

}  // namespace kt
