#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "kernels.h"
#include "threadpool.h"
#include "weights.h"

namespace kt {

struct Config {
  int hidden, style, n_token, max_dur, n_layer, te_kernel, dec_ch;
  int alb_emb, alb_hidden, alb_layers, alb_heads, alb_ffn, alb_maxpos;
  int n_fft, hop;
};

class Model {
 public:
  explicit Model(const std::string& path);
  Weights w;
  Config cfg{};
  // fp16 copies of the generator resblock / noise_res conv weights (built at load when the CPU has fp16)
  bool has_f16() const { return !w16_.empty(); }
  ConvW16 conv16(const std::string& name, int Cout, int Cin, int K, bool bias = true) const;
  // int8 copies of ALBERT's projections (about 5.5 MB for nano), built on first use by a FAST context.
  void ensure_albert_i8() const;
  LinearI8 linear8(const std::string& name) const;

 private:
  std::unordered_map<std::string, std::vector<uint16_t>> w16_;
  struct I8 { std::vector<int8_t> q; std::vector<float> s; };
  mutable std::unordered_map<std::string, I8> w8_;
  mutable std::once_flag i8_once_;
};

// FAST = FP16_VOCODER (where available) + int8 ALBERT (needs I8MM); durations may differ by +-1 frame.
enum class Precision { FP32 = 0, FP16_VOCODER = 1, FAST = 2 };

using DumpFn = std::function<void(const char*, const float*, int, const int64_t*)>;

// The hand-off between the front half (text -> prosody) and the back half (prosody -> audio).
struct Prosody {
  int F = 0;                      // duration frames
  std::vector<int32_t> dur;       // per token
  std::vector<float> F0, N;       // [2F]
  std::vector<float> asr;         // [hidden][F], text encoder expanded to frames
  std::vector<float> style;       // 256
};

class Context {
 public:
  Context(const Model& m, int threads);
  int64_t synthesize(const int32_t* tokens, int n, const float* style, float speed);
  // n chunks, pipelined (front of chunk i+1 overlaps back of chunk i). on_audio(i) is called with chunk i's
  // audio in wav/durations; returning false stops early. Returns the number of chunks delivered.
  int synthesize_batch(int n, const int32_t* const* tokens, const int* n_tokens, const float* const* styles,
                       float speed, const std::function<bool(int)>& on_audio);
  void set_noise(const float* p, int64_t n) { noise_.assign(p, p + n); has_noise_ = true; }
  void set_seed(uint64_t s) { seed_ = s; }
  void set_dump(DumpFn f) { dump_ = std::move(f); }
  bool pin(const std::vector<int>& cpus) { return tp_.pin(cpus); }
  void trim() { s_.trim(); }
  // FP16_VOCODER runs the generator's resblock convolutions in fp16 (fp32 without Model::has_f16()).
  void set_precision(Precision p);
  Precision precision() const { return prec_; }
  bool albert_i8() const { return alb_i8_; }
  void set_f16_flush(int n) { f16_flush_ = n < 1 ? 1 : n; }

  std::vector<float> wav;
  // per-stage wall time of the last synthesize (ms), filled when KT_PROFILE is set in the environment
  std::vector<std::pair<std::string, double>> profile;
  std::vector<int32_t> durations;
  size_t peak_bytes = 0;

 private:
  Prosody front(const int32_t* tok, int T, const float* style, float speed);
  void back(const Prosody& pr);
  std::unique_ptr<Context> front_, back_;  // pipeline helpers (synthesize_batch)

  // stages
  Tensor text_encoder(const int32_t* tok, int T);
  Tensor albert(const int32_t* tok, int T);
  Tensor duration_encoder(const Act& d_en, const float* sp);
  void durations_from(const Act& d, float speed, std::vector<float>& raw);
  Tensor adain_res(const Act& x, const std::string& pre, int dout, bool up, bool affine, const float* st,
                   bool decoder_scale);
  void adain_fold(const std::string& pre, const Act& x, bool affine, const float* st, float* A, float* B,
                  const double* sums = nullptr);
  void resblock1(const Act& x, const std::string& pre, int k, const float* sa);
  void source(const float* F0, int nF0, std::vector<float>& har_src, Tensor& har);
  void generator(Tensor& x, const float* sa, const float* F0, int nF0, const Tensor& har);
  void istft(const Act& post);

  void mark(const char* stage);
  bool prof_on_ = false;
  double prof_t_ = 0;

  void dump_act(const char* name, const Act& a, bool transpose, int lead = 1);
  void dump_vec(const char* name, const float* p, std::vector<int64_t> shape);

  const Model& m_;
  const Config& c_;
  ThreadPool tp_;
  Scratch s_;
  DumpFn dump_;
  std::vector<float> noise_;
  bool has_noise_ = false;
  uint64_t seed_ = 0;
  Precision prec_ = Precision::FP32;
  bool alb_i8_ = false;  // FAST with I8MM present
  int f16_flush_ = 16;
};

}  // namespace kt
