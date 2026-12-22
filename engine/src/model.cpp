// The KittenTTS 2 pico/nano forward pass (upstream kittentts2_tiny TorchModel.__call__), stage by stage.
// Comments name the upstream module each block reproduces. Float operation order follows PyTorch where it
// matters for rounding (noted inline).
#include "model.h"
#include "vmath.h"

#include "../include/kitten_tts.h"
#if KT_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>

namespace kt {

namespace {
constexpr float kPiF = 3.14159265358979323846f;

// splitmix64 -> two uniforms -> Box-Muller. Counter based, so any sample can be generated independently.
inline uint64_t mix(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
inline void gauss2(uint64_t seed, uint64_t i, float& a, float& b) {
  uint64_t r = mix(seed ^ mix(i));
  double u1 = ((r >> 11) + 1) * (1.0 / 9007199254740993.0);  // (0, 1]
  double u2 = (mix(r) >> 11) * (1.0 / 9007199254740992.0);    // [0, 1)
  double m = std::sqrt(-2.0 * std::log(u1));
  a = (float)(m * std::cos(2 * M_PI * u2));
  b = (float)(m * std::sin(2 * M_PI * u2));
}

// The decoder's additive noise (amplitude 0.003 voiced, 0.033 unvoiced) draws from a fixed table of 65,536
// N(0,1) values, indexed by a counter-based hash: one hash and one load per value instead of a Box-Muller
// transform. Built once per process, deterministic.
constexpr int kGaussBits = 16;
const float* gauss_table() {
  static std::vector<float> t = [] {
    std::vector<float> v(1u << kGaussBits);
    for (size_t i = 0; i < v.size(); i += 2) gauss2(0x6b69747465ULL, i, v[i], v[i + 1]);
    return v;
  }();
  return t.data();
}
}  // namespace

Model::Model(const std::string& path) : w(path) {
  auto v = w.i32("config");
  KT_CHECK(v.size() == 15, "config record");
  cfg = Config{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14]};
  KT_CHECK(cfg.style == 128 && cfg.n_fft == 20 && cfg.hop == 5, "unsupported model geometry");
  if (fp16_supported()) {
    // generator resblock + noise_res convs: the bulk of the vocoder's MACs
    for (const std::string& blk : {"gen.nres0", "gen.nres1", "gen.rb0", "gen.rb1", "gen.rb2", "gen.rb3"})
      for (const char* c : {".convs1.", ".convs2."})
        for (int j = 0; j < 3; ++j) {
          const std::string name = blk + c + std::to_string(j);
          ConvW f = w.conv(name);
          std::vector<uint16_t> h((size_t)round_up(f.Cout, 8) * f.K * f.Cin);
          to_f16(f.w, h.data(), h.size());
          w16_[name] = std::move(h);
        }
    // upsampler phases
    std::vector<std::pair<std::string, bool>> more;
    for (int r = 0; r < 10; ++r) more.push_back({"gen.ups0.ph" + std::to_string(r), false});
    for (int r = 0; r < 6; ++r) more.push_back({"gen.ups1.ph" + std::to_string(r), false});
    for (auto& [name, b] : more) {
      ConvW f = w.conv(name, -1, -1, -1, b);
      std::vector<uint16_t> h((size_t)round_up(f.Cout, 8) * f.K * f.Cin);
      to_f16(f.w, h.data(), h.size());
      w16_[name] = std::move(h);
    }
  }
  KT_CHECK(cfg.alb_heads > 0 && cfg.alb_hidden % cfg.alb_heads == 0 && cfg.alb_ffn % 64 == 0 &&
               cfg.hidden % 2 == 0 && cfg.dec_ch % 4 == 0 && cfg.n_layer > 0 && cfg.n_layer <= 8,
           "unsupported model geometry");
}

void Model::ensure_albert_i8() const {
  std::call_once(i8_once_, [this] {
    for (const char* n : {"bert.map", "bert.qkv", "bert.dense", "bert.ffn", "bert.ffn_out"}) {
      I8 q;
      pack_i8(w.conv(n), q.q, q.s);
      w8_[n] = std::move(q);
    }
  });
}

LinearI8 Model::linear8(const std::string& name) const {
  ConvW f = w.conv(name);
  auto it = w8_.find(name);
  KT_CHECK(it != w8_.end(), "no int8 copy of " + name);
  return LinearI8{it->second.q.data(), it->second.s.data(), f.b, f.Cout, f.Cin};
}

ConvW16 Model::conv16(const std::string& name, int Cout, int Cin, int K, bool bias) const {
  ConvW f = w.conv(name, Cout, Cin, K, bias);
  auto it = w16_.find(name);
  KT_CHECK(it != w16_.end(), "no fp16 copy of " + name);
  return ConvW16{it->second.data(), f.b, f.Cout, f.Cin, f.K};
}

Context::Context(const Model& m, int threads) : m_(m), c_(m.cfg), tp_(threads) {
  prof_on_ = std::getenv("KT_PROFILE") != nullptr;
  if (const char* p = std::getenv("KT_PRECISION")) {
    if (std::string(p) == "fp16" && m.has_f16()) set_precision(Precision::FP16_VOCODER);
    if (std::string(p) == "fast") set_precision(Precision::FAST);
  }
  if (const char* f = std::getenv("KT_F16_FLUSH")) set_f16_flush(std::atoi(f));
}

void Context::set_precision(Precision p) {
  // FAST degrades gracefully: int8 ALBERT only with I8MM, fp16 vocoder only with FP16, else fp32 parts.
  KT_CHECK(p != Precision::FP16_VOCODER || m_.has_f16(), "fp16 is not available on this CPU");
  if (accelerate_enabled()) {
    // the matrix unit in fp32 beats both the fp16 and the int8 NEON kernels (and stays exact): keep fp32
    prec_ = Precision::FP32;
    alb_i8_ = false;
    return;
  }
  alb_i8_ = p == Precision::FAST && i8mm_supported();
  if (alb_i8_) m_.ensure_albert_i8();
  prec_ = p == Precision::FAST && !alb_i8_ ? (m_.has_f16() ? Precision::FP16_VOCODER : Precision::FP32) : p;
  if (alb_i8_) prec_ = Precision::FAST;
}

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Context::mark(const char* stage) {
  if (!prof_on_) return;
  double t = now_ms();
  profile.emplace_back(stage, t - prof_t_);
  prof_t_ = t;
}

// ---------------------------------------------------------------------------------------------------------
// dumps (reference layouts, batch dimension kept)
// ---------------------------------------------------------------------------------------------------------
void Context::dump_act(const char* name, const Act& a, bool transpose, int lead) {
  if (!dump_) return;
  std::vector<float> buf((size_t)a.C * a.L);
  if (transpose) {
    for (int c = 0; c < a.C; ++c)
      for (int t = 0; t < a.L; ++t) buf[(size_t)t * a.C + c] = a.at(c, t);
  } else {
    for (int c = 0; c < a.C; ++c) std::memcpy(&buf[(size_t)c * a.L], a.row(c), a.L * sizeof(float));
  }
  std::vector<int64_t> shape;
  if (lead) shape.push_back(1);
  if (transpose) { shape.push_back(a.L); shape.push_back(a.C); }
  else { shape.push_back(a.C); shape.push_back(a.L); }
  dump_(name, buf.data(), (int)shape.size(), shape.data());
}

void Context::dump_vec(const char* name, const float* p, std::vector<int64_t> shape) {
  if (dump_) dump_(name, p, (int)shape.size(), shape.data());
}

// ---------------------------------------------------------------------------------------------------------
// text_encoder: Embedding -> 3 x [Conv1d(k5) -> LayerNorm(channels) -> LeakyReLU(0.2)] -> BiLSTM
// ---------------------------------------------------------------------------------------------------------
Tensor Context::text_encoder(const int32_t* tok, int T) {
  const int H = c_.hidden;
  const float* emb = m_.w.f32("te.emb", (size_t)c_.n_token * H);
  Tensor x(s_, H, T);
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < H; ++c) x.a().at(c, t) = emb[(size_t)tok[t] * H + c];
  for (int i = 0; i < c_.n_layer; ++i) {
    const std::string p = "te.cnn" + std::to_string(i);
    Tensor y(s_, H, T);
    conv1d(tp_, m_.w.conv(p, H, H, c_.te_kernel), x, y, 1, (c_.te_kernel - 1) / 2);
    const std::string l = "te.ln" + std::to_string(i);
    layernorm_c(tp_, y, y, m_.w.f32(l + ".g", H), m_.w.f32(l + ".b", H), 1e-5f);
    leaky(tp_, y, y, 0.2f);
    x = std::move(y);
  }
  Tensor out(s_, H, T);
  bilstm(tp_, s_, m_.w.conv("te.lstm.ih", 4 * H, H, 1), m_.w.f32("te.lstm.hhT", (size_t)2 * (H / 2) * 2 * H), H / 2, x, out);
  return out;
}

// ---------------------------------------------------------------------------------------------------------
// bert: ALBERT (PL-BERT), 12 applications of one shared layer, last hidden state
// ---------------------------------------------------------------------------------------------------------
Tensor Context::albert(const int32_t* tok, int T) {
  const int E = c_.alb_emb, D = c_.alb_hidden, NH = c_.alb_heads, DH = D / NH, FF = c_.alb_ffn;
  KT_CHECK(T <= c_.alb_maxpos, "too many tokens for ALBERT positions");
  const float* word = m_.w.f32("bert.word", (size_t)c_.n_token * E);
  const float* pos = m_.w.f32("bert.pos", (size_t)c_.alb_maxpos * E);
  const float* typ = m_.w.f32("bert.type", (size_t)2 * E);
  Tensor e(s_, E, T);
  for (int t = 0; t < T; ++t)
    for (int c = 0; c < E; ++c) {
      float v = word[(size_t)tok[t] * E + c] + typ[c];  // inputs_embeds + token_type_embeddings
      e.a().at(c, t) = v + pos[(size_t)t * E + c];      // += position_embeddings
    }
  layernorm_c(tp_, e, e, m_.w.f32("bert.emb_ln.g", E), m_.w.f32("bert.emb_ln.b", E), 1e-12f);
  Tensor h(s_, D, T);
  if (alb_i8_) linear_i8(tp_, s_, m_.linear8("bert.map"), e, h);
  else conv1d(tp_, m_.w.conv("bert.map", D, E, 1), e, h, 1, 0);
  e.release();

  const ConvW qkvW = m_.w.conv("bert.qkv", 3 * D, D, 1), denseW = m_.w.conv("bert.dense", D, D, 1);
  const ConvW ffnW = m_.w.conv("bert.ffn", FF, D, 1), ffoW = m_.w.conv("bert.ffn_out", D, FF, 1);
  const float *ag = m_.w.f32("bert.attn_ln.g", D), *ab = m_.w.f32("bert.attn_ln.b", D);
  const float *fg = m_.w.f32("bert.ffn_ln.g", D), *fb = m_.w.f32("bert.ffn_ln.b", D);
  const float scaling = 1.f / std::sqrt((float)DH);  // head_dim ** -0.5 (exactly 0.125 for 64)
  Buf scores(s_, (size_t)NH * T * T);
  const bool i8 = alb_i8_;
  auto lin = [&](const char* name, const ConvW& w32, const Act& x, const Act& y, const Epilogue& e) {
    if (i8) linear_i8(tp_, s_, m_.linear8(name), x, y, e);
    else conv1d(tp_, w32, x, y, 1, 0, e);
  };
  for (int layer = 0; layer < c_.alb_layers; ++layer) {
    Tensor qkv(s_, 3 * D, T);
    lin("bert.qkv", qkvW, h, qkv, {});
    Tensor ctx(s_, D, T);
#if KT_ACCELERATE
    if (accelerate_enabled()) {
      // per head on the matrix unit: S = Q_h^T K_h, softmax rows, ctx_h = V_h P^T
      for (int hd = 0; hd < NH; ++hd) {
        float* S = scores.p() + (size_t)hd * T * T;
        const Act& q = qkv.a();
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, T, T, DH, 1.f, q.row(hd * DH), q.ld, q.row(D + hd * DH),
                    q.ld, 0.f, S, T);
        for (int i = 0; i < T; ++i) softmax_scaled(S + (size_t)i * T, T, scaling);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, DH, T, T, 1.f, q.row(2 * D + hd * DH), q.ld, S, T, 0.f,
                    ctx.a().row(hd * DH), ctx.a().ld);
      }
    } else
#endif
    tp_.parallel_for(NH, [&](int hd) {
      float* S = scores.p() + (size_t)hd * T * T;
      std::fill(S, S + (size_t)T * T, 0.f);
      for (int d = 0; d < DH; ++d) {
        const float* q = qkv.a().row(hd * DH + d);
        const float* k = qkv.a().row(D + hd * DH + d);
        for (int i = 0; i < T; ++i) {
          const float qi = q[i];
          float* Si = S + (size_t)i * T;
          for (int j = 0; j < T; ++j) Si[j] += qi * k[j];
        }
      }
      for (int i = 0; i < T; ++i) softmax_scaled(S + (size_t)i * T, T, scaling);  // softmax(QK^T * scaling)
      for (int d = 0; d < DH; ++d) {
        const float* v = qkv.a().row(2 * D + hd * DH + d);
        float* o = ctx.a().row(hd * DH + d);
        for (int i = 0; i < T; ++i) o[i] = dot(S + (size_t)i * T, v, T);
      }
    });
    qkv.release();
    Tensor a(s_, D, T);
    Epilogue ep;
    ep.res = &h.a();
    lin("bert.dense", denseW, ctx, a, ep);  // hidden + dense(context)
    ctx.release();
    layernorm_c(tp_, a, a, ag, ab, 1e-12f);
    Tensor f(s_, FF, T);
    lin("bert.ffn", ffnW, a, f, {});
    tp_.parallel_for(FF / 64, [&](int blk) {
      for (int c = blk * 64; c < blk * 64 + 64; ++c) gelu_new(f.a().row(c), T);
    });
    Epilogue ep2;
    ep2.res = &a.a();
    lin("bert.ffn_out", ffoW, f, h, ep2);  // ffn_output + attention_output
    f.release();
    layernorm_c(tp_, h, h, fg, fb, 1e-12f);
  }
  return h;
}

// ---------------------------------------------------------------------------------------------------------
// predictor.text_encoder (DurationEncoder): 3 x [BiLSTM(H+S) -> AdaLayerNorm(style)], style concatenated
// ---------------------------------------------------------------------------------------------------------
Tensor Context::duration_encoder(const Act& d_en, const float* sp) {
  const int H = c_.hidden, S = c_.style;
  auto with_style = [&](const Act& src) {
    Tensor x(s_, H + S, src.L);
    for (int c = 0; c < H; ++c) std::memcpy(x.a().row(c), src.row(c), src.L * sizeof(float));
    for (int c = 0; c < S; ++c) std::fill(x.a().row(H + c), x.a().row(H + c) + src.L, sp[c]);
    return x;
  };
  Tensor x = with_style(d_en);
  std::vector<float> h(2 * H), A(H, 1.f), B(H);
  for (int i = 0; i < c_.n_layer; ++i) {
    const std::string p = "dur.lstm" + std::to_string(i);
    Tensor l(s_, H, x.L());
    bilstm(tp_, s_, m_.w.conv(p + ".ih", 4 * H, H + S, 1), m_.w.f32(p + ".hhT", (size_t)2 * (H / 2) * 2 * H), H / 2, x, l);
    // AdaLayerNorm: layer_norm (no affine, eps 1e-5), then (1 + gamma) * x + beta
    const std::string a = "dur.aln" + std::to_string(i);
    matvec(m_.w.f32(a + ".fc.w", (size_t)2 * H * S), m_.w.f32(a + ".fc.b", 2 * H), sp, 2 * H, S, h.data());
    layernorm_c(tp_, l, l, nullptr, nullptr, 1e-5f);
    for (int c = 0; c < H; ++c) {
      A[c] = 1.f + h[c];
      B[c] = h[H + c];
    }
    affine_act(tp_, l, l, A.data(), B.data(), Act1::None);
    x = with_style(l);
  }
  return x;
}

// ---------------------------------------------------------------------------------------------------------
// AdaIN fold: y = (1 + gamma) * InstanceNorm(x) + beta  ->  y = x * A + B   (gamma, beta = fc(style))
// ---------------------------------------------------------------------------------------------------------
void Context::adain_fold(const std::string& pre, const Act& x, bool affine, const float* st, float* A, float* B,
                         const double* sums) {
  const int C = x.C, S = c_.style;
  std::vector<float> h(2 * C), mean(C), rstd(C);
  matvec(m_.w.f32(pre + ".fc.w", (size_t)2 * C * S), m_.w.f32(pre + ".fc.b", 2 * C), st, 2 * C, S, h.data());
  if (sums) stats_to_norm(sums, C, x.L, 1e-5f, mean.data(), rstd.data());
  else channel_stats(tp_, x, 1e-5f, mean.data(), rstd.data());
  const float* nw = affine ? m_.w.f32(pre + ".nw", C) : nullptr;
  const float* nb = affine ? m_.w.f32(pre + ".nb", C) : nullptr;
  for (int c = 0; c < C; ++c) {
    float al = affine ? rstd[c] * nw[c] : rstd[c];      // batch_norm transform: x * alpha + beta
    float bl = (affine ? nb[c] : 0.f) - mean[c] * al;
    float g1 = 1.f + h[c];
    A[c] = g1 * al;
    B[c] = g1 * bl + h[C + c];
  }
}

// ---------------------------------------------------------------------------------------------------------
// AdainResBlk1d (predictor F0/N blocks, decoder encode/decode):
//   residual: AdaIN -> LeakyReLU(0.2) -> [depthwise ConvTranspose x2] -> conv1 -> AdaIN -> LeakyReLU -> conv2
//   shortcut: [nearest x2] -> [conv1x1];  out = (residual + shortcut) / sqrt(2)
// ---------------------------------------------------------------------------------------------------------
Tensor Context::adain_res(const Act& x, const std::string& pre, int dout, bool up, bool affine, const float* st,
                          bool decoder_scale) {
  const int C = x.C, L = x.L, L2 = up ? 2 * L : L;
  std::vector<float> A(std::max(C, dout)), B(std::max(C, dout));
  adain_fold(pre + ".norm1", x, affine, st, A.data(), B.data());
  Tensor t1(s_, C, L);
  affine_act(tp_, x, t1, A.data(), B.data(), Act1::Leaky, 0.2f);
  if (up) {  // pool: ConvTranspose1d(C, C, 3, stride 2, groups C, padding 1, output_padding 1)
    const float* pw = m_.w.f32(pre + ".pool.w", (size_t)C * 3);
    const float* pb = m_.w.f32(pre + ".pool.b", C);
    Tensor u(s_, C, L2);
    for (int c = 0; c < C; ++c) {
      const float* xr = t1.a().row(c);  // xr[L] is halo zero
      float* yr = u.a().row(c);
      const float w0 = pw[3 * c], w1 = pw[3 * c + 1], w2 = pw[3 * c + 2], b = pb[c];
      for (int m = 0; m < L; ++m) {
        yr[2 * m] = w1 * xr[m] + b;
        yr[2 * m + 1] = (w0 * xr[m + 1] + w2 * xr[m]) + b;
      }
    }
    t1 = std::move(u);
  }
  Tensor c1(s_, dout, L2);
  std::vector<double> c1s(2 * (size_t)dout);
  Epilogue e1;
  e1.stats = c1s.data();
  conv1d(tp_, m_.w.conv(pre + ".conv1", dout, C, 3), t1, c1, 1, 1, e1);
  t1.release();
  adain_fold(pre + ".norm2", c1, affine, st, A.data(), B.data(), c1s.data());
  Tensor t2(s_, dout, L2);
  affine_act(tp_, c1, t2, A.data(), B.data(), Act1::Leaky, 0.2f);
  c1.release();

  Tensor xu, sc;
  const Act* sca = &x;
  if (up) {
    xu.reset(s_, C, L2);
    for (int c = 0; c < C; ++c) {
      const float* xr = x.row(c);
      float* yr = xu.a().row(c);
      for (int m = 0; m < L; ++m) yr[2 * m] = yr[2 * m + 1] = xr[m];
    }
    sca = &xu.a();
  }
  if (m_.w.has(pre + ".sc.w")) {
    sc.reset(s_, dout, L2);
    conv1d(tp_, m_.w.conv(pre + ".sc", dout, C, 1, false), *sca, sc, 1, 0);
    sca = &sc.a();
  }
  KT_CHECK(sca->C == dout, "adain_res shortcut channels");
  Tensor out(s_, dout, L2);
  Epilogue ep;
  ep.res = sca;
  if (decoder_scale) {
    ep.scale = 0.70710677f;  // * torch.rsqrt(torch.tensor(2))  (istftnet_mini_2.AdainResBlk1d)
  } else {
    ep.scale = 1.41421356f;  // / math.sqrt(2)  (modules.AdainResBlk1d)
    ep.divide = true;
  }
  conv1d(tp_, m_.w.conv(pre + ".conv2", dout, dout, 3), t2, out, 1, 1, ep);
  return out;
}

// ---------------------------------------------------------------------------------------------------------
// AdaINResBlock1 (generator): 3 x [AdaIN -> Snake -> conv(dilation d) -> AdaIN -> Snake -> conv] + residual
// x is updated in place.
// ---------------------------------------------------------------------------------------------------------
void Context::resblock1(const Act& x, const std::string& pre, int k, const float* sa) {
  static const int dil[3] = {1, 3, 5};
  const int C = x.C, L = x.L;
  std::vector<float> A(C), B(C);
  std::vector<double> xs(2 * (size_t)C), t2s(2 * (size_t)C);  // conv-epilogue sums for the next AdaIN
  bool have_xs = false;
  Tensor t1(s_, C, L), t2(s_, C, L);
  if (prec_ != Precision::FP32 && m_.has_f16()) {
    // fp16 conv inputs (Snake writes halves), fp32 conv outputs, stats and residual stream
    Tensor16 h(s_, C, L);
    t1.release();
    for (int j = 0; j < 3; ++j) {
      const std::string js = std::to_string(j);
      adain_fold(pre + ".adain1." + js, x, true, sa, A.data(), B.data(), have_xs ? xs.data() : nullptr);
      affine_act_f16(tp_, x, h, A.data(), B.data(), Act1::Snake, 0.f, m_.w.f32(pre + ".alpha1." + js, C));
      Epilogue e1;
      e1.stats = t2s.data();
      conv1d_f16(tp_, m_.conv16(pre + ".convs1." + js, C, C, k), h, t2, dil[j], (k * dil[j] - dil[j]) / 2, e1,
                 f16_flush_);
      adain_fold(pre + ".adain2." + js, t2, true, sa, A.data(), B.data(), t2s.data());
      affine_act_f16(tp_, t2, h, A.data(), B.data(), Act1::Snake, 0.f, m_.w.f32(pre + ".alpha2." + js, C));
      Epilogue ep;
      ep.res = &x;
      ep.stats = xs.data();
      conv1d_f16(tp_, m_.conv16(pre + ".convs2." + js, C, C, k), h, x, 1, (k - 1) / 2, ep, f16_flush_);
      have_xs = true;
    }
    return;
  }
  for (int j = 0; j < 3; ++j) {
    const std::string js = std::to_string(j);
    adain_fold(pre + ".adain1." + js, x, true, sa, A.data(), B.data(), have_xs ? xs.data() : nullptr);
    affine_act(tp_, x, t1, A.data(), B.data(), Act1::Snake, 0.f, m_.w.f32(pre + ".alpha1." + js, C));
    Epilogue e1;
    e1.stats = t2s.data();
    conv1d(tp_, m_.w.conv(pre + ".convs1." + js, C, C, k), t1, t2, dil[j], (k * dil[j] - dil[j]) / 2, e1);
    adain_fold(pre + ".adain2." + js, t2, true, sa, A.data(), B.data(), t2s.data());
    affine_act(tp_, t2, t1, A.data(), B.data(), Act1::Snake, 0.f, m_.w.f32(pre + ".alpha2." + js, C));
    Epilogue ep;
    ep.res = &x;
    ep.stats = xs.data();
    conv1d(tp_, m_.w.conv(pre + ".convs2." + js, C, C, k), t1, x, 1, (k - 1) / 2, ep);
    have_xs = true;
  }
}

// ---------------------------------------------------------------------------------------------------------
// m_source (SourceModuleHnNSF / SineGen, 9 harmonics) + STFT(n_fft 20, hop 5, hann, center, reflect)
// ---------------------------------------------------------------------------------------------------------
void Context::source(const float* F0, int nF0, std::vector<float>& hs, Tensor& har) {
  const int up = 300;  // prod(upsample_rates) * hop
  const int64_t S = (int64_t)nF0 * up;
  const int NH = 9;
  const float* lw = m_.w.f32("gen.src.w", NH);
  const float lb = m_.w.f32("gen.src.b", 1)[0];
  if (has_noise_) KT_CHECK((int64_t)noise_.size() == S * NH, "noise length does not match 600 * sum(durations) * 9");

  // Per-harmonic phase at frame rate: rad = (f0 * h / 24000) % 1, cumsum (double accumulation, as torch's
  // CPU cumsum), then * 2 * pi, * upsample_scale.
  std::vector<float> ph((size_t)NH * nF0);
  for (int h = 0; h < NH; ++h) {
    double acc = 0;
    for (int f = 0; f < nF0; ++f) {
      float fn = F0[f] * (float)(h + 1);
      float x = fn / 24000.f;
      float r = std::fmod(x, 1.f);
      if (r != 0.f && r < 0.f) r += 1.f;  // torch.remainder
      acc += (double)r;
      float c = (float)acc;
      ph[(size_t)h * nF0 + f] = ((c * 2.f) * kPiF) * (float)up;
    }
  }
  hs.resize((size_t)S);
  const float scale = (float)(1.0 / up);  // F.interpolate(scale_factor=300, mode="linear"): 1/scale in float
  const float noise_unv = (0.1f) / 3.f;   // (1 - uv) * sine_amp / 3
  const float* wn = has_noise_ ? noise_.data() : nullptr;
  const uint64_t seed = seed_;
  const float* gt = gauss_table();
  tp_.parallel_for((int)((S + 8191) / 8192), [&](int blk) {
    int64_t n0 = (int64_t)blk * 8192, n1 = std::min<int64_t>(S, n0 + 8192);
    constexpr int B = 256;
    float ph_b[NH][B], sn_b[NH][B], uv_b[B], na_b[B], pre[B];
    float gn[NH + 1];
    for (int64_t b0 = n0; b0 < n1; b0 += B) {
      const int nb = (int)std::min<int64_t>(B, n1 - b0);
      // phases: F.interpolate(scale_factor=300, mode="linear") of the per-frame phase, same float ops as torch
      for (int k = 0; k < nb; ++k) {
        const int64_t n = b0 + k;
        const float f0 = F0[n / up];
        const float uv = f0 > 10.f ? 1.f : 0.f;
        uv_b[k] = uv;
        na_b[k] = uv * 0.003f + (1.f - uv) * noise_unv;
        float src = (float)n + 0.5f;
        float real = scale * src - 0.5f;
        if (real < 0.f) real = 0.f;
        int i0 = std::min((int)std::floor(real), nF0 - 1);
        float lam = std::min(std::max(real - (float)i0, 0.f), 1.f);
        int i1 = i0 + (i0 < nF0 - 1 ? 1 : 0);
        for (int h = 0; h < NH; ++h) {
          const float* p = &ph[(size_t)h * nF0];
          ph_b[h][k] = (1.f - lam) * p[i0] + lam * p[i1];
        }
      }
      // sin of phases up to ~1e6 rad: correctly rounded vector sin where available, libm otherwise
      for (int h = 0; h < NH; ++h) {
        int k = 0;
#if KT_VMATH_NEON
        for (; k + 4 <= nb; k += 4) vst1q_f32(&sn_b[h][k], vsin_accurate(vld1q_f32(&ph_b[h][k])));
#endif
        for (; k < nb; ++k) sn_b[h][k] = std::sin(ph_b[h][k]);
      }
      for (int k = 0; k < nb; ++k) {
        const int64_t n = b0 + k;
        if (!wn) {
          // 64 random bits -> four 16-bit table indices; three hashes cover the 9 harmonics
          for (int q = 0; q < 3; ++q) {
            uint64_t r = mix(seed ^ mix((uint64_t)n * 3 + q));
            for (int j = 0; j < 3; ++j) gn[q * 3 + j] = gt[(r >> (16 * j)) & ((1u << kGaussBits) - 1)];
          }
        }
        float acc = 0.f;
        for (int h = 0; h < NH; ++h) {
          float sw = sn_b[h][k] * 0.1f;
          float z = wn ? wn[(size_t)n * NH + h] : gn[h];
          sw = sw * uv_b[k] + na_b[k] * z;
          acc += sw * lw[h];
        }
        pre[k] = acc + lb;
      }
      int k = 0;
#if KT_VMATH_NEON
      for (; k + 4 <= nb; k += 4) vst1q_f32(&hs[(size_t)(b0 + k)], vtanh(vld1q_f32(&pre[k])));
#endif
      for (; k < nb; ++k) hs[(size_t)(b0 + k)] = std::tanh(pre[k]);
    }
  });

  // STFT -> har [22, S/5 + 1]: rows 0..10 magnitude, 11..21 phase (atan2)
  const int NF = c_.n_fft, HOP = c_.hop, NB = NF / 2 + 1;
  const int64_t frames = S / HOP + 1;
  har.reset(s_, 2 * NB, (int)frames);
  float win[32], cs[11][20], sn[11][20];
  for (int n = 0; n < NF; ++n) win[n] = 0.5f - 0.5f * (float)std::cos(2.0 * M_PI * n / NF);
  for (int k = 0; k < NB; ++k)
    for (int n = 0; n < NF; ++n) {
      cs[k][n] = (float)std::cos(2.0 * M_PI * k * n / NF);
      sn[k][n] = (float)-std::sin(2.0 * M_PI * k * n / NF);
    }
  const int padl = NF / 2;
  auto sample = [&](int64_t i) {  // reflect-padded signal
    int64_t j = i - padl;
    if (j < 0) j = -j;
    if (j >= S) j = 2 * (S - 1) - j;
    return hs[(size_t)j];
  };
  tp_.parallel_for((int)((frames + 1023) / 1024), [&](int blk) {
    int64_t m0 = (int64_t)blk * 1024, m1 = std::min<int64_t>(frames, m0 + 1024);
    float xw[32];
    for (int64_t m = m0; m < m1; ++m) {
      for (int n = 0; n < NF; ++n) xw[n] = sample(m * HOP + n) * win[n];
      for (int k = 0; k < NB; ++k) {
        float re = 0.f, im = 0.f;
        for (int n = 0; n < NF; ++n) {
          re += xw[n] * cs[k][n];
          im += xw[n] * sn[k][n];
        }
        if (k == 0 || k == NB - 1) im = 0.f;  // real bins: +0, as pocketfft (atan2 -> 0 or +pi)
        har.a().at(k, (int)m) = std::hypot(re, im);
        har.a().at(NB + k, (int)m) = std::atan2(im, re);
      }
    }
  });
}

// ---------------------------------------------------------------------------------------------------------
// iSTFT: spec = exp(post[:11]) * exp(i * sin(post[11:])), irfft(20) * hann, overlap-add, / window envelope,
// trim n_fft/2 on both sides -> 5 * (frames - 1) samples
// ---------------------------------------------------------------------------------------------------------
void Context::istft(const Act& post) {
  const int NF = c_.n_fft, HOP = c_.hop, NB = NF / 2 + 1;
  const int frames = post.L;
  const int64_t total = NF + (int64_t)HOP * (frames - 1);
  const int64_t S = (int64_t)HOP * (frames - 1);
  float win[32], cs[11][20], sn[11][20];
  for (int n = 0; n < NF; ++n) win[n] = 0.5f - 0.5f * (float)std::cos(2.0 * M_PI * n / NF);
  for (int k = 0; k < NB; ++k)
    for (int n = 0; n < NF; ++n) {
      cs[k][n] = (float)std::cos(2.0 * M_PI * k * n / NF);
      sn[k][n] = (float)std::sin(2.0 * M_PI * k * n / NF);
    }
  // Frames are synthesised per output block (each block builds the frames it overlaps), so there is no
  // whole-utterance [frames x 20] buffer; neighbouring blocks recompute at most 3 shared frames.
  wav.assign((size_t)S, 0.f);
  const int64_t off = NF / 2;
  const int64_t BLK = 8192;
  tp_.parallel_for((int)((S + BLK - 1) / BLK), [&](int blk) {
    int64_t i0 = (int64_t)blk * BLK, i1 = std::min<int64_t>(S, i0 + BLK);
    int64_t m0 = std::max<int64_t>(0, (i0 + off - NF + HOP) / HOP), m1 = std::min<int64_t>(frames - 1, (i1 - 1 + off) / HOP);
    std::vector<float> fr((size_t)(m1 - m0 + 1) * NF);
    for (int64_t m = m0; m <= m1; ++m) {
      float re[11], im[11];
      for (int k = 0; k < NB; ++k) {
        float mag = std::exp(post.at(k, (int)m));
        float p = std::sin(post.at(NB + k, (int)m));
        re[k] = mag * std::cos(p);
        im[k] = mag * std::sin(p);
      }
      float* o = &fr[(size_t)(m - m0) * NF];
      for (int n = 0; n < NF; ++n) {
        float acc = re[0] + ((n & 1) ? -re[NB - 1] : re[NB - 1]);
        float s2 = 0.f;
        for (int k = 1; k < NB - 1; ++k) s2 += re[k] * cs[k][n] - im[k] * sn[k][n];
        o[n] = ((acc + 2.f * s2) / (float)NF) * win[n];
      }
    }
    for (int64_t i = i0; i < i1; ++i) {
      int64_t g = i + off;  // position in the un-trimmed signal
      float y = 0.f, env = 0.f;
      int64_t mlo = std::max<int64_t>(m0, (g - NF + HOP) / HOP), mhi = std::min<int64_t>(m1, g / HOP);
      for (int64_t m = mlo; m <= mhi; ++m) {
        int n = (int)(g - m * HOP);
        if (n < 0 || n >= NF) continue;
        y += fr[(size_t)(m - m0) * NF + n];
        env += win[n] * win[n];
      }
      wav[(size_t)i] = y / env;
    }
  });
  (void)total;
}

// ---------------------------------------------------------------------------------------------------------
// Generator (iSTFTNet mini_2)
// ---------------------------------------------------------------------------------------------------------
void Context::generator(Tensor& x, const float* sa, const float* F0, int nF0, const Tensor& har) {
  const int C0 = c_.dec_ch;  // 192 for nano
  const int L0 = x.L();      // 2F
  const int rates[2] = {10, 6};
  const int resk[2] = {7, 11};
  for (int i = 0; i < 2; ++i) {
    const int Cin = C0 >> i, Cout = C0 >> (i + 1), s = rates[i], p = s / 2;
    const int Lin = x.L(), Lup = Lin * s;
    const bool f16 = prec_ != Precision::FP32 && m_.has_f16();
    Tensor16 x16;
    if (f16) {
      // leaky_relu(x, 0.1) written straight to fp16: the upsampler's input
      std::vector<float> one(Cin, 1.f), zero(Cin, 0.f);
      x16.reset(s_, Cin, Lin);
      affine_act_f16(tp_, x, x16, one.data(), zero.data(), Act1::Leaky, 0.1f);
    } else {
      leaky(tp_, x, x, 0.1f);
    }
    // x_source = noise_res[i](noise_convs[i](har))
    Tensor xs;
    if (i == 0) {
      // strided conv (k = 2 * st, stride st, pad (st+1)/2) as K=2 conv over the polyphase view of har
      const int st = rates[1], pd = (st + 1) / 2, Lo = Lup;
      Tensor ph(s_, har.C() * st, Lo + 1);
      for (int ci = 0; ci < har.C(); ++ci)
        for (int r = 0; r < st; ++r) {
          float* dst = ph.a().row(ci * st + r);
          const float* src = har.a().row(ci);
          for (int u = 0; u <= Lo; ++u) {
            int idx = st * u + r - pd;
            dst[u] = (idx >= 0 && idx < har.L()) ? src[idx] : 0.f;
          }
        }
      xs.reset(s_, Cout, Lo);
      conv1d(tp_, m_.w.conv("gen.nconv0", Cout, har.C() * st, 2), ph, xs, 1, 0);
    } else {
      xs.reset(s_, Cout, har.L());
      conv1d(tp_, m_.w.conv("gen.nconv1", Cout, har.C(), 1), har, xs, 1, 0);
    }
    mark(i == 0 ? "gen0_noise_conv" : "gen1_noise_conv");
    resblock1(xs, "gen.nres" + std::to_string(i), resk[i], sa);
    mark(i == 0 ? "gen0_noise_res" : "gen1_noise_res");

    // x = ups[i](x) (polyphase ConvTranspose), [reflection pad (1, 0) on the last stage], x = x + x_source
    const bool last = i == 1;
    const int Lx = Lup + (last ? 1 : 0);
    KT_CHECK(xs.L() == Lx, "generator: source / upsample length mismatch");
    Tensor y(s_, Cout, Lx);
    Tensor phase(s_, Cout, Lin + 1);
    const float* ub = m_.w.f32("gen.ups" + std::to_string(i) + ".b", Cout);
    for (int r = 0; r < s; ++r) {
      const std::string pn = "gen.ups" + std::to_string(i) + ".ph" + std::to_string(r);
      if (f16) conv1d_f16(tp_, m_.conv16(pn, Cout, Cin, 2, false), x16, phase, 1, 1, {}, f16_flush_);
      else conv1d(tp_, m_.w.conv(pn, Cout, Cin, 2, false), x, phase, 1, 1);
      // output o = q * s + r - p
      for (int c = 0; c < Cout; ++c) {
        const float* pr = phase.a().row(c);
        float* yr = y.a().row(c) + (last ? 1 : 0);
        const float* xr = xs.a().row(c) + (last ? 1 : 0);
        for (int q = 0; q <= Lin; ++q) {
          int o = q * s + r - p;
          if (o < 0 || o >= Lup) continue;
          const float u = pr[q] + ub[c];
          yr[o] = u + xr[o];
          // ReflectionPad1d((1, 0)) on the last stage: padded[0] = ups[1]
          if (last && o == 1) y.a().at(c, 0) = u + xs.a().at(c, 0);
        }
      }
    }
    phase.release();
    xs.release();
    x16.release();
    x = std::move(y);
    mark(i == 0 ? "gen0_ups" : "gen1_ups");
    // resblocks average
    Tensor a(s_, Cout, x.L());
    for (int c = 0; c < Cout; ++c) std::memcpy(a.a().row(c), x.a().row(c), x.L() * sizeof(float));
    resblock1(a, "gen.rb" + std::to_string(2 * i), 3, sa);
    resblock1(x, "gen.rb" + std::to_string(2 * i + 1), 3, sa);
    for (int c = 0; c < Cout; ++c) {
      float* xr = x.a().row(c);
      const float* ar = a.a().row(c);
      for (int t = 0; t < x.L(); ++t) xr[t] = (ar[t] + xr[t]) / 2.f;
    }
    mark(i == 0 ? "gen0_resblocks" : "gen1_resblocks");
    dump_act(i == 0 ? "gen_up0" : "gen_up1", x, false);
  }
  (void)L0;
  (void)F0;
  (void)nF0;
}

// ---------------------------------------------------------------------------------------------------------
// synthesize
// ---------------------------------------------------------------------------------------------------------
// Longest utterance one call accepts, in duration frames (40 per second of audio): KT_MAX_FRAMES = 75 s.
// The generator holds whole-utterance tensors (about 98 KB of scratch per frame at peak for nano), so the
// limit keeps one call around 300 MB; callers chunk text by sentence anyway (typical chunks: 2-25 s).
static constexpr int64_t kMaxFrames = KT_MAX_FRAMES;

// Everything up to the prosody (text encoder, ALBERT, durations, F0/N): the "front" half. The result is what
// the decoder needs, as plain vectors, so another context can run the back half (see synthesize_batch).
Prosody Context::front(const int32_t* tok, int T, const float* style, float speed) {
  profile.clear();
  KT_CHECK(T >= 2 && T <= c_.alb_maxpos, "token count out of range");
  KT_CHECK(speed >= 0.1f && speed <= 10.f, "speed must be in [0.1, 10]");
  for (int i = 0; i < T; ++i) KT_CHECK(tok[i] >= 0 && tok[i] < c_.n_token, "token id out of range");
  const int H = c_.hidden;
  const float* sa = style;          // decoder (timbre)
  const float* sp = style + 128;    // prosody predictor

  profile.clear();
  prof_t_ = now_ms();
  Tensor t_en = text_encoder(tok, T);
  mark("text_encoder");
  dump_act("t_en", t_en, false);
  Tensor bert = albert(tok, T);
  mark("albert");
  dump_act("bert", bert, true);
  Tensor d_en(s_, H, T);
  conv1d(tp_, m_.w.conv("bert_enc", H, c_.alb_hidden, 1), bert, d_en, 1, 0);
  bert.release();
  dump_act("d_en", d_en, false);
  Tensor d = duration_encoder(d_en, sp);
  d_en.release();
  mark("duration_encoder");
  dump_act("d", d, true);

  // duration head: BiLSTM -> Linear(H, 50) -> sum(sigmoid) / speed -> round, >= 1
  Tensor dl(s_, H, T);
  bilstm(tp_, s_, m_.w.conv("dur.lstm.ih", 4 * H, H + c_.style, 1), m_.w.f32("dur.lstm.hhT", (size_t)2 * (H / 2) * 2 * H), H / 2, d, dl);
  dump_act("dur_lstm", dl, true);
  Tensor logits(s_, c_.max_dur, T);
  conv1d(tp_, m_.w.conv("dur.proj", c_.max_dur, H, 1), dl, logits, 1, 0);
  dl.release();
  dump_act("dur_logits", logits, true);
  std::vector<float> raw(T);
  std::vector<int32_t> dur(T, 0);
  int64_t F = 0;
  for (int t = 0; t < T; ++t) {
    float sum = 0.f;
    for (int k = 0; k < c_.max_dur; ++k) sum += 1.f / (1.f + std::exp(-logits.a().at(k, t)));
    raw[t] = sum / speed;
    dur[t] = std::max(1, (int)std::nearbyint(raw[t]));
    F += dur[t];
  }
  logits.release();
  mark("duration_head");
  dump_vec("dur_raw", raw.data(), {T});
  KT_CHECK(F <= kMaxFrames, "utterance too long for one call (split the text into shorter chunks)");

  // alignment: repeat each token's column durations[t] times
  Tensor en(s_, H + c_.style, (int)F), asr(s_, H, (int)F);
  {
    int f = 0;
    for (int t = 0; t < T; ++t)
      for (int r = 0; r < dur[t]; ++r, ++f) {
        for (int c = 0; c < H + c_.style; ++c) en.a().at(c, f) = d.a().at(c, t);
        for (int c = 0; c < H; ++c) asr.a().at(c, f) = t_en.a().at(c, t);
      }
  }
  d.release();
  t_en.release();
  dump_act("en", en, false);

  // F0Ntrain: shared BiLSTM, then F0 and N branches of 3 AdainResBlk1d + 1x1 projection (80 Hz)
  Tensor sh(s_, H, (int)F);
  bilstm(tp_, s_, m_.w.conv("shared.ih", 4 * H, H + c_.style, 1), m_.w.f32("shared.hhT", (size_t)2 * (H / 2) * 2 * H), H / 2, en, sh);
  en.release();
  mark("shared_lstm");
  dump_act("shared_lstm", sh, true);
  std::vector<float> F0v, Nv;
  for (int br = 0; br < 2; ++br) {
    const std::string b = br == 0 ? "F0" : "N";
    Tensor x0 = adain_res(sh, b + "0", H, false, false, sp, false);
    Tensor x1 = adain_res(x0, b + "1", H / 2, true, false, sp, false);
    x0.release();
    Tensor x2 = adain_res(x1, b + "2", H / 2, false, false, sp, false);
    x1.release();
    Tensor pr(s_, 1, x2.L());
    conv1d(tp_, m_.w.conv(b + ".proj", 1, H / 2, 1), x2, pr, 1, 0);
    (br == 0 ? F0v : Nv).assign(pr.a().row(0), pr.a().row(0) + pr.L());
  }
  sh.release();
  mark("F0_N");
  const int nF0 = (int)F0v.size();  // 2F
  dump_vec("F0", F0v.data(), {1, nF0});
  dump_vec("N", Nv.data(), {1, nF0});
  dump_act("asr", asr, false);
  Prosody pr;
  pr.F = (int)F;
  pr.dur = std::move(dur);
  pr.F0 = std::move(F0v);
  pr.N = std::move(Nv);
  pr.style.assign(style, style + 256);
  pr.asr.resize((size_t)H * F);
  for (int c = 0; c < H; ++c) std::memcpy(&pr.asr[(size_t)c * F], asr.a().row(c), (size_t)F * sizeof(float));
  return pr;
}

// Decoder + generator + iSTFT: the "back" half. Writes wav and durations.
void Context::back(const Prosody& pr) {
  if (profile.empty()) prof_t_ = now_ms();
  const int H = c_.hidden;
  const int64_t F = pr.F;
  const float* sa = pr.style.data();
  const std::vector<float>& F0v = pr.F0;
  const std::vector<float>& Nv = pr.N;
  const int nF0 = (int)F0v.size();
  Tensor asr(s_, H, (int)F);
  for (int c = 0; c < H; ++c) std::memcpy(asr.a().row(c), &pr.asr[(size_t)c * F], (size_t)F * sizeof(float));

  // decoder: F0_conv / N_conv (k3, stride 2) -> encode -> 4 x decode (with asr_res, F0, N concatenated)
  std::vector<float> F0c(F), Nc(F);
  for (int br = 0; br < 2; ++br) {
    const std::string n = br == 0 ? "dec.F0_conv" : "dec.N_conv";
    const float* w = m_.w.f32(n + ".w", 3);
    const float b = m_.w.f32(n + ".b", 1)[0];
    const std::vector<float>& in = br == 0 ? F0v : Nv;
    std::vector<float>& out = br == 0 ? F0c : Nc;
    for (int64_t t = 0; t < F; ++t) {
      int64_t i = 2 * t;
      float l = i - 1 >= 0 ? in[i - 1] : 0.f, mid = in[i], r = i + 1 < nF0 ? in[i + 1] : 0.f;
      out[t] = (w[0] * l + w[1] * mid + w[2] * r) + b;
    }
  }
  const int Cd = c_.dec_ch;
  auto cat = [&](const Act& a, const Act* res) {
    int C = a.C + (res ? res->C : 0) + 2;
    Tensor x(s_, C, a.L);
    int c = 0;
    for (int i = 0; i < a.C; ++i, ++c) std::memcpy(x.a().row(c), a.row(i), a.L * sizeof(float));
    if (res)
      for (int i = 0; i < res->C; ++i, ++c) std::memcpy(x.a().row(c), res->row(i), a.L * sizeof(float));
    std::memcpy(x.a().row(c++), F0c.data(), a.L * sizeof(float));
    std::memcpy(x.a().row(c++), Nc.data(), a.L * sizeof(float));
    return x;
  };
  Tensor x;
  {
    Tensor xin = cat(asr, nullptr);
    x = adain_res(xin, "dec.encode", Cd, false, true, sa, true);
  }
  dump_act("dec_encode", x, false);
  Tensor asr_res(s_, 64, (int)F);
  conv1d(tp_, m_.w.conv("dec.asr_res", 64, H, 1), asr, asr_res, 1, 0);
  asr.release();
  for (int i = 0; i < 4; ++i) {
    Tensor xin = cat(x, &asr_res.a());
    x = adain_res(xin, "dec.decode" + std::to_string(i), Cd, i == 3, true, sa, true);
  }
  asr_res.release();
  mark("decoder");
  dump_act("dec_decode", x, false);

  // generator
  std::vector<float> hs;
  Tensor har;
  source(F0v.data(), nF0, hs, har);
  mark("source_stft");
  seed_ = mix(seed_ + 1);
  dump_vec("har_source", hs.data(), {1, (int64_t)hs.size(), 1});
  dump_act("har", har, false);
  generator(x, sa, F0v.data(), nF0, har);
  har.release();
  // conv_post stays fp32 in every mode: it produces log-magnitudes that are exponentiated, and fp16 there
  // dropped pico below the reduced tier (log-mel 0.988).
  leaky(tp_, x, x, 0.01f);
  Tensor post(s_, 22, x.L());
  conv1d(tp_, m_.w.conv("gen.post", 22, x.C(), 7), x, post, 1, 3);
  x.release();
  mark("conv_post");
  dump_act("conv_post", post, false);
  istft(post);
  mark("istft");
  dump_vec("wav", wav.data(), {(int64_t)wav.size()});
  durations = pr.dur;  // results are published only on success
}

int64_t Context::synthesize(const int32_t* tok, int T, const float* style, float speed) {
  // test-mode noise applies to this call only, whatever happens
  struct NoiseReset {
    Context* c;
    ~NoiseReset() { c->has_noise_ = false; c->noise_.clear(); }
  } noise_reset{this};
  wav.clear();
  durations.clear();
  s_.reset_peak();
  Prosody pr = front(tok, T, style, speed);
  back(pr);
  peak_bytes = s_.peak_bytes();
  s_.end_round();
  return (int64_t)wav.size();
}

// Several chunks, pipelined: the back half of chunk i (vocoder) runs on one set of threads while the front
// half of chunk i+1 (ALBERT, LSTMs, prosody) runs on another. Audio for chunk i is handed to `on_audio` on the
// caller's thread as soon as it is ready. Results equal synthesize() called chunk by chunk with the same
// seed (outputs do not depend on thread counts).
int Context::synthesize_batch(int n, const int32_t* const* tok, const int* T, const float* const* style, float speed,
                              const std::function<bool(int)>& on_audio) {
  KT_CHECK(n >= 0, "negative chunk count");
  if (n == 0) return 0;
  const int total = tp_.size();
  // Overlap pays only when one pool scales poorly: measured 1.78x on the Snapdragon 8 Elite at 8 threads,
  // 0.7-0.8x at 2-4 threads on phone and Mac (splitting cores costs more than the overlap gains).
  bool pipeline = total >= 6;
  if (const char* e = std::getenv("KT_PIPELINE")) pipeline = std::atoi(e) != 0 && total >= 2;
  if (n == 1 || !pipeline) {  // one chunk at a time on the whole pool
    for (int i = 0; i < n; ++i) {
      synthesize(tok[i], T[i], style[i], speed);
      if (!on_audio(i)) return i + 1;
    }
    return n;
  }
  // thread split: the front half is the lighter one in FAST mode, about half the work in fp32
  const int nf = std::max(1, prec_ == Precision::FAST ? total / 3 : total / 2), nb = std::max(1, total - nf);
  if (!front_ || front_->tp_.size() != nf) front_ = std::make_unique<Context>(m_, nf);
  if (!back_ || back_->tp_.size() != nb) back_ = std::make_unique<Context>(m_, nb);
  for (Context* c : {front_.get(), back_.get()}) {
    c->prec_ = prec_;
    c->alb_i8_ = alb_i8_;
    c->f16_flush_ = f16_flush_;
    c->prof_on_ = false;
  }
  back_->seed_ = seed_;
  Prosody cur = front_->front(tok[0], T[0], style[0], speed);
  front_->s_.end_round();
  int delivered = 0;
  for (int i = 0; i < n; ++i) {
    Prosody next;
    std::exception_ptr ferr;
    std::thread th;
    if (i + 1 < n) {
      th = std::thread([&] {
        try {
          next = front_->front(tok[i + 1], T[i + 1], style[i + 1], speed);
          front_->s_.end_round();
        } catch (...) {
          ferr = std::current_exception();
        }
      });
    }
    try {
      back_->wav.clear();
      back_->s_.reset_peak();
      back_->back(cur);
      back_->peak_bytes = back_->s_.peak_bytes();
      back_->s_.end_round();
    } catch (...) {
      if (th.joinable()) th.join();
      seed_ = back_->seed_;
      throw;
    }
    // publish chunk i on this context, then hand it out
    wav.swap(back_->wav);
    durations = cur.dur;
    peak_bytes = back_->peak_bytes;
    ++delivered;
    bool go_on = on_audio(i);
    if (th.joinable()) th.join();
    if (ferr) {
      seed_ = back_->seed_;
      std::rethrow_exception(ferr);
    }
    if (!go_on) break;
    cur = std::move(next);
  }
  seed_ = back_->seed_;
  return delivered;
}

}  // namespace kt
