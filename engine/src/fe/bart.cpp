// Runs the Apache-2.0 BART G2P model the way KittenTTS english.py does (Copyright KittenML, Apache-2.0).
// See THIRD_PARTY_NOTICES.md.
// See bart.h. Mirrors transformers' BartForConditionalGeneration (post-LN layers, learned positions
// offset by 2, erf GELU, LayerNorm eps 1e-5, q scaled by head_dim^-0.5) in float32, with dot products
// accumulated in double. Greedy steps re-run the whole (at most 64-token) decoder; it is tiny.
#include "bart.h"

#include <cmath>
#include <cstring>

#include "../common.h"
#include "dot.h"

namespace kt::fe {
namespace {
constexpr int D = 128, F = 1024;

void layer_norm(const float* x, const float* g, const float* b, float* y) {
  double mu = 0, var = 0;
  for (int i = 0; i < D; ++i) mu += x[i];
  mu /= D;
  for (int i = 0; i < D; ++i) var += (x[i] - mu) * (x[i] - mu);
  var /= D;
  float rs = (float)(1.0 / std::sqrt(var + 1e-5));
  for (int i = 0; i < D; ++i) y[i] = (float)((x[i] - mu) * rs) * g[i] + b[i];
}
}  // namespace

Bart::Lin Bart::lin(const FeData& d, const std::string& n, int out, int in) const {
  return Lin{d.w().f32(n + ".weight", (size_t)out * in), d.w().f32(n + ".bias", out), out, in};
}
Bart::LN Bart::ln(const FeData& d, const std::string& n) const {
  return LN{d.w().f32(n + ".weight", D), d.w().f32(n + ".bias", D)};
}

Bart::Bart(const FeData& d) {
  const Weights& w = d.w();
  graph_all_ = from_utf8(w.raw("bart.graphemes"));
  phon_all_ = from_utf8(w.raw("bart.phonemes"));
  std::string_view ml = w.raw("bart.max_len");
  KT_CHECK(ml.size() == 4, "bad bart.max_len");
  std::memcpy(&max_len_, ml.data(), 4);
  KT_CHECK(max_len_ >= 3 && max_len_ <= 64, "unexpected BART max length");
  KT_CHECK(graph_all_.size() > 4 && (int)graph_all_.size() <= vocab_ && phon_all_.size() > 4 &&
               (int)phon_all_.size() <= vocab_, "unexpected BART vocab");
  graph_ = graph_all_.substr(4);
  shared_ = w.f32("bart.shared.weight", (size_t)vocab_ * D);
  final_bias_ = w.f32("bart.final_logits_bias", vocab_);
  enc_pos_ = w.f32("bart.encoder.embed_positions.weight", (size_t)(max_len_ + 2) * D);
  dec_pos_ = w.f32("bart.decoder.embed_positions.weight", (size_t)(max_len_ + 2) * D);
  enc_ln_emb_ = ln(d, "bart.encoder.layernorm_embedding");
  dec_ln_emb_ = ln(d, "bart.decoder.layernorm_embedding");
  auto attn = [&](const std::string& p) {
    return Attn{lin(d, p + ".q_proj", D, D), lin(d, p + ".k_proj", D, D), lin(d, p + ".v_proj", D, D),
                lin(d, p + ".out_proj", D, D)};
  };
  enc_sa_ = attn("bart.encoder.self_attn");
  enc_ln1_ = ln(d, "bart.encoder.self_attn_layer_norm");
  enc_fc1_ = lin(d, "bart.encoder.fc1", F, D);
  enc_fc2_ = lin(d, "bart.encoder.fc2", D, F);
  enc_ln2_ = ln(d, "bart.encoder.final_layer_norm");
  dec_sa_ = attn("bart.decoder.self_attn");
  dec_ln1_ = ln(d, "bart.decoder.self_attn_layer_norm");
  dec_ca_ = attn("bart.decoder.encoder_attn");
  dec_ln2_ = ln(d, "bart.decoder.encoder_attn_layer_norm");
  dec_fc1_ = lin(d, "bart.decoder.fc1", F, D);
  dec_fc2_ = lin(d, "bart.decoder.fc2", D, F);
  dec_ln3_ = ln(d, "bart.decoder.final_layer_norm");
}

namespace {
struct Ctx {
  // y[T][out] = x[T][in] W^T + b
  static void apply(const float* w, const float* b, int out, int in, const float* x, int T, float* y) {
    for (int t = 0; t < T; ++t) matvec_rows(w, b, out, in, x + (size_t)t * in, y + (size_t)t * out);
  }
};
}  // namespace

std::vector<int> Bart::generate(const std::vector<int>& ids) const {
  const int S = (int)ids.size();
  auto L = [](const Lin& l, const float* x, int T, float* y) { Ctx::apply(l.w, l.b, l.out, l.in, x, T, y); };
  auto attention = [&](const Attn& a, const float* xq, int Tq, const float* xkv, int Tk, bool causal, float* out) {
    std::vector<float> q((size_t)Tq * D), k((size_t)Tk * D), v((size_t)Tk * D), ctx((size_t)Tq * D);
    L(a.q, xq, Tq, q.data());
    L(a.k, xkv, Tk, k.data());
    L(a.v, xkv, Tk, v.data());
    const float scale = 1.0f / std::sqrt((float)D);
    for (auto& x : q) x *= scale;
    std::vector<double> s(Tk);
    for (int i = 0; i < Tq; ++i) {
      int n = causal ? i + 1 : Tk;
      double mx = -1e300;
      for (int j = 0; j < n; ++j) {
        double acc = 0;
        for (int c = 0; c < D; ++c) acc += (double)q[(size_t)i * D + c] * k[(size_t)j * D + c];
        s[j] = (float)acc;
        mx = std::max(mx, s[j]);
      }
      double sum = 0;
      for (int j = 0; j < n; ++j) sum += (s[j] = std::exp(s[j] - mx));
      for (int c = 0; c < D; ++c) {
        double acc = 0;
        for (int j = 0; j < n; ++j) acc += (float)(s[j] / sum) * (double)v[(size_t)j * D + c];
        ctx[(size_t)i * D + c] = (float)acc;
      }
    }
    L(a.o, ctx.data(), Tq, out);
  };
  auto ffn = [&](const Lin& f1, const Lin& f2, const float* x, int T, float* out) {
    std::vector<float> h((size_t)T * F);
    L(f1, x, T, h.data());
    for (auto& z : h) z = (float)(0.5 * z * (1.0 + std::erf(z / std::sqrt(2.0))));
    L(f2, h.data(), T, out);
  };
  auto embed = [&](const std::vector<int>& t, const float* pos, const LN& lnorm, float* out) {
    std::vector<float> e(D);
    for (size_t i = 0; i < t.size(); ++i) {
      for (int c = 0; c < D; ++c) e[c] = shared_[(size_t)t[i] * D + c] + pos[(i + 2) * D + c];
      layer_norm(e.data(), lnorm.g, lnorm.b, out + i * D);
    }
  };
  auto add_ln = [&](float* x, const float* y, int T, const LN& lnorm) {
    std::vector<float> r(D);
    for (int t = 0; t < T; ++t) {
      for (int c = 0; c < D; ++c) r[c] = x[(size_t)t * D + c] + y[(size_t)t * D + c];
      layer_norm(r.data(), lnorm.g, lnorm.b, x + (size_t)t * D);
    }
  };

  // encoder
  std::vector<float> enc((size_t)S * D), tmp((size_t)std::max(S, max_len_) * D);
  embed(ids, enc_pos_, enc_ln_emb_, enc.data());
  attention(enc_sa_, enc.data(), S, enc.data(), S, false, tmp.data());
  add_ln(enc.data(), tmp.data(), S, enc_ln1_);
  ffn(enc_fc1_, enc_fc2_, enc.data(), S, tmp.data());
  add_ln(enc.data(), tmp.data(), S, enc_ln2_);

  // greedy decoding, one position per step: cached self-attention keys/values and cross-attention
  // keys/values (each position's result is the same as re-running the whole causal decoder)
  std::vector<float> ck((size_t)S * D), cv((size_t)S * D);
  L(dec_ca_.k, enc.data(), S, ck.data());
  L(dec_ca_.v, enc.data(), S, cv.data());
  std::vector<float> sk((size_t)max_len_ * D), sv((size_t)max_len_ * D);
  const float scale = 1.0f / std::sqrt((float)D);
  auto attend = [&](const float* q, const float* K, const float* V, int n, float* ctx) {
    std::vector<double> s(n);
    double mx = -1e300;
    for (int j = 0; j < n; ++j) {
      s[j] = dot(q, K + (size_t)j * D, D);
      mx = std::max(mx, s[j]);
    }
    double sum = 0;
    for (int j = 0; j < n; ++j) sum += (s[j] = std::exp(s[j] - mx));
    for (int c = 0; c < D; ++c) {
      double acc = 0;
      for (int j = 0; j < n; ++j) acc += (float)(s[j] / sum) * (double)V[(size_t)j * D + c];
      ctx[c] = (float)acc;
    }
  };
  std::vector<int> out = {1};
  std::vector<float> x(D), q(D), ctx(D), y(D);
  while ((int)out.size() < max_len_) {
    const int t = (int)out.size() - 1;  // position being computed
    embed(std::vector<int>{out[t]}, dec_pos_ + (size_t)t * D, dec_ln_emb_, x.data());
    L(dec_sa_.k, x.data(), 1, sk.data() + (size_t)t * D);
    L(dec_sa_.v, x.data(), 1, sv.data() + (size_t)t * D);
    L(dec_sa_.q, x.data(), 1, q.data());
    for (auto& z : q) z *= scale;
    attend(q.data(), sk.data(), sv.data(), t + 1, ctx.data());
    L(dec_sa_.o, ctx.data(), 1, y.data());
    add_ln(x.data(), y.data(), 1, dec_ln1_);
    L(dec_ca_.q, x.data(), 1, q.data());
    for (auto& z : q) z *= scale;
    attend(q.data(), ck.data(), cv.data(), S, ctx.data());
    L(dec_ca_.o, ctx.data(), 1, y.data());
    add_ln(x.data(), y.data(), 1, dec_ln2_);
    ffn(dec_fc1_, dec_fc2_, x.data(), 1, y.data());
    add_ln(x.data(), y.data(), 1, dec_ln3_);
    std::vector<float> lg(vocab_);
    matvec_rows(shared_, final_bias_, vocab_, D, x.data(), lg.data());
    int best = 0;
    for (int o = 1; o < vocab_; ++o)
      if (lg[o] > lg[best]) best = o;
    if ((int)out.size() == max_len_ - 1) best = 2;  // ForcedEOSTokenLogitsProcessor
    out.push_back(best);
    if (best == 2) break;
  }
  return out;
}

U32 Bart::g2p(U32V word) const {
  U32 res;
  const int step = max_len_ - 2;
  for (size_t i = 0; i < word.size(); i += step) {
    std::vector<int> ids = {1};
    for (size_t k = i; k < word.size() && k < i + step; ++k) {
      size_t p = graph_.find(word[k]);
      KT_CHECK(p != U32::npos, "character without a BART token");
      ids.push_back((int)p + 4);
    }
    ids.push_back(2);
    for (int t : generate(ids))
      if (t > 3 && t < (int)phon_all_.size()) res.push_back(phon_all_[t]);
  }
  return res;
}

}  // namespace kt::fe
