#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "kitten_tts_test.h"
#include "model.h"
#include "fe/frontend.h"

struct kt_model {
  std::unique_ptr<kt::Model> m;
};
struct kt_ctx {
  std::unique_ptr<kt::Context> c;
  mutable std::string prof;
  kt_dump_fn dump = nullptr;
  void* user = nullptr;
};
struct kt_voices {
  std::vector<std::string> names;
  std::vector<std::vector<float>> packs;  // [rows * 256]
};

static thread_local std::string g_err;

// Runs f, converting any exception into `bad` + the thread's error message. Every exported function that can
// throw goes through here: no exception may cross the C ABI.
template <class F>
static auto guard(F&& f, decltype(f()) bad) -> decltype(f()) {
  try {
    g_err.clear();
    return f();
  } catch (const std::exception& e) {
    g_err = e.what();
  } catch (...) {
    g_err = "unknown error";
  }
  return bad;
}

static int set_err(const char* msg) {
  g_err = msg;
  return -1;
}

extern "C" {

const char* kt_last_error(void) { return g_err.c_str(); }

kt_model* kt_model_load(const char* path) {
  return guard([&]() -> kt_model* {
    KT_CHECK(path, "null path");
    auto m = std::make_unique<kt_model>();
    m->m = std::make_unique<kt::Model>(path);
    return m.release();
  }, nullptr);
}
void kt_model_free(kt_model* m) { delete m; }

kt_ctx* kt_ctx_new(kt_model* m, int n_threads) {
  return guard([&]() -> kt_ctx* {
    KT_CHECK(m, "null model");
    if (n_threads <= 0) n_threads = 4;
    KT_CHECK(n_threads <= 64, "n_threads must be at most 64");
    auto c = std::make_unique<kt_ctx>();
    c->c = std::make_unique<kt::Context>(*m->m, n_threads);
    return c.release();
  }, nullptr);
}
void kt_ctx_free(kt_ctx* c) { delete c; }

int kt_ctx_pin(kt_ctx* c, const int* cpus, int n) {
  if (!c || (n > 0 && !cpus) || n < 0) return set_err("kt_ctx_pin: bad argument");
  return guard([&]() -> int { return c->c->pin(std::vector<int>(cpus, cpus + n)) ? 0 : -1; }, -1);
}

int64_t kt_synthesize(kt_ctx* c, const int32_t* tokens, int n_tokens, const float* style, float speed) {
  return guard([&]() -> int64_t {
    KT_CHECK(c && tokens && style, "null argument");
    return c->c->synthesize(tokens, n_tokens, style, speed);
  }, (int64_t)-1);
}

int kt_synthesize_batch(kt_ctx* c, int n, const int32_t* const* tokens, const int* n_tokens, const float* const* styles,
                        float speed, kt_audio_fn on_audio, void* user) {
  return guard([&]() -> int {
    KT_CHECK(c && on_audio && (n == 0 || (tokens && n_tokens && styles)), "null argument");
    for (int i = 0; i < n; ++i) KT_CHECK(tokens[i] && styles[i], "null chunk");
    return c->c->synthesize_batch(n, tokens, n_tokens, styles, speed, [&](int i) { return on_audio(user, i) != 0; });
  }, -1);
}

const float* kt_wav(const kt_ctx* c, int64_t* n) {
  if (n) *n = c ? (int64_t)c->c->wav.size() : 0;
  return c ? c->c->wav.data() : nullptr;
}
const int32_t* kt_durations(const kt_ctx* c, int* n) {
  if (n) *n = c ? (int)c->c->durations.size() : 0;
  return c ? c->c->durations.data() : nullptr;
}

int64_t kt_postprocess(const float* wav, int64_t n, const int32_t* dur, int nt, int keep_start, float* out) {
  // = KittenTTS2Tiny._chunk after the network (phase0/kitten_ref/reference.py Reference.postprocess)
  if (!wav || !out || !dur || n <= 0 || nt <= 0) return 0;
  int64_t total = 0;
  for (int i = 0; i < nt; ++i) total += dur[i];
  // Python round(): half to even
  int64_t spf = std::max<int64_t>(1, (int64_t)std::nearbyint((double)n / (double)std::max<int64_t>(total, 1)));
  int64_t lead = keep_start ? 0 : std::max<int64_t>(0, dur[0] - 1) * spf;
  int64_t trail = std::max<int64_t>(0, dur[nt - 1] - 1) * spf;
  int64_t a = 0, b = n;
  if (lead + trail + spf < n) { a = lead; b = n - trail; }
  int64_t m = b - a;
  std::memmove(out, wav + a, (size_t)m * sizeof(float));
  for (int64_t i = 0; i < m; ++i) {
    float v = out[i];
    if (v < -1.f) v = -1.f;  // np.clip keeps NaN
    else if (v > 1.f) v = 1.f;
    out[i] = v;
  }
  int64_t f = std::min<int64_t>(120, m / 8);
  if (f > 0) {
    // np.linspace(0, 1, f, dtype=float32)
    for (int64_t i = 0; i < f; ++i) {
      float r = f > 1 ? (float)((double)i / (double)(f - 1)) : 0.f;
      out[i] *= r;
      float r2 = f > 1 ? (float)(1.0 - (double)i / (double)(f - 1)) : 1.f;
      out[m - f + i] *= r2;
    }
  }
  return m;
}

size_t kt_peak_scratch_bytes(const kt_ctx* c) { return c ? c->c->peak_bytes : 0; }
void kt_ctx_trim(kt_ctx* c) {
  if (c) c->c->trim();
}
const char* kt_profile(const kt_ctx* c) {
  if (!c) return "";
  c->prof.clear();
  char buf[96];
  for (auto& p : c->c->profile) {
    std::snprintf(buf, sizeof buf, "%s=%.3f;", p.first.c_str(), p.second);
    c->prof += buf;
  }
  return c->prof.c_str();
}
int kt_ctx_set_precision(kt_ctx* c, int mode) {
  if (!c || mode < KT_PRECISION_FP32 || mode > KT_PRECISION_FAST) return set_err("kt_ctx_set_precision: bad argument");
  return guard([&]() -> int { c->c->set_precision((kt::Precision)mode); return (int)c->c->precision(); }, -1);
}
int kt_ctx_get_precision(const kt_ctx* c) { return c ? (int)c->c->precision() : -1; }
int kt_fp16_supported(void) { return kt::fp16_supported() ? 1 : 0; }
int kt_i8mm_supported(void) { return kt::i8mm_supported() ? 1 : 0; }
void kt_set_seed(kt_ctx* c, uint64_t seed) {
  if (c) c->c->set_seed(seed);
}

int kt_set_noise(kt_ctx* c, const float* p, int64_t n) {
  if (!c || !p || n <= 0) return set_err("kt_set_noise: bad argument");
  return guard([&]() -> int { c->c->set_noise(p, n); return 0; }, -1);
}

int kt_set_dump(kt_ctx* c, kt_dump_fn fn, void* user) {
  if (!c) return set_err("kt_set_dump: null context");
  c->dump = fn;
  c->user = user;
  if (!fn) {
    c->c->set_dump(nullptr);
    return 0;
  }
  c->c->set_dump([c](const char* name, const float* p, int nd, const int64_t* shape) { c->dump(c->user, name, p, nd, shape); });
  return 0;
}

kt_voices* kt_voices_load(const char* path) {
  return guard([&]() -> kt_voices* {
    KT_CHECK(path, "null path");
    std::ifstream f(path, std::ios::binary);
    KT_CHECK(f.good(), std::string("cannot open voices ") + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t size = buf.size();
    KT_CHECK(size >= 16 && std::memcmp(buf.data(), "KTV1", 4) == 0, "not a .ktv file");
    uint32_t n, dim;
    std::memcpy(&n, buf.data() + 4, 4);
    std::memcpy(&dim, buf.data() + 8, 4);
    KT_CHECK(dim == 256 && n <= (size - 16) / 48, "bad voices header");
    auto v = std::make_unique<kt_voices>();
    for (uint32_t i = 0; i < n; ++i) {
      const char* r = buf.data() + 16 + (size_t)i * 48;
      char name[33] = {0};
      std::memcpy(name, r, 32);
      uint32_t rows;
      uint64_t off;
      std::memcpy(&rows, r + 32, 4);
      std::memcpy(&off, r + 40, 8);
      const size_t row_bytes = 256 * sizeof(float);
      KT_CHECK(rows > 0 && off <= size && rows <= (size - off) / row_bytes, "truncated or corrupt voices file");
      v->names.emplace_back(name);
      v->packs.emplace_back((size_t)rows * 256);
      std::memcpy(v->packs.back().data(), buf.data() + off, (size_t)rows * row_bytes);
    }
    return v.release();
  }, nullptr);
}
void kt_voices_free(kt_voices* v) { delete v; }
int kt_voices_count(const kt_voices* v) { return v ? (int)v->names.size() : 0; }
const char* kt_voices_name(const kt_voices* v, int i) {
  if (!v || i < 0 || i >= (int)v->names.size()) {
    set_err("kt_voices_name: index out of range");
    return nullptr;
  }
  return v->names[(size_t)i].c_str();
}
int kt_voices_style(const kt_voices* v, const char* name, int n_tokens, float* out) {
  if (!v || !name || !out) return set_err("kt_voices_style: null argument");
  for (size_t i = 0; i < v->names.size(); ++i)
    if (v->names[i] == name) {
      int rows = (int)(v->packs[i].size() / 256);
      int r = std::min(std::max(n_tokens - 1, 0), rows - 1);
      std::memcpy(out, v->packs[i].data() + (size_t)r * 256, 256 * sizeof(float));
      g_err.clear();
      return 0;
    }
  g_err = std::string("no voice ") + name;
  return -1;
}

}  // extern "C"

// ---- English front end -------------------------------------------------------------------------
struct kt_frontend {
  std::unique_ptr<kt::fe::Frontend> fe;
  std::vector<std::vector<int32_t>> tokens;
  std::vector<std::string> phonemes;
  std::string text;
};

kt_frontend* kt_frontend_load(const char* path) {
  return guard([&]() -> kt_frontend* {
    KT_CHECK(path, "null path");
    auto f = std::make_unique<kt_frontend>();
    f->fe = std::make_unique<kt::fe::Frontend>(path);
    return f.release();
  }, nullptr);
}

void kt_frontend_free(kt_frontend* f) { delete f; }

int kt_frontend_run(kt_frontend* f, const char* utf8) {
  return guard([&]() -> int {
    KT_CHECK(f && utf8, "null argument");
    f->tokens.clear();
    f->phonemes.clear();
    f->text.clear();
    kt::fe::FeResult r = (*f->fe)(std::string_view(utf8));
    f->text = kt::fe::to_utf8(r.text);
    for (size_t i = 0; i < r.chunks.size(); ++i) {
      f->phonemes.push_back(kt::fe::to_utf8(r.chunks[i]));
      f->tokens.emplace_back(r.tokens[i].begin(), r.tokens[i].end());
    }
    return (int)f->tokens.size();
  }, -1);
}

const int32_t* kt_frontend_tokens(const kt_frontend* f, int chunk, int* n_tokens) {
  if (!f || chunk < 0 || chunk >= (int)f->tokens.size()) {
    if (n_tokens) *n_tokens = 0;
    return nullptr;
  }
  if (n_tokens) *n_tokens = (int)f->tokens[chunk].size();
  return f->tokens[chunk].data();
}

const char* kt_frontend_phonemes(const kt_frontend* f, int chunk) {
  if (!f || chunk < 0 || chunk >= (int)f->phonemes.size()) return nullptr;
  return f->phonemes[chunk].c_str();
}

const char* kt_frontend_text(const kt_frontend* f) { return f ? f->text.c_str() : nullptr; }

