#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "bokbok_test.h"
#include "model.h"
#include "fe/frontend.h"

struct bb_model {
  std::unique_ptr<bb::Model> m;
};
struct bb_ctx {
  std::unique_ptr<bb::Context> c;
  mutable std::string prof;
  bb_dump_fn dump = nullptr;
  void* user = nullptr;
};
struct bb_voices {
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

const char* bb_last_error(void) { return g_err.c_str(); }

bb_model* bb_model_load(const char* path) {
  return guard([&]() -> bb_model* {
    BB_CHECK(path, "null path");
    auto m = std::make_unique<bb_model>();
    m->m = std::make_unique<bb::Model>(path);
    return m.release();
  }, nullptr);
}
void bb_model_free(bb_model* m) { delete m; }

bb_ctx* bb_ctx_new(bb_model* m, int n_threads) {
  return guard([&]() -> bb_ctx* {
    BB_CHECK(m, "null model");
    if (n_threads <= 0) n_threads = 4;
    BB_CHECK(n_threads <= 64, "n_threads must be at most 64");
    auto c = std::make_unique<bb_ctx>();
    c->c = std::make_unique<bb::Context>(*m->m, n_threads);
    return c.release();
  }, nullptr);
}
void bb_ctx_free(bb_ctx* c) { delete c; }

int bb_ctx_pin(bb_ctx* c, const int* cpus, int n) {
  if (!c || (n > 0 && !cpus) || n < 0) return set_err("bb_ctx_pin: bad argument");
  return guard([&]() -> int { return c->c->pin(std::vector<int>(cpus, cpus + n)) ? 0 : -1; }, -1);
}

int64_t bb_synthesize(bb_ctx* c, const int32_t* tokens, int n_tokens, const float* style, float speed) {
  return guard([&]() -> int64_t {
    BB_CHECK(c && tokens && style, "null argument");
    return c->c->synthesize(tokens, n_tokens, style, speed);
  }, (int64_t)-1);
}

int bb_synthesize_batch(bb_ctx* c, int n, const int32_t* const* tokens, const int* n_tokens, const float* const* styles,
                        float speed, bb_audio_fn on_audio, void* user) {
  return guard([&]() -> int {
    BB_CHECK(c && on_audio && (n == 0 || (tokens && n_tokens && styles)), "null argument");
    for (int i = 0; i < n; ++i) BB_CHECK(tokens[i] && styles[i], "null chunk");
    return c->c->synthesize_batch(n, tokens, n_tokens, styles, speed, [&](int i) { return on_audio(user, i) != 0; });
  }, -1);
}

const float* bb_wav(const bb_ctx* c, int64_t* n) {
  if (n) *n = c ? (int64_t)c->c->wav.size() : 0;
  return c ? c->c->wav.data() : nullptr;
}
const int32_t* bb_durations(const bb_ctx* c, int* n) {
  if (n) *n = c ? (int)c->c->durations.size() : 0;
  return c ? c->c->durations.data() : nullptr;
}

int64_t bb_postprocess(const float* wav, int64_t n, const int32_t* dur, int nt, int keep_start, float* out) {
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

size_t bb_peak_scratch_bytes(const bb_ctx* c) { return c ? c->c->peak_bytes : 0; }
void bb_ctx_trim(bb_ctx* c) {
  if (c) c->c->trim();
}
const char* bb_profile(const bb_ctx* c) {
  if (!c) return "";
  c->prof.clear();
  char buf[96];
  for (auto& p : c->c->profile) {
    std::snprintf(buf, sizeof buf, "%s=%.3f;", p.first.c_str(), p.second);
    c->prof += buf;
  }
  return c->prof.c_str();
}
int bb_ctx_set_precision(bb_ctx* c, int mode) {
  if (!c || mode < BB_PRECISION_FP32 || mode > BB_PRECISION_FAST) return set_err("bb_ctx_set_precision: bad argument");
  return guard([&]() -> int { c->c->set_precision((bb::Precision)mode); return (int)c->c->precision(); }, -1);
}
int bb_ctx_get_precision(const bb_ctx* c) { return c ? (int)c->c->precision() : -1; }
int bb_fp16_supported(void) { return bb::fp16_supported() ? 1 : 0; }
int bb_i8mm_supported(void) { return bb::i8mm_supported() ? 1 : 0; }
void bb_set_seed(bb_ctx* c, uint64_t seed) {
  if (c) c->c->set_seed(seed);
}

int bb_set_noise(bb_ctx* c, const float* p, int64_t n) {
  if (!c || !p || n <= 0) return set_err("bb_set_noise: bad argument");
  return guard([&]() -> int { c->c->set_noise(p, n); return 0; }, -1);
}

int bb_set_dump(bb_ctx* c, bb_dump_fn fn, void* user) {
  if (!c) return set_err("bb_set_dump: null context");
  c->dump = fn;
  c->user = user;
  if (!fn) {
    c->c->set_dump(nullptr);
    return 0;
  }
  c->c->set_dump([c](const char* name, const float* p, int nd, const int64_t* shape) { c->dump(c->user, name, p, nd, shape); });
  return 0;
}

bb_voices* bb_voices_load(const char* path) {
  return guard([&]() -> bb_voices* {
    BB_CHECK(path, "null path");
    std::ifstream f(path, std::ios::binary);
    BB_CHECK(f.good(), std::string("cannot open voices ") + path);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t size = buf.size();
    BB_CHECK(size >= 16 && std::memcmp(buf.data(), "KTV1", 4) == 0, "not a .ktv file");
    uint32_t n, dim;
    std::memcpy(&n, buf.data() + 4, 4);
    std::memcpy(&dim, buf.data() + 8, 4);
    BB_CHECK(dim == 256 && n <= (size - 16) / 48, "bad voices header");
    auto v = std::make_unique<bb_voices>();
    for (uint32_t i = 0; i < n; ++i) {
      const char* r = buf.data() + 16 + (size_t)i * 48;
      char name[33] = {0};
      std::memcpy(name, r, 32);
      uint32_t rows;
      uint64_t off;
      std::memcpy(&rows, r + 32, 4);
      std::memcpy(&off, r + 40, 8);
      const size_t row_bytes = 256 * sizeof(float);
      BB_CHECK(rows > 0 && off <= size && rows <= (size - off) / row_bytes, "truncated or corrupt voices file");
      v->names.emplace_back(name);
      v->packs.emplace_back((size_t)rows * 256);
      std::memcpy(v->packs.back().data(), buf.data() + off, (size_t)rows * row_bytes);
    }
    return v.release();
  }, nullptr);
}
void bb_voices_free(bb_voices* v) { delete v; }
int bb_voices_count(const bb_voices* v) { return v ? (int)v->names.size() : 0; }
const char* bb_voices_name(const bb_voices* v, int i) {
  if (!v || i < 0 || i >= (int)v->names.size()) {
    set_err("bb_voices_name: index out of range");
    return nullptr;
  }
  return v->names[(size_t)i].c_str();
}
int bb_voices_style(const bb_voices* v, const char* name, int n_tokens, float* out) {
  if (!v || !name || !out) return set_err("bb_voices_style: null argument");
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
struct bb_frontend {
  std::unique_ptr<bb::fe::Frontend> fe;
  std::vector<std::vector<int32_t>> tokens;
  std::vector<std::string> phonemes;
  std::string text;
};

bb_frontend* bb_frontend_load(const char* path) {
  return guard([&]() -> bb_frontend* {
    BB_CHECK(path, "null path");
    auto f = std::make_unique<bb_frontend>();
    f->fe = std::make_unique<bb::fe::Frontend>(path);
    return f.release();
  }, nullptr);
}

void bb_frontend_free(bb_frontend* f) { delete f; }

int bb_frontend_run(bb_frontend* f, const char* utf8) {
  return guard([&]() -> int {
    BB_CHECK(f && utf8, "null argument");
    f->tokens.clear();
    f->phonemes.clear();
    f->text.clear();
    bb::fe::FeResult r = (*f->fe)(std::string_view(utf8));
    f->text = bb::fe::to_utf8(r.text);
    for (size_t i = 0; i < r.chunks.size(); ++i) {
      f->phonemes.push_back(bb::fe::to_utf8(r.chunks[i]));
      f->tokens.emplace_back(r.tokens[i].begin(), r.tokens[i].end());
    }
    return (int)f->tokens.size();
  }, -1);
}

const int32_t* bb_frontend_tokens(const bb_frontend* f, int chunk, int* n_tokens) {
  if (!f || chunk < 0 || chunk >= (int)f->tokens.size()) {
    if (n_tokens) *n_tokens = 0;
    return nullptr;
  }
  if (n_tokens) *n_tokens = (int)f->tokens[chunk].size();
  return f->tokens[chunk].data();
}

const char* bb_frontend_phonemes(const bb_frontend* f, int chunk) {
  if (!f || chunk < 0 || chunk >= (int)f->phonemes.size()) return nullptr;
  return f->phonemes[chunk].c_str();
}

const char* bb_frontend_text(const bb_frontend* f) { return f ? f->text.c_str() : nullptr; }

