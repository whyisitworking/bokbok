// kt_say: English text -> 24 kHz 16-bit WAV with nothing but the public C API (front end + engine),
// joining chunks as KittenTTS2Tiny.generate does: per-chunk post-processing, 0.15 s of silence between.
//
//   kt_say model.ktw voices.ktv en_frontend.ktf "Text to say." out.wav [--voice NAME] [--speed S]
//          [--threads N] [--precision fp32|fp16|fast] [--seed N]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "kitten_tts.h"

static void put16(FILE* f, uint16_t v) { std::fwrite(&v, 2, 1, f); }
static void put32(FILE* f, uint32_t v) { std::fwrite(&v, 4, 1, f); }

static bool write_wav(const char* path, const std::vector<float>& x, int rate) {
  FILE* f = std::fopen(path, "wb");
  if (!f) return false;
  uint32_t bytes = (uint32_t)x.size() * 2;
  std::fwrite("RIFF", 1, 4, f);
  put32(f, 36 + bytes);
  std::fwrite("WAVEfmt ", 1, 8, f);
  put32(f, 16);
  put16(f, 1);
  put16(f, 1);
  put32(f, (uint32_t)rate);
  put32(f, (uint32_t)rate * 2);
  put16(f, 2);
  put16(f, 16);
  std::fwrite("data", 1, 4, f);
  put32(f, bytes);
  for (float v : x) {
    float c = v < -1 ? -1 : v > 1 ? 1 : v;
    int16_t s = (int16_t)(c < 0 ? c * 32768.f : c * 32767.f);
    std::fwrite(&s, 2, 1, f);
  }
  return std::fclose(f) == 0;
}

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s model.ktw voices.ktv en_frontend.ktf \"text\" out.wav [--voice NAME] [--speed S] "
                 "[--threads N] [--precision fp32|fp16|fast] [--seed N]\n",
                 argv[0]);
    return 2;
  }
  std::string voice;
  float speed = 1.f;
  int threads = 4, precision = KT_PRECISION_FP32;
  unsigned long long seed = 0;
  try {
  for (int i = 6; i < argc; ++i) {
    std::string a = argv[i];
    const char* v = i + 1 < argc ? argv[i + 1] : "";
    if (a == "--voice") voice = v, ++i;
    else if (a == "--speed") speed = std::stof(v), ++i;
    else if (a == "--threads") threads = std::stoi(v), ++i;
    else if (a == "--seed") seed = std::stoull(v), ++i;
    else if (a == "--precision") {
      std::string p = v;
      precision = p == "fast" ? KT_PRECISION_FAST : p == "fp16" ? KT_PRECISION_FP16_VOCODER : KT_PRECISION_FP32;
      ++i;
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  } catch (const std::exception&) {
    std::fprintf(stderr, "bad option value\n");
    return 2;
  }
  using C = std::chrono::steady_clock;
  auto ms = [](C::time_point a) { return std::chrono::duration<double, std::milli>(C::now() - a).count(); };
  auto t0 = C::now();
  kt_model* m = kt_model_load(argv[1]);
  kt_voices* vs = kt_voices_load(argv[2]);
  kt_frontend* fe = kt_frontend_load(argv[3]);
  if (!m || !vs || !fe) {
    std::fprintf(stderr, "load failed: %s\n", kt_last_error());
    return 1;
  }
  if (voice.empty()) {
    const char* first = kt_voices_name(vs, 0);
    if (!first) {
      std::fprintf(stderr, "no voices in %s\n", argv[2]);
      return 1;
    }
    voice = first;
  }
  kt_ctx* c = kt_ctx_new(m, threads);
  if (!c) {
    std::fprintf(stderr, "%s\n", kt_last_error());
    return 1;
  }
  kt_ctx_set_precision(c, precision);
  kt_set_seed(c, seed);
  double load_ms = ms(t0);

  auto t1 = C::now();
  int n = kt_frontend_run(fe, argv[4]);
  double fe_ms = ms(t1);
  if (n < 0) {
    std::fprintf(stderr, "front end: %s\n", kt_last_error());
    return 1;
  }
  std::vector<float> out, style(256), buf;
  const int rate = 24000;
  double syn_ms = 0, first_ms = -1;
  for (int i = 0; i < n; ++i) {
    int nt = 0;
    const int32_t* tok = kt_frontend_tokens(fe, i, &nt);
    std::fprintf(stderr, "chunk %d: %s\n", i, kt_frontend_phonemes(fe, i));
    if (kt_voices_style(vs, voice.c_str(), nt, style.data()) != 0) {
      std::fprintf(stderr, "voice: %s\n", kt_last_error());
      return 1;
    }
    auto t2 = C::now();
    if (kt_synthesize(c, tok, nt, style.data(), speed) < 0) {
      std::fprintf(stderr, "synthesis: %s\n", kt_last_error());
      return 1;
    }
    int64_t ns = 0;
    const float* wav = kt_wav(c, &ns);
    int nd = 0;
    const int32_t* dur = kt_durations(c, &nd);
    buf.assign(wav, wav + ns);
    int64_t len = kt_postprocess(buf.data(), ns, dur, nd, i == 0, buf.data());
    syn_ms += ms(t2);
    if (first_ms < 0) first_ms = fe_ms + ms(t2);
    if (i > 0) out.insert(out.end(), (size_t)(0.15 * rate), 0.f);
    out.insert(out.end(), buf.begin(), buf.begin() + len);
  }
  if (!write_wav(argv[5], out, rate)) {
    std::fprintf(stderr, "cannot write %s\n", argv[5]);
    return 1;
  }
  double audio_s = (double)out.size() / rate;
  std::printf("voice %s, %d chunk(s), %.2f s of audio | load %.0f ms, front end %.1f ms, synthesis %.0f ms "
              "(%.3f x real time), first audio after %.0f ms\n",
              voice.c_str(), n, audio_s, load_ms, fe_ms, syn_ms, audio_s > 0 ? syn_ms / 1000 / audio_s : 0.0,
              first_ms);
  kt_ctx_free(c);
  kt_frontend_free(fe);
  kt_voices_free(vs);
  kt_model_free(m);
  return 0;
}
