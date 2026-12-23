// kt_cli: run the engine on a .ktin bundle (written by tools/run_engine.py make-inputs) and report timings.
//
//   kt_cli model.ktw cases.ktin [--threads N] [--reps R] [--warmup W] [--out out.ktout] [--pin 4,5,6,7]
//                               [--no-noise] [--json]
//
// .ktin:  "KTIN" u32 n_cases, then per case: u32 name_len, name, u32 n_tokens, i32 tokens[n], f32 style[256],
//         f32 speed, u64 n_noise, f32 noise[n_noise]   (n_noise may be 0: use the engine's own PRNG)
// .ktout: "KTOU" u32 n_cases, then per case: u32 n_tokens, i32 durations[n], u64 n_samples, f32 wav[n]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "kitten_tts_test.h"

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/resource.h>
#elif defined(__APPLE__)
#include <sys/resource.h>
#endif

struct Case {
  std::string name;
  std::vector<int32_t> tokens;
  std::vector<float> style, noise;
  float speed = 1.f;
};

static double peak_rss_mb() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
  return ru.ru_maxrss / 1048576.0;
#else
  return ru.ru_maxrss / 1024.0;
#endif
}

template <class T>
static void rd(std::ifstream& f, T* p, size_t n) {
  f.read(reinterpret_cast<char*>(p), (std::streamsize)(n * sizeof(T)));
  if (!f) throw std::runtime_error("truncated .ktin");
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.ktw cases.ktin [--threads N] [--reps R] [--warmup W] [--out f] [--pin a,b] [--no-noise] [--json]\n", argv[0]);
    return 2;
  }
  int threads = 1, reps = 3, warmup = 1;
  bool use_noise = true, json = false, batch = false;
  std::string out_path;
  std::vector<int> pin;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--threads") threads = std::stoi(next());
    else if (a == "--reps") reps = std::stoi(next());
    else if (a == "--warmup") warmup = std::stoi(next());
    else if (a == "--out") out_path = next();
    else if (a == "--no-noise") use_noise = false;
    else if (a == "--json") json = true;
    else if (a == "--batch") batch = true;
    else if (a == "--pin") {
      std::string s = next();
      size_t p = 0;
      while (p < s.size()) {
        size_t q = s.find(',', p);
        pin.push_back(std::stoi(s.substr(p, q - p)));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    } else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }

  std::vector<Case> cases;
  try {
    std::ifstream f(argv[2], std::ios::binary);
    char magic[4];
    rd(f, magic, 4);
    if (std::memcmp(magic, "KTIN", 4) != 0) throw std::runtime_error("not a .ktin file");
    uint32_t n;
    rd(f, &n, 1);
    for (uint32_t i = 0; i < n; ++i) {
      Case c;
      uint32_t nl;
      rd(f, &nl, 1);
      c.name.resize(nl);
      rd(f, c.name.data(), nl);
      uint32_t nt;
      rd(f, &nt, 1);
      c.tokens.resize(nt);
      rd(f, c.tokens.data(), nt);
      c.style.resize(256);
      rd(f, c.style.data(), 256);
      rd(f, &c.speed, 1);
      uint64_t nn;
      rd(f, &nn, 1);
      c.noise.resize(nn);
      rd(f, c.noise.data(), nn);
      cases.push_back(std::move(c));
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }

  auto t0 = std::chrono::steady_clock::now();
  kt_model* m = kt_model_load(argv[1]);
  if (!m) { std::fprintf(stderr, "load: %s\n", kt_last_error()); return 1; }
  kt_ctx* ctx = kt_ctx_new(m, threads);
  if (!ctx) { std::fprintf(stderr, "ctx: %s\n", kt_last_error()); return 1; }
  if (!pin.empty()) kt_ctx_pin(ctx, pin.data(), (int)pin.size());
  double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  if (batch) {
    // All chunks as one paragraph: one-at-a-time vs pipelined kt_synthesize_batch. Same seed for both, so the
    // audio must be identical. Reports total time and time to the first chunk's audio.
    std::vector<const int32_t*> toks;
    std::vector<int> nts;
    std::vector<const float*> sts;
    for (auto& c : cases) { toks.push_back(c.tokens.data()); nts.push_back((int)c.tokens.size()); sts.push_back(c.style.data()); }
    const float speed = 1.f;
    struct Run { double total = 0, first = 0; std::vector<std::vector<float>> wavs; double audio = 0; };
    auto seq = [&]() {
      Run r;
      kt_set_seed(ctx, 7);
      auto t0 = std::chrono::steady_clock::now();
      for (size_t i = 0; i < cases.size(); ++i) {
        int64_t n = kt_synthesize(ctx, toks[i], nts[i], sts[i], speed);
        if (n < 0) { std::fprintf(stderr, "%s\n", kt_last_error()); std::exit(1); }
        if (i == 0) r.first = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const float* w = kt_wav(ctx, &n);
        r.wavs.emplace_back(w, w + n);
        r.audio += n / 24000.0;
      }
      r.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return r;
    };
    struct CB { Run* r; std::chrono::steady_clock::time_point t0; kt_ctx* ctx; };
    auto pipe = [&]() {
      Run r;
      kt_set_seed(ctx, 7);
      CB cb{&r, std::chrono::steady_clock::now(), ctx};
      int got = kt_synthesize_batch(ctx, (int)cases.size(), toks.data(), nts.data(), sts.data(), speed,
                                    [](void* u, int i) -> int {
                                      auto* c = static_cast<CB*>(u);
                                      if (i == 0) c->r->first = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c->t0).count();
                                      int64_t n;
                                      const float* w = kt_wav(c->ctx, &n);
                                      c->r->wavs.emplace_back(w, w + n);
                                      c->r->audio += n / 24000.0;
                                      return 1;
                                    }, &cb);
      if (got != (int)cases.size()) { std::fprintf(stderr, "batch: %s\n", kt_last_error()); std::exit(1); }
      r.total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cb.t0).count();
      return r;
    };
    seq(); pipe();  // warm-up
    std::vector<double> st, pt, sf, pf;
    Run a, b;
    for (int r = 0; r < reps; ++r) {
      a = seq(); b = pipe();
      st.push_back(a.total); pt.push_back(b.total); sf.push_back(a.first); pf.push_back(b.first);
    }
    std::sort(st.begin(), st.end()); std::sort(pt.begin(), pt.end());
    std::sort(sf.begin(), sf.end()); std::sort(pf.begin(), pf.end());
    bool same = a.wavs == b.wavs;
    std::printf("batch of %zu chunks (%.1f s audio), threads %d: sequential %.1f ms (rtf %.4f, first audio %.1f ms) | "
                "pipelined %.1f ms (rtf %.4f, first audio %.1f ms) | speed-up %.2fx | identical audio: %s\n",
                cases.size(), a.audio, threads, st[st.size() / 2], st[st.size() / 2] / 1000 / a.audio, sf[sf.size() / 2],
                pt[pt.size() / 2], pt[pt.size() / 2] / 1000 / b.audio, pf[pf.size() / 2], st[st.size() / 2] / pt[pt.size() / 2],
                same ? "yes" : "NO");
    kt_ctx_free(ctx);
    kt_model_free(m);
    return same ? 0 : 1;
  }

  std::FILE* out = nullptr;
  if (!out_path.empty()) {
    out = std::fopen(out_path.c_str(), "wb");
    uint32_t n = (uint32_t)cases.size();
    std::fwrite("KTOU", 1, 4, out);
    std::fwrite(&n, 4, 1, out);
  }
  double tot_audio = 0, tot_time = 0;
  std::map<std::string, double> prof;
  std::vector<std::string> prof_order;
  if (json) std::printf("{\"threads\": %d, \"load_ms\": %.2f, \"cases\": [", threads, load_ms);
  else std::printf("threads %d, load %.1f ms\n%-16s %6s %8s %10s %10s %8s %9s\n", threads, load_ms, "case", "tokens",
                   "audio_s", "first_ms", "median_ms", "rtf", "peak_MB");
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const Case& c = cases[ci];
    std::vector<double> times;
    int64_t ns = 0;
    for (int r = 0; r < warmup + reps; ++r) {
      if (use_noise && !c.noise.empty()) kt_set_noise(ctx, c.noise.data(), (int64_t)c.noise.size());
      auto a = std::chrono::steady_clock::now();
      ns = kt_synthesize(ctx, c.tokens.data(), (int)c.tokens.size(), c.style.data(), c.speed);
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
      if (ns < 0) { std::fprintf(stderr, "%s: %s\n", c.name.c_str(), kt_last_error()); return 1; }
      times.push_back(ms);
    }
    double first = times[0];
    std::vector<double> rest(times.begin() + std::min<size_t>(warmup, times.size() - 1), times.end());
    std::sort(rest.begin(), rest.end());
    double med = rest[rest.size() / 2];
    double audio = ns / 24000.0;
    tot_audio += audio;
    tot_time += med;
    double peak = kt_peak_scratch_bytes(ctx) / 1048576.0;
    if (const char* pr = kt_profile(ctx); pr && *pr) {
      // accumulate per-stage time of the last run
      std::string s = pr;
      size_t p = 0;
      while (p < s.size()) {
        size_t e = s.find('=', p), q = s.find(';', e);
        prof[s.substr(p, e - p)] += std::stod(s.substr(e + 1, q - e - 1));
        if (std::find(prof_order.begin(), prof_order.end(), s.substr(p, e - p)) == prof_order.end())
          prof_order.push_back(s.substr(p, e - p));
        p = q + 1;
      }
    }
    if (json)
      std::printf("%s{\"case\": \"%s\", \"tokens\": %zu, \"audio_s\": %.3f, \"first_ms\": %.2f, \"median_ms\": %.2f, \"rtf\": %.4f, \"peak_scratch_mb\": %.2f}",
                  ci ? ", " : "", c.name.c_str(), c.tokens.size(), audio, first, med, med / 1000.0 / audio, peak);
    else
      std::printf("%-16s %6zu %8.2f %10.1f %10.1f %8.4f %9.1f\n", c.name.c_str(), c.tokens.size(), audio, first, med,
                  med / 1000.0 / audio, peak);
    if (out) {
      // final (noise-replayed) run's outputs
      int nt;
      const int32_t* d = kt_durations(ctx, &nt);
      int64_t n;
      const float* w = kt_wav(ctx, &n);
      uint32_t u = (uint32_t)nt;
      uint64_t un = (uint64_t)n;
      std::fwrite(&u, 4, 1, out);
      std::fwrite(d, 4, nt, out);
      std::fwrite(&un, 8, 1, out);
      std::fwrite(w, 4, (size_t)n, out);
    }
  }
  if (json) std::printf("], \"total_rtf\": %.4f, \"peak_rss_mb\": %.1f}\n", tot_time / 1000.0 / tot_audio, peak_rss_mb());
  else std::printf("total rtf %.4f (median times over %.1f s of audio), peak RSS %.1f MB\n", tot_time / 1000.0 / tot_audio,
                   tot_audio, peak_rss_mb());
  if (!prof.empty() && !json) {
    double all = 0;
    for (auto& k : prof_order) all += prof[k];
    std::printf("stage profile (last run of each case, summed):\n");
    for (auto& k : prof_order) std::printf("  %-18s %9.1f ms  %5.1f%%\n", k.c_str(), prof[k], 100 * prof[k] / all);
  }
  if (out) std::fclose(out);
  kt_ctx_free(ctx);
  kt_model_free(m);
  return 0;
}
