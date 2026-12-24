// ort_cli: the bb_cli benchmark, but running KittenML's ONNX model through ONNX Runtime (C++ API). Same
// .ktin input, same report columns and .ktout output, so the two can be compared run for run on a phone.
//
//   ort_cli model.onnx cases.ktin [--threads N] [--reps R] [--warmup W] [--out out.ktout] [--json]
//
// Session options match phase0/scripts/bench_ort.py: intra_op_num_threads = N, inter_op = 1, default graph
// optimisation (all). The model draws its own noise (RandomNormalLike), so .ktin noise is ignored.
// Build (NDK): clang++ -O2 -std=c++17 -I<aar>/headers ort_cli.cpp -L<aar>/jni/arm64-v8a -lonnxruntime
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <sys/resource.h>

struct Case {
  std::string name;
  std::vector<int64_t> tokens;
  std::vector<float> style;
  float speed = 1.f;
};

template <class T>
static void rd(std::ifstream& f, T* p, size_t n) {
  f.read(reinterpret_cast<char*>(p), (std::streamsize)(n * sizeof(T)));
  if (!f) throw std::runtime_error("truncated .ktin");
}

static double peak_rss_mb() {
  struct rusage ru {};
  getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
  return ru.ru_maxrss / 1048576.0;
#else
  return ru.ru_maxrss / 1024.0;
#endif
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s model.onnx cases.ktin [--threads N] [--reps R] [--warmup W] [--out f] [--json]\n", argv[0]);
    return 2;
  }
  int threads = 1, reps = 3, warmup = 1;
  bool json = false;
  std::string out_path;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--threads") threads = std::stoi(next());
    else if (a == "--reps") reps = std::stoi(next());
    else if (a == "--warmup") warmup = std::stoi(next());
    else if (a == "--out") out_path = next();
    else if (a == "--json") json = true;
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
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
      uint32_t nl, nt;
      rd(f, &nl, 1);
      c.name.resize(nl);
      rd(f, c.name.data(), nl);
      rd(f, &nt, 1);
      std::vector<int32_t> t(nt);
      rd(f, t.data(), nt);
      c.tokens.assign(t.begin(), t.end());
      c.style.resize(256);
      rd(f, c.style.data(), 256);
      rd(f, &c.speed, 1);
      uint64_t nn;
      rd(f, &nn, 1);
      f.seekg((std::streamoff)(nn * 4), std::ios::cur);
      cases.push_back(std::move(c));
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }

  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ort_cli");
    Ort::SessionOptions so;
    so.SetIntraOpNumThreads(threads);
    so.SetInterOpNumThreads(1);
    auto t0 = std::chrono::steady_clock::now();
    Ort::Session sess(env, argv[1], so);
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* in_names[] = {"input_ids", "style", "speed"};
    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> out_s;
    for (size_t i = 0; i < sess.GetOutputCount(); ++i) out_s.push_back(sess.GetOutputNameAllocated(i, alloc).get());
    std::vector<const char*> out_names;
    int wav_i = -1, dur_i = -1;
    for (size_t i = 0; i < out_s.size(); ++i) {
      out_names.push_back(out_s[i].c_str());
      if (out_s[i] == "waveform") wav_i = (int)i;
      if (out_s[i] == "durations") dur_i = (int)i;
    }
    if (wav_i < 0 || dur_i < 0) throw std::runtime_error("model lacks waveform/durations outputs");

    std::FILE* out = nullptr;
    if (!out_path.empty()) {
      out = std::fopen(out_path.c_str(), "wb");
      uint32_t n = (uint32_t)cases.size();
      std::fwrite("KTOU", 1, 4, out);
      std::fwrite(&n, 4, 1, out);
    }
    double tot_audio = 0, tot_time = 0;
    if (json) std::printf("{\"runtime\": \"onnxruntime-%s\", \"threads\": %d, \"load_ms\": %.2f, \"cases\": [", OrtGetApiBase()->GetVersionString(), threads, load_ms);
    else std::printf("onnxruntime %s, threads %d, load %.1f ms\n%-16s %6s %8s %10s %10s %8s\n", OrtGetApiBase()->GetVersionString(),
                     threads, load_ms, "case", "tokens", "audio_s", "first_ms", "median_ms", "rtf");
    for (size_t ci = 0; ci < cases.size(); ++ci) {
      Case& c = cases[ci];
      int64_t tshape[2] = {1, (int64_t)c.tokens.size()}, sshape[2] = {1, 256}, pshape[1] = {1};
      std::vector<double> times;
      std::vector<Ort::Value> res;
      for (int r = 0; r < warmup + reps; ++r) {
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<int64_t>(mi, c.tokens.data(), c.tokens.size(), tshape, 2));
        in.push_back(Ort::Value::CreateTensor<float>(mi, c.style.data(), 256, sshape, 2));
        in.push_back(Ort::Value::CreateTensor<float>(mi, &c.speed, 1, pshape, 1));
        auto a = std::chrono::steady_clock::now();
        res = sess.Run(Ort::RunOptions{nullptr}, in_names, in.data(), 3, out_names.data(), out_names.size());
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
      }
      size_t ns = res[wav_i].GetTensorTypeAndShapeInfo().GetElementCount();
      size_t nd = res[dur_i].GetTensorTypeAndShapeInfo().GetElementCount();
      double first = times[0];
      std::vector<double> rest(times.begin() + std::min<size_t>(warmup, times.size() - 1), times.end());
      std::sort(rest.begin(), rest.end());
      double med = rest[rest.size() / 2], audio = ns / 24000.0;
      tot_audio += audio;
      tot_time += med;
      if (json)
        std::printf("%s{\"case\": \"%s\", \"tokens\": %zu, \"audio_s\": %.3f, \"first_ms\": %.2f, \"median_ms\": %.2f, \"rtf\": %.4f}",
                    ci ? ", " : "", c.name.c_str(), c.tokens.size(), audio, first, med, med / 1000.0 / audio);
      else
        std::printf("%-16s %6zu %8.2f %10.1f %10.1f %8.4f\n", c.name.c_str(), c.tokens.size(), audio, first, med, med / 1000.0 / audio);
      if (out) {
        const int64_t* d = res[dur_i].GetTensorData<int64_t>();
        std::vector<int32_t> d32(d, d + nd);
        uint32_t u = (uint32_t)nd;
        uint64_t un = ns;
        std::fwrite(&u, 4, 1, out);
        std::fwrite(d32.data(), 4, nd, out);
        std::fwrite(&un, 8, 1, out);
        std::fwrite(res[wav_i].GetTensorData<float>(), 4, ns, out);
      }
    }
    if (json) std::printf("], \"total_rtf\": %.4f, \"peak_rss_mb\": %.1f}\n", tot_time / 1000.0 / tot_audio, peak_rss_mb());
    else std::printf("total rtf %.4f (median times over %.1f s of audio), peak RSS %.1f MB\n", tot_time / 1000.0 / tot_audio, tot_audio, peak_rss_mb());
    if (out) std::fclose(out);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ort: %s\n", e.what());
    return 1;
  }
  return 0;
}
