// fe_probe <en_frontend.ktf> < NUL-separated UTF-8 texts > one JSON object per line, with every stage
// tests/fe/test_frontend.py compares against the Python goldens (same field names as the goldens).
#include <chrono>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

#include "../../src/fe/data.h"
#include "../../src/fe/frontend.h"
#include "../../src/fe/misaki.h"
#include "../../src/fe/spacy.h"
#include "../../src/fe/tts_norm.h"

using namespace bb::fe;

static std::string js(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o.push_back((char)c);
        }
    }
  }
  return o + "\"";
}
static std::string js(const U32& s) { return js(to_utf8(s)); }

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: fe_probe file.ktf [--stages] < texts\n");
    return 2;
  }
  bool stages = argc > 2 && std::string(argv[2]) == "--stages";
  auto t0 = std::chrono::steady_clock::now();
  Frontend fe(argv[1]);
  FeData data(argv[1]);
  SpacyTokenizer tok(data);
  SpacyTagger tagger(data);
  Fallback fb(data);
  Misaki mis(data, &fb);
  TtsNorm norm;
  double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "load %.1f ms\n", load_ms);
  std::string all((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
  size_t p = 0;
  double fe_ms = 0;
  while (p < all.size()) {
    size_t q = all.find('\0', p);
    if (q == std::string::npos) q = all.size();
    U32 text = from_utf8(std::string_view(all).substr(p, q - p));
    p = q + 1;
    std::string o = "{";
    try {
      if (stages) {
        U32 n = norm(text);
        o += "\"norm\": " + js(n);
        U32 pre = uni::lstrip(n);
        auto toks = tok(pre);
        auto tags = tagger(toks);
        auto feats = tagger.features(toks);
        o += ", \"sp\": [";
        for (size_t i = 0; i < toks.size(); ++i) {
          o += (i ? ", [" : "[") + js(toks[i].text) + ", " + js(toks[i].spacy ? std::string(" ") : std::string()) +
               ", " + js(tags[i]);
          for (uint64_t f : feats[i]) o += ", \"" + std::to_string(f) + "\"";
          o += "]";
        }
        o += "], \"misaki\": " + js(mis(n, nullptr)) + ", ";
      }
      auto s = std::chrono::steady_clock::now();
      FeResult r = fe(U32V(text));
      fe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
      o += "\"phonemes\": " + js(r.phonemes) + ", \"fallback\": [";
      for (size_t i = 0; i < r.fallback.size(); ++i)
        o += std::string(i ? ", " : "") + "[" + js(std::get<0>(r.fallback[i])) + ", " + js(std::get<1>(r.fallback[i])) +
             ", " + js(std::get<2>(r.fallback[i])) + "]";
      o += "], \"skipped\": [";
      for (size_t i = 0; i < r.skipped.size(); ++i) o += (i ? ", " : "") + js(r.skipped[i]);
      o += "], \"dropped\": [";
      for (size_t i = 0; i < r.dropped.size(); ++i) o += (i ? ", " : "") + js(r.dropped[i]);
      o += "], \"chunks\": [";
      for (size_t i = 0; i < r.chunks.size(); ++i) o += (i ? ", " : "") + js(r.chunks[i]);
      o += "], \"tokens\": [";
      for (size_t i = 0; i < r.tokens.size(); ++i) {
        o += i ? ", [" : "[";
        for (size_t k = 0; k < r.tokens[i].size(); ++k) o += (k ? ", " : "") + std::to_string(r.tokens[i][k]);
        o += "]";
      }
      o += "]";
    } catch (const std::exception& e) {
      o += std::string(o.size() > 1 ? ", " : "") + "\"error\": " + js(std::string(e.what()));
    }
    std::cout << o << "}\n";
  }
  std::fprintf(stderr, "front end total %.1f ms\n", fe_ms);
  if (FILE* f = std::fopen("/proc/self/status", "r")) {  // Linux / Android: peak resident memory
    char line[256];
    while (std::fgets(line, sizeof line, f))
      if (std::strncmp(line, "VmHWM", 5) == 0) std::fprintf(stderr, "%s", line);
    std::fclose(f);
  }
}
