// English text -> phoneme chunks -> model token ids, exactly as kittentts2_tiny.frontend does for the
// nano / pico models (phonemizer v1): tts_norm, misaki + spaCy, CMUdict / BART fallback, the training
// FOLD table, the vocab filter, and the 350-phoneme chunking.
// Not thread-safe (the fallback keeps a memo and per-call reports): use one Frontend per thread.
#pragma once
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "unicode.h"

namespace kt::fe {

struct FeResult {
  U32 text;                                              // after tts_norm: what the G2P saw
  U32 phonemes;                                          // chunks joined by " | " when split
  std::vector<std::tuple<U32, U32, std::string>> fallback;  // (word, phonemes, "CMUdict"/"BART"/...)
  std::vector<U32> skipped;                              // text nothing could pronounce
  std::vector<U32> dropped;                              // phoneme symbols outside the vocab
  std::vector<U32> chunks;                               // at most 350 phonemes each
  std::vector<std::vector<int>> tokens;                  // per chunk: [0] + ids + [10, 0]
};

class Frontend {
 public:
  explicit Frontend(const std::string& ktf_path);
  ~Frontend();
  // Throws std::runtime_error for text over 10,000 code points. Runs of more than 80 characters without
  // whitespace, links apart, get a space inserted every 80 (real words are far shorter; such runs cost cubic time).
  FeResult operator()(std::string_view utf8_text);
  FeResult operator()(U32V text);
  // Intermediate stages, for tests
  U32 normalize(U32V text) const;
  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace kt::fe
