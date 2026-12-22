// Port of kittentts2_tiny/frontend/tts_norm.py: expand English text to its spoken form before G2P.
#pragma once
#include "unicode.h"

namespace kt::fe {
class TtsNorm {
 public:
  TtsNorm();
  ~TtsNorm();
  TtsNorm(const TtsNorm&) = delete;
  TtsNorm& operator=(const TtsNorm&) = delete;
  U32 operator()(U32V text) const;  // normalize(text)

 private:
  struct Impl;
  Impl* impl_;
};
}  // namespace kt::fe
