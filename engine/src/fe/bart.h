// The 0.75 M-parameter character BART (PeterReid/graphemes_to_phonemes_en_us) that english.py's Fallback
// runs on words neither misaki nor CMUdict knows: 1 encoder + 1 decoder layer, d_model 128, 1 head,
// greedy decoding as transformers' generate(max_length=64, num_beams=1) with forced EOS.
#pragma once
#include <vector>

#include "data.h"
#include "unicode.h"

namespace bb::fe {

class Bart {
 public:
  explicit Bart(const FeData& d);
  // Fallback._bart before its final ɾ/ʔ substitution: one word -> phonemes (chunks of max_len - 2)
  U32 g2p(U32V word) const;
  const U32& graphemes() const { return graph_; }  // the characters with token ids (index > 3)

 private:
  std::vector<int> generate(const std::vector<int>& ids) const;
  struct Lin { const float *w, *b; int out, in; };
  struct LN { const float *g, *b; };
  struct Attn { Lin q, k, v, o; };
  Lin lin(const FeData& d, const std::string& n, int out, int in) const;
  LN ln(const FeData& d, const std::string& n) const;

  U32 graph_all_, phon_all_, graph_;
  int max_len_ = 64, vocab_ = 63;
  const float *shared_, *final_bias_, *enc_pos_, *dec_pos_;
  LN enc_ln_emb_, dec_ln_emb_, enc_ln1_, enc_ln2_, dec_ln1_, dec_ln2_, dec_ln3_;
  Attn enc_sa_, dec_sa_, dec_ca_;
  Lin enc_fc1_, enc_fc2_, dec_fc1_, dec_fc2_;
};

}  // namespace bb::fe
