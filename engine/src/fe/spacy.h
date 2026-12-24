// A port of the two spaCy pieces misaki runs: the English tokenizer (spacy/tokenizer.pyx 3.8, with
// en_core_web_sm 3.8.0's rules) and the tok2vec + tagger network that assigns Penn Treebank tags.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "data.h"
#include "regex.h"
#include "unicode.h"

namespace bb::fe {

struct SpToken {
  U32 text;          // orth
  U32 norm;          // token-level NORM from a special case (empty: none)
  bool spacy = false;  // followed by a single space
};

uint64_t murmur64a(const void* key, size_t len, uint64_t seed);                 // murmurhash.hash64
void murmur3_x86_128_u64(uint64_t key, uint32_t seed, uint32_t out[4]);        // thinc ops.hash

class SpacyTokenizer {
 public:
  explicit SpacyTokenizer(const FeData& d);
  std::vector<SpToken> operator()(U32V text) const;

  size_t find_prefix(U32V s) const;
  size_t find_suffix(U32V s) const;

 private:
  void tokenize_affixes(U32V s, bool specials, std::vector<SpToken>& out) const;
  void tokenize_chunk(U32V s, bool specials, std::vector<SpToken>& out) const;
  void apply_special_cases(U32V text, std::vector<SpToken>& doc) const;
  const std::vector<SpToken>* special(U32V s) const;

  std::unordered_map<U32, std::vector<SpToken>> specials_;
  // phrase-matcher patterns (token orths) for the special cases that need retokenising
  std::vector<std::vector<U32>> patterns_;
  std::unordered_map<U32, std::vector<int>> by_first_;  // first orth -> pattern indices
  Regex prefix_, suffix_, infix_, url_;
};

class SpacyTagger {
 public:
  explicit SpacyTagger(const FeData& d);
  // One tag (e.g. "NN", "VBD", "-LRB-") per token, as en_core_web_sm's tagger.
  std::vector<std::string> operator()(const std::vector<SpToken>& toks) const;
  // Feature ids per token (NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE), for tests.
  std::vector<std::array<uint64_t, 6>> features(const std::vector<SpToken>& toks) const;
  // tok2vec output [N, 96] and tagger logits [N, 50], for tests.
  void forward(const std::vector<SpToken>& toks, std::vector<float>* t2v, std::vector<float>* logits) const;
  uint64_t string_id(U32V s) const;   // StringStore.add: symbol id, else murmur64a(utf8, 1); "" -> 0

 private:
  StrTable symbols_, norms_, base_norms_;
  const float* E_[6];
  uint32_t nV_[6], seed_[6];
  const float *W_[5], *b_[5], *G_[5], *bn_[5];
  const float *tW_, *tb_;
  std::vector<std::string> labels_;
};

U32 word_shape(U32V s);  // spacy.lang.lex_attrs.word_shape

}  // namespace bb::fe
