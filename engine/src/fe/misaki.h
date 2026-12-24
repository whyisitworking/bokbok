// misaki 0.9.4's English G2P (misaki/en.py: Lexicon + G2P, US, trf=False, unk="") and the KittenTTS
// training fallback that replaces espeak (kittentts2_tiny/frontend/english.py: CMUdict, then BART).
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "bart.h"
#include "data.h"
#include "regex.h"
#include "spacy.h"
#include "unicode.h"

namespace bb::fe {

using OptU32 = std::optional<U32>;
using OptStress = std::optional<double>;
using OptTag = std::optional<std::string>;

struct TokenContext {
  std::optional<bool> future_vowel;  // None / False / True
  bool future_to = false;
};

struct MToken {
  U32 text;
  std::string tag;
  U32 whitespace;
  OptU32 phonemes;
  // MToken.Underscore
  bool is_head = true;
  OptU32 alias;
  OptStress stress;
  OptU32 currency;
  std::string num_flags;
  bool prespace = false;
};

// english.py Fallback: CMUdict whole word, else hyphen parts, else the BART; digits spelled out.
class Fallback {
 public:
  explicit Fallback(const FeData& d);
  void reset() { used.clear(); skipped.clear(); }
  // Fallback.__call__ on a token's text: phonemes, or nullopt when nothing in it is sayable
  OptU32 operator()(U32V text);
  std::vector<std::tuple<U32, U32, std::string>> used;  // (word, phonemes, source)
  std::vector<U32> skipped;

 private:
  OptU32 cmu(U32V word) const;
  U32 word(U32V w, std::vector<std::string>& sources);
  U32 bart(U32V w);
  StrTable cmu_;
  Bart bart_;
  Regex pieces_;
  std::unordered_map<U32, U32> memo_;
};

class Lexicon {
 public:
  explicit Lexicon(const FeData& d);
  // Lexicon.__call__(tk, ctx) -> phonemes (rating dropped: nothing downstream reads it)
  OptU32 operator()(const MToken& tk, const TokenContext* ctx) const;

 private:
  struct Entry {
    bool found = false;
    bool is_dict = false;
    OptU32 str;                                        // plain value
    std::vector<std::pair<std::string, OptU32>> dict;  // tag -> phonemes (None allowed)
  };
  Entry gold(U32V w) const;
  Entry silver(U32V w) const;
  bool in_gold(U32V w) const;
  bool in_silver(U32V w) const;
  OptU32 get_NNP(U32V word) const;
  OptU32 get_special_case(U32V word, const std::string& tag, OptStress stress, const TokenContext* ctx) const;
  bool is_known(U32V word) const;
  OptU32 lookup(U32 word, OptTag tag, OptStress stress, const TokenContext* ctx) const;
  OptU32 stem_s(U32V word, OptTag tag, OptStress stress, const TokenContext* ctx) const;
  OptU32 stem_ed(U32V word, OptTag tag, OptStress stress, const TokenContext* ctx) const;
  OptU32 stem_ing(U32V word, OptTag tag, OptStress stress, const TokenContext* ctx) const;
  OptU32 get_word(U32 word, const std::string& tag, OptStress stress, const TokenContext* ctx) const;
  OptU32 get_number(U32 word, const OptU32& currency, bool is_head, const std::string& num_flags) const;
  OptU32 append_currency(const U32& ps, const OptU32& currency) const;

  StrTable gold_, silver_;
  Regex vs_, ing_, num_suffix_, split_az_;
};

class Misaki {
 public:
  Misaki(const FeData& d, Fallback* fallback);
  // G2P.__call__(text): the phoneme string, and the texts of tokens left unsaid (phonemes None)
  U32 operator()(U32V text, std::vector<U32>* unsaid) const;
  const SpacyTokenizer& tokenizer() const { return tok_; }
  const SpacyTagger& tagger() const { return tag_; }

 private:
  SpacyTokenizer tok_;
  SpacyTagger tag_;
  Lexicon lex_;
  Fallback* fallback_;
  Regex subtok_;
};

}  // namespace bb::fe
