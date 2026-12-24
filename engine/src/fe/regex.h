// A small backtracking regex engine with CPython 3.11 `re` semantics on code-point strings,
// plus the few `regex`-module features misaki's subtokenizer uses (\p{..}). It exists so the
// C++ front end makes exactly the same splits and substitutions as the Python reference.
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "unicode.h"

namespace bb::fe {

struct Match {
  bool ok = false;
  // spans[g] = {start, end} for group g (0 = whole match); {-1, -1} when the group did not take part
  std::vector<std::pair<long, long>> spans;
  explicit operator bool() const { return ok; }
  long start(int g = 0) const { return spans[g].first; }
  long end(int g = 0) const { return spans[g].second; }
  bool has(int g) const { return g < (int)spans.size() && spans[g].first >= 0; }
  U32 group(U32V s, int g = 0) const {
    return has(g) ? U32(s.substr(spans[g].first, spans[g].second - spans[g].first)) : U32();
  }
};

class Regex {
 public:
  enum Flags : int {
    IGNORECASE = 1,   // re.I
    DOTALL = 2,       // re.S
    MULTILINE = 4,    // re.M
    REGEX_MODULE = 8, // `regex` module dialect: \p{L} \p{Lu} \p{Ll} (and \P{..}); \d = regex's digits
  };
  Regex() = default;
  // Throws std::runtime_error for syntax the engine does not support.
  explicit Regex(std::string_view pattern_utf8, int flags = 0);
  Regex(const Regex&) = default;
  Regex& operator=(const Regex&) = default;
  ~Regex();

  Match search(U32V s, size_t pos = 0) const;     // re.search(s, pos)
  Match match(U32V s, size_t pos = 0) const;      // re.match: anchored at pos
  Match fullmatch(U32V s) const;                  // re.fullmatch
  std::vector<Match> finditer(U32V s) const;      // re.finditer, including empty matches
  // re.sub with a callable replacement; count = 0 means all
  U32 sub(U32V s, const std::function<U32(const Match&)>& repl, int count = 0) const;
  // re.sub with a template replacement: supports \1..\99, \g<n>, \n, \t, \\ escapes
  U32 sub(U32V s, U32V repl, int count = 0) const;
  // re.split (3.7+ semantics: empty matches split too); captured groups are included, unset
  // groups appear as empty strings with *unset set (when given) at their index
  std::vector<U32> split(U32V s, int maxsplit = 0, std::vector<bool>* unset = nullptr) const;
  int groups() const;
  bool valid() const { return (bool)prog_; }

  struct Prog;

 private:
  std::shared_ptr<const Prog> prog_;
};

}  // namespace bb::fe
