// Derived from misaki 0.9.4 (misaki/en.py, Copyright hexgrad, Apache-2.0) and KittenTTS english.py
// (Copyright KittenML, Apache-2.0). Changed: ported to C++. See THIRD_PARTY_NOTICES.md.
// A line-by-line port of misaki 0.9.4 misaki/en.py (Lexicon, G2P; US English, version None, unk="")
// and of kittentts2_tiny/frontend/english.py's Fallback. Python names are kept so the two can be read
// side by side. Where the Python would raise (it never does on the golden corpus), this returns None.
//
// G2P.preprocess only strips markdown-style links "[text](feature)"; tts_norm replaces every '[' and
// ']' with a space before the G2P runs, so no link can reach it and preprocess reduces to lstrip().
#include "misaki.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "../common.h"
#include "num2words.h"
#include "pystr.h"

namespace kt::fe {
namespace {

const U32 PRIMARY = U"ˈ", SECONDARY = U"ˌ";
const U32 STRESSES = U"ˌˈ";
const U32 VOWELS = U"AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
const U32 CONSONANTS = U"bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
const U32 US_TAUS = U"AIOWYiuæɑəɛɪɹʊʌ";
const U32 DIPHTHONGS = U"AIOQWYʤʧ";
const U32 PUNCTS = U";:,.!?—…\"“”";
const U32 NON_QUOTE_PUNCTS = U";:,.!?—…";
const U32 SUBTOKEN_JUNKS = U"',-._‘’/";

bool is_vowel(char32_t c) { return VOWELS.find(c) != U32::npos; }
bool has_any(U32V s, U32V set) {
  for (char32_t c : s)
    if (set.find(c) != U32V::npos) return true;
  return false;
}
bool in_lexicon_ords(char32_t c) { return c == 39 || c == 45 || (c >= 65 && c <= 90) || (c >= 97 && c <= 122); }
bool all_lexicon_ords(U32V s) {
  for (char32_t c : s)
    if (!in_lexicon_ords(c)) return false;
  return true;
}

// is_digit(text): re.match(r'^[0-9]+$', text) -- `$` also matches before one trailing "\n"
bool is_digit_str(U32V s) {
  size_t n = s.size();
  if (n && s[n - 1] == U'\n') --n;
  if (n == 0) return false;
  for (size_t i = 0; i < n; ++i)
    if (s[i] < U'0' || s[i] > U'9') return false;
  return true;
}

U32 restress(U32V ps) {
  // only ever called with exactly one stress mark, at index 0, and a vowel somewhere after it:
  // the mark moves to just before the first vowel
  U32 rest(ps.substr(1));
  size_t v = 0;
  while (v < rest.size() && !is_vowel(rest[v])) ++v;
  return rest.substr(0, v) + U32(1, ps[0]) + rest.substr(v);
}

OptU32 apply_stress(const OptU32& ps_in, OptStress stress) {
  if (!stress) return ps_in;
  if (!ps_in) return std::nullopt;  // Python: TypeError on some branches, None on others
  const U32& ps = *ps_in;
  double s = *stress;
  bool has_p = py::contains(ps, PRIMARY), has_s = py::contains(ps, SECONDARY);
  if (s < -1) return py::replace(py::replace(ps, PRIMARY, U""), SECONDARY, U"");
  if (s == -1 || ((s == 0 || s == -0.5) && has_p))
    return py::replace(py::replace(ps, SECONDARY, U""), PRIMARY, SECONDARY);
  if ((s == 0 || s == 0.5 || s == 1) && !has_p && !has_s) {
    if (!has_any(ps, VOWELS)) return ps;
    return restress(SECONDARY + ps);
  }
  if (s >= 1 && !has_p && has_s) return py::replace(ps, SECONDARY, PRIMARY);
  if (s > 1 && !has_p && !has_s) {
    if (!has_any(ps, VOWELS)) return ps;
    return restress(PRIMARY + ps);
  }
  return ps;
}

int stress_weight(const OptU32& ps) {
  if (!ps || ps->empty()) return 0;
  int w = 0;
  for (char32_t c : *ps) w += DIPHTHONGS.find(c) != U32::npos ? 2 : 1;
  return w;
}

std::string parent_tag(const std::string& tag) {
  if (tag.rfind("VB", 0) == 0) return "VERB";
  if (tag.rfind("NN", 0) == 0) return "NOUN";
  if (tag.rfind("ADV", 0) == 0 || tag.rfind("RB", 0) == 0) return "ADV";
  if (tag.rfind("ADJ", 0) == 0 || tag.rfind("JJ", 0) == 0) return "ADJ";
  return tag;
}
OptTag parent_tag(const OptTag& tag) { return tag ? OptTag(parent_tag(*tag)) : std::nullopt; }

const char* const CURRENCY_UNITS[3][3] = {{"$", "dollar", "cent"}, {"£", "pound", "pence"}, {"€", "euro", "cent"}};
const char* const* currency_units(const OptU32& c) {
  if (!c) return nullptr;
  std::string u = to_utf8(*c);
  for (auto& row : CURRENCY_UNITS)
    if (u == row[0]) return row;
  return nullptr;
}
bool is_ordinal_suffix(const OptU32& s) {
  return s && (*s == U"st" || *s == U"nd" || *s == U"rd" || *s == U"th");
}

U32 numeric_if_needed(U32V w) {
  U32 out;
  for (char32_t c : w) {
    if (uni::is_digit(c)) {
      int v = uni::digit_value(c);
      if (v >= 0) {
        out += from_utf8(std::to_string(v));
        continue;
      }
    }
    out.push_back(c);
  }
  return out;
}

U32 s_suffix(const U32& stem) {  // Lexicon._s, US
  char32_t c = stem.back();
  if (U32(U"ptkfθ").find(c) != U32::npos) return stem + U"s";
  if (U32(U"szʃʒʧʤ").find(c) != U32::npos) return stem + U"ᵻz";
  return stem + U"z";
}
OptU32 _s(const OptU32& stem) { return (!stem || stem->empty()) ? std::nullopt : OptU32(s_suffix(*stem)); }
OptU32 _ed(const OptU32& st) {
  if (!st || st->empty()) return std::nullopt;
  const U32& stem = *st;
  char32_t c = stem.back();
  if (U32(U"pkfθʃsʧ").find(c) != U32::npos) return stem + U"t";
  if (c == U'd') return stem + U"ᵻd";
  if (c != U't') return stem + U"d";
  if (stem.size() < 2) return stem + U"ɪd";
  if (US_TAUS.find(stem[stem.size() - 2]) != U32::npos) return stem.substr(0, stem.size() - 1) + U"ɾᵻd";
  return stem + U"ᵻd";
}
OptU32 _ing(const OptU32& st) {
  if (!st || st->empty()) return std::nullopt;
  const U32& stem = *st;
  if (stem.size() > 1 && stem.back() == U't' && US_TAUS.find(stem[stem.size() - 2]) != U32::npos)
    return stem.substr(0, stem.size() - 1) + U"ɾɪŋ";
  return stem + U"ɪŋ";
}

U32 lower(U32V s) { return uni::lower(s); }
U32 upper(U32V s) { return uni::upper(s); }

}  // namespace

// =================================================================================================
// Lexicon

Lexicon::Lexicon(const FeData& d)
    : gold_(d.table("lex.gold")),
      silver_(d.table("lex.silver")),
      vs_(R"((?i)vs\.?$)"),
      ing_(R"(([bcdgklmnprstvxz])\1ing$|cking$)"),
      num_suffix_(R"([a-z']+$)"),
      split_az_(R"([^a-z]+)") {}

static void parse_entry(std::string_view v, bool* is_dict, OptU32* str,
                        std::vector<std::pair<std::string, OptU32>>* dict) {
  KT_CHECK(!v.empty(), "bad lexicon entry");
  if (v[0] == '\0') {
    *is_dict = false;
    *str = from_utf8(v.substr(1));
    return;
  }
  *is_dict = true;
  v = v.substr(1);
  size_t p = 0;
  while (p <= v.size()) {
    size_t q = v.find('\x1d', p);
    if (q == std::string_view::npos) q = v.size();
    std::string_view e = v.substr(p, q - p);
    size_t f = e.find('\x1f');
    KT_CHECK(f != std::string_view::npos, "bad lexicon dict entry");
    std::string_view val = e.substr(f + 1);
    dict->emplace_back(std::string(e.substr(0, f)), val == "\x1e" ? OptU32() : OptU32(from_utf8(val)));
    p = q + 1;
  }
}

Lexicon::Entry Lexicon::gold(U32V w) const {
  Entry e;
  if (auto v = gold_.get(to_utf8(w))) {
    e.found = true;
    parse_entry(*v, &e.is_dict, &e.str, &e.dict);
  }
  return e;
}
Lexicon::Entry Lexicon::silver(U32V w) const {
  Entry e;
  if (auto v = silver_.get(to_utf8(w))) {
    e.found = true;
    parse_entry(*v, &e.is_dict, &e.str, &e.dict);
  }
  return e;
}
bool Lexicon::in_gold(U32V w) const { return gold_.get(to_utf8(w)).has_value(); }
bool Lexicon::in_silver(U32V w) const { return silver_.get(to_utf8(w)).has_value(); }

static bool in_symbols(U32V w) { return w == U"%" || w == U"&" || w == U"+" || w == U"@"; }
static const char32_t* symbol_word(U32V w) {
  if (w == U"%") return U"percent";
  if (w == U"&") return U"and";
  if (w == U"+") return U"plus";
  if (w == U"@") return U"at";
  return nullptr;
}

OptU32 Lexicon::get_NNP(U32V word) const {
  U32 ps;
  for (char32_t c : word) {
    if (!uni::is_alpha(c)) continue;
    Entry e = gold(upper(U32(1, c)));
    if (!e.found || e.is_dict || !e.str) return std::nullopt;  // Python: a dict here would raise
    ps += *e.str;
  }
  OptU32 st = apply_stress(ps, 0.0);
  // ps.rsplit(SECONDARY, 1) then PRIMARY.join: the last secondary stress becomes primary
  U32 s = *st;
  size_t k = s.rfind(SECONDARY[0]);
  if (k != U32::npos) s[k] = PRIMARY[0];
  return s;
}

OptU32 Lexicon::get_special_case(U32V word, const std::string& tag, OptStress stress,
                                 const TokenContext* ctx) const {
  if (tag == "ADD" && (word == U"." || word == U"/"))
    return lookup(word == U"." ? U"dot" : U"slash", std::nullopt, -0.5, ctx);
  if (in_symbols(word)) return lookup(symbol_word(word), std::nullopt, std::nullopt, ctx);
  {
    U32 stripped = uni::strip(word, U".");
    if (py::contains(stripped, U'.') && uni::is_alpha(U32V(py::replace(word, U".", U"")))) {
      size_t longest = 0;
      for (const U32& part : py::split(word, U'.')) longest = std::max(longest, part.size());
      if (longest < 3) return get_NNP(word);
    }
  }
  if (word == U"a" || word == U"A") return tag == "DT" ? U32(U"ɐ") : U32(U"ˈA");
  if (word == U"am" || word == U"Am" || word == U"AM") {
    if (tag.rfind("NN", 0) == 0) return get_NNP(word);
    if (!ctx->future_vowel.has_value() || word != U"am" || (stress && *stress > 0)) return gold(U"am").str;
    return U32(U"ɐm");
  }
  if (word == U"an" || word == U"An" || word == U"AN") {
    if (word == U"AN" && tag.rfind("NN", 0) == 0) return get_NNP(word);
    return U32(U"ɐn");
  }
  if (word == U"I" && tag == "PRP") return SECONDARY + U"I";
  if ((word == U"by" || word == U"By" || word == U"BY") && parent_tag(tag) == "ADV") return U32(U"bˈI");
  if (word == U"to" || word == U"To" || (word == U"TO" && (tag == "TO" || tag == "IN"))) {
    if (!ctx->future_vowel.has_value()) return gold(U"to").str;
    return *ctx->future_vowel ? U32(U"tʊ") : U32(U"tə");
  }
  if (word == U"in" || word == U"In" || (word == U"IN" && tag != "NNP")) {
    U32 st = (!ctx->future_vowel.has_value() || tag != "IN") ? PRIMARY : U32();
    return st + U"ɪn";
  }
  if (word == U"the" || word == U"The" || (word == U"THE" && tag == "DT"))
    return (ctx->future_vowel.has_value() && *ctx->future_vowel) ? U32(U"ði") : U32(U"ðə");
  if (tag == "IN" && vs_.match(word)) return lookup(U"versus", std::nullopt, std::nullopt, ctx);
  if (word == U"used" || word == U"Used" || word == U"USED") {
    Entry e = gold(U"used");
    std::string want = ((tag == "VBD" || tag == "JJ") && ctx->future_to) ? "VBD" : "DEFAULT";
    for (auto& kv : e.dict)
      if (kv.first == want) return kv.second;
    return std::nullopt;
  }
  return std::nullopt;
}

bool Lexicon::is_known(U32V word) const {
  if (in_gold(word) || in_symbols(word) || in_silver(word)) return true;
  if (!uni::is_alpha(word) || !all_lexicon_ords(word)) return false;
  if (word.size() == 1) return true;
  if (word == U32V(upper(word)) && in_gold(lower(word))) return true;
  U32V rest = word.substr(1);
  return rest == U32V(upper(rest));
}

OptU32 Lexicon::lookup(U32 word, OptTag tag, OptStress stress, const TokenContext* ctx) const {
  std::optional<bool> is_NNP;
  if (word == upper(word) && !in_gold(word)) {
    word = lower(word);
    is_NNP = tag.has_value() && *tag == "NNP";
  }
  Entry e = gold(word);
  OptU32 ps;
  bool resolved = false;
  if (!e.found && !(is_NNP.has_value() && *is_NNP)) e = silver(word);
  if (e.found) {
    if (e.is_dict) {
      auto has = [&](const std::string& k) {
        for (auto& kv : e.dict)
          if (kv.first == k) return true;
        return false;
      };
      OptTag t = tag;
      if (ctx && !ctx->future_vowel.has_value() && has("None")) t = std::string("None");
      else if (!(t && has(*t))) t = parent_tag(t);
      bool got = false;
      if (t)
        for (auto& kv : e.dict)
          if (kv.first == *t) { ps = kv.second; got = true; break; }
      if (!got)
        for (auto& kv : e.dict)
          if (kv.first == "DEFAULT") { ps = kv.second; break; }
    } else {
      ps = e.str;
    }
    resolved = true;
  }
  (void)resolved;
  if (!ps || (is_NNP.has_value() && *is_NNP && !py::contains(*ps, PRIMARY))) {
    OptU32 nnp = get_NNP(word);
    if (nnp) return nnp;
  }
  return apply_stress(ps, stress);
}

OptU32 Lexicon::stem_s(U32V word, OptTag tag, OptStress stress, const TokenContext* ctx) const {
  if (word.size() < 3 || !py::endswith(word, U"s")) return std::nullopt;
  U32 stem;
  if (!py::endswith(word, U"ss") && is_known(word.substr(0, word.size() - 1))) {
    stem = word.substr(0, word.size() - 1);
  } else if ((py::endswith(word, U"'s") ||
              (word.size() > 4 && py::endswith(word, U"es") && !py::endswith(word, U"ies"))) &&
             is_known(word.substr(0, word.size() - 2))) {
    stem = word.substr(0, word.size() - 2);
  } else if (word.size() > 4 && py::endswith(word, U"ies") &&
             is_known(U32(word.substr(0, word.size() - 3)) + U"y")) {
    stem = U32(word.substr(0, word.size() - 3)) + U"y";
  } else {
    return std::nullopt;
  }
  return _s(lookup(stem, tag, stress, ctx));
}

OptU32 Lexicon::stem_ed(U32V word, OptTag tag, OptStress stress, const TokenContext* ctx) const {
  if (word.size() < 4 || !py::endswith(word, U"d")) return std::nullopt;
  U32 stem;
  if (!py::endswith(word, U"dd") && is_known(word.substr(0, word.size() - 1))) {
    stem = word.substr(0, word.size() - 1);
  } else if (word.size() > 4 && py::endswith(word, U"ed") && !py::endswith(word, U"eed") &&
             is_known(word.substr(0, word.size() - 2))) {
    stem = word.substr(0, word.size() - 2);
  } else {
    return std::nullopt;
  }
  return _ed(lookup(stem, tag, stress, ctx));
}

OptU32 Lexicon::stem_ing(U32V word, OptTag tag, OptStress stress, const TokenContext* ctx) const {
  if (word.size() < 5 || !py::endswith(word, U"ing")) return std::nullopt;
  U32 stem;
  if (word.size() > 5 && is_known(word.substr(0, word.size() - 3))) {
    stem = word.substr(0, word.size() - 3);
  } else if (is_known(U32(word.substr(0, word.size() - 3)) + U"e")) {
    stem = U32(word.substr(0, word.size() - 3)) + U"e";
  } else if (word.size() > 5 && ing_.search(word) && is_known(word.substr(0, word.size() - 4))) {
    stem = word.substr(0, word.size() - 4);
  } else {
    return std::nullopt;
  }
  return _ing(lookup(stem, tag, stress, ctx));
}

OptU32 Lexicon::get_word(U32 word, const std::string& tag, OptStress stress, const TokenContext* ctx) const {
  if (OptU32 ps = get_special_case(word, tag, stress, ctx)) return ps;
  U32 wl = lower(word);
  if (word.size() > 1 && uni::is_alpha(U32V(py::replace(word, U"'", U""))) && word != wl &&
      (tag != "NNP" || word.size() > 7) && !in_gold(word) && !in_silver(word) &&
      (word == upper(word) || U32V(word).substr(1) == U32V(lower(U32V(word).substr(1))))) {
    bool ok = in_gold(wl) || in_silver(wl);
    if (!ok) ok = stem_s(wl, tag, stress, ctx).has_value();
    if (!ok) ok = stem_ed(wl, tag, stress, ctx).has_value();
    if (!ok) ok = stem_ing(wl, tag, stress, ctx).has_value();
    if (ok) word = wl;
  }
  if (is_known(word)) return lookup(word, tag, stress, ctx);
  if (py::endswith(word, U"s'") && is_known(U32(U32V(word).substr(0, word.size() - 2)) + U"'s"))
    return lookup(U32(U32V(word).substr(0, word.size() - 2)) + U"'s", tag, stress, ctx);
  if (py::endswith(word, U"'") && is_known(U32V(word).substr(0, word.size() - 1)))
    return lookup(U32(U32V(word).substr(0, word.size() - 1)), tag, stress, ctx);
  if (OptU32 s = stem_s(word, tag, stress, ctx)) return s;
  if (OptU32 s = stem_ed(word, tag, stress, ctx)) return s;
  if (OptU32 s = stem_ing(word, tag, stress ? stress : OptStress(0.5), ctx)) return s;
  return std::nullopt;
}

OptU32 Lexicon::append_currency(const U32& ps, const OptU32& currency) const {
  if (!currency || currency->empty()) return ps;
  const char* const* row = currency_units(currency);
  if (!row) return ps;
  OptU32 c = stem_s(from_utf8(std::string(row[1]) + "s"), std::nullopt, std::nullopt, nullptr);
  return (c && !c->empty()) ? ps + U" " + *c : ps;
}

namespace {
bool is_currency_amount(U32V word) {
  if (!py::contains(word, U'.')) return true;
  if (py::count(word, U'.') > 1) return false;
  U32 cents = py::split(word, U'.')[1];
  return cents.size() < 3;  // set(cents) == {0} compares chars with an int: never true
}

bool is_number(U32V word, bool is_head) {
  bool any_digit = false;
  for (char32_t c : word) any_digit |= is_digit_str(U32V(&c, 1));
  if (!any_digit) return false;
  U32 w(word);
  for (U32V s : {U32V(U"ing"), U32V(U"'d"), U32V(U"ed"), U32V(U"'s"), U32V(U"st"), U32V(U"nd"), U32V(U"rd"),
                 U32V(U"th"), U32V(U"s")}) {
    if (py::endswith(w, s)) {
      w = w.substr(0, w.size() - s.size());
      break;
    }
  }
  for (size_t i = 0; i < w.size(); ++i) {
    char32_t c = w[i];
    if (!(is_digit_str(U32V(&c, 1)) || c == U',' || c == U'.' || (is_head && i == 0 && c == U'-'))) return false;
  }
  return true;
}

// Python int(s) for the ASCII-digit strings get_number passes; false where int() would raise
bool int_str(U32V s, std::string* out) {
  std::string t = to_utf8(s);
  size_t a = 0, b = t.size();
  while (a < b && uni::is_space((unsigned char)t[a])) ++a;
  while (b > a && uni::is_space((unsigned char)t[b - 1])) --b;
  t = t.substr(a, b - a);
  if (t.empty()) return false;
  size_t i = (t[0] == '+' || t[0] == '-') ? 1 : 0;
  if (i == t.size()) return false;
  for (size_t k = i; k < t.size(); ++k)
    if (t[k] < '0' || t[k] > '9') return false;
  *out = t;
  return true;
}
}  // namespace

OptU32 Lexicon::get_number(U32 word, const OptU32& currency, bool is_head, const std::string& num_flags) const {
  OptU32 suffix;
  if (Match m = num_suffix_.search(word)) {
    suffix = m.group(word);
    word = word.substr(0, word.size() - suffix->size());
  }
  std::vector<OptU32> result;
  bool failed = false;
  if (py::startswith(word, U"-")) {
    result.push_back(lookup(U"minus", std::nullopt, std::nullopt, nullptr));
    word = word.substr(1);
  }
  auto n2w = [&](const std::string& s, int kind) -> OptU32 {
    std::string out;
    bool ok = kind == 0 ? n2w::cardinal(s, &out) : kind == 1 ? n2w::ordinal(s, &out) : kind == 2 ? n2w::year(s, &out)
                                                                                                 : n2w::cardinal_float(s, &out);
    if (!ok) return std::nullopt;
    return from_utf8(out);
  };
  auto extend_num = [&](const U32& num, bool first, bool escape) {
    U32 text;
    if (escape) {
      text = num;
    } else {
      std::string digits;
      OptU32 w;
      if (!int_str(num, &digits) || !(w = n2w(digits, 0))) { failed = true; return; }
      text = *w;
    }
    std::vector<U32> splits = split_az_.split(text);
    for (size_t i = 0; i < splits.size(); ++i) {
      const U32& w = splits[i];
      if (w != U"and" || num_flags.find('&') != std::string::npos) {
        if (first && i == 0 && splits.size() > 1 && w == U"one" && num_flags.find('a') != std::string::npos)
          result.push_back(U32(U"ə"));
        else
          result.push_back(lookup(w, std::nullopt, w == U"point" ? OptStress(-2.0) : std::nullopt, nullptr));
      } else if (w == U"and" && num_flags.find('n') != std::string::npos && !result.empty()) {
        if (result.back()) result.back() = *result.back() + U"ən";
      }
    }
  };
  auto digits_of = [&](const U32& s, int kind) -> OptU32 {
    std::string d;
    if (!int_str(s, &d)) return std::nullopt;
    return n2w(d, kind);
  };

  if (is_digit_str(word) && is_ordinal_suffix(suffix)) {
    OptU32 w = digits_of(word, 1);
    if (!w) return std::nullopt;
    extend_num(*w, true, true);
  } else if (result.empty() && word.size() == 4 && !currency_units(currency) && is_digit_str(word)) {
    OptU32 w = digits_of(word, 2);
    if (!w) return std::nullopt;
    extend_num(*w, true, true);
  } else if (!is_head && !py::contains(word, U'.')) {
    U32 num = py::replace(word, U",", U"");
    if (num.empty()) return std::nullopt;  // Python: IndexError
    if (num[0] == U'0' || num.size() > 3) {
      for (char32_t n : num) extend_num(U32(1, n), false, false);
    } else if (num.size() == 3 && !py::endswith(num, U"00")) {
      extend_num(U32(1, num[0]), true, false);
      if (num[1] == U'0') {
        result.push_back(lookup(U"O", std::nullopt, -2.0, nullptr));
        extend_num(U32(1, num[2]), false, false);
      } else {
        extend_num(num.substr(1), false, false);
      }
    } else {
      extend_num(num, true, false);
    }
  } else if (py::count(word, U'.') > 1 || !is_head) {
    bool first = true;
    for (const U32& num : py::split(py::replace(word, U",", U""), U'.')) {
      if (num.empty()) {
      } else if (num[0] == U'0' || (num.size() != 2 && std::any_of(num.begin() + 1, num.end(),
                                                                     [](char32_t n) { return n != U'0'; }))) {
        for (char32_t n : num) extend_num(U32(1, n), false, false);
      } else {
        extend_num(num, first, false);
      }
      first = false;
    }
  } else if (currency_units(currency) && is_currency_amount(word)) {
    const char* const* row = currency_units(currency);
    std::vector<U32> parts = py::split(py::replace(word, U",", U""), U'.');
    std::vector<std::pair<std::string, std::string>> pairs;  // (int(num) as digits, unit)
    for (size_t i = 0; i < parts.size() && i < 2; ++i) {
      std::string d;
      if (parts[i].empty()) d = "0";
      else if (!int_str(parts[i], &d)) return std::nullopt;
      pairs.emplace_back(d, row[1 + i]);
    }
    auto is_zero = [](const std::string& d) {
      for (char c : d)
        if (c != '0' && c != '+' && c != '-') return false;
      return true;
    };
    auto is_one = [](const std::string& d) {  // abs(int(d)) == 1
      size_t i = (d[0] == '+' || d[0] == '-') ? 1 : 0;
      while (i + 1 < d.size() && d[i] == '0') ++i;
      return d.substr(i) == "1";
    };
    if (pairs.size() > 1) {
      if (is_zero(pairs[1].first)) pairs.resize(1);
      else if (is_zero(pairs[0].first)) pairs.erase(pairs.begin());
    }
    for (size_t i = 0; i < pairs.size(); ++i) {
      if (i > 0) result.push_back(lookup(U"and", std::nullopt, std::nullopt, nullptr));
      OptU32 w = n2w(pairs[i].first, 0);
      if (!w) return std::nullopt;
      // extend_num(int) -> num2words(int(num)); escape=False path on an int
      std::vector<U32> splits = split_az_.split(*w);
      for (size_t k = 0; k < splits.size(); ++k) {
        const U32& s = splits[k];
        if (s != U"and") result.push_back(lookup(s, std::nullopt, s == U"point" ? OptStress(-2.0) : std::nullopt, nullptr));
      }
      U32 unit = from_utf8(pairs[i].second);
      if (!is_one(pairs[i].first) && unit != U"pence")
        result.push_back(stem_s(unit + U"s", std::nullopt, std::nullopt, nullptr));
      else
        result.push_back(lookup(unit, std::nullopt, std::nullopt, nullptr));
    }
  } else {
    U32 w;
    if (is_digit_str(word)) {
      OptU32 t = digits_of(word, 0);
      if (!t) return std::nullopt;
      w = *t;
    } else if (!py::contains(word, U'.')) {
      OptU32 t = digits_of(py::replace(word, U",", U""), is_ordinal_suffix(suffix) ? 1 : 0);
      if (!t) return std::nullopt;
      w = *t;
    } else {
      w = py::replace(word, U",", U"");
      if (w[0] == U'.') {
        U32 out = U"point";
        for (size_t k = 1; k < w.size(); ++k) {
          OptU32 t = digits_of(U32(1, w[k]), 0);
          if (!t) return std::nullopt;
          out += U" " + *t;
        }
        w = out;
      } else {
        std::string s = to_utf8(w), out;
        if (!n2w::cardinal_float(s, &out)) return std::nullopt;
        w = from_utf8(out);
      }
    }
    extend_num(w, true, true);
  }
  if (failed || result.empty()) return std::nullopt;
  U32 joined;
  for (size_t i = 0; i < result.size(); ++i) {
    if (!result[i]) return std::nullopt;  // Python: TypeError in ' '.join
    if (i) joined += U" ";
    joined += *result[i];
  }
  if (suffix && (*suffix == U"s" || *suffix == U"'s")) return _s(joined);
  if (suffix && (*suffix == U"ed" || *suffix == U"'d")) return _ed(joined);
  if (suffix && *suffix == U"ing") return _ing(joined);
  return joined;
}

OptU32 Lexicon::operator()(const MToken& tk, const TokenContext* ctx) const {
  U32 word = tk.alias ? *tk.alias : tk.text;
  word = py::replace(py::replace(word, U"\u2018", U"'"), U"\u2019", U"'");
  word = uni::nfkc(word);
  word = numeric_if_needed(word);
  OptStress stress;
  if (word != lower(word)) stress = word == upper(word) ? 2.0 : 0.5;
  if (OptU32 ps = get_word(word, tk.tag, stress, ctx)) {
    OptU32 cur = append_currency(*ps, tk.currency);
    return apply_stress(cur, tk.stress);
  }
  if (is_number(word, tk.is_head)) {
    OptU32 ps = get_number(word, tk.currency, tk.is_head, tk.num_flags);
    return apply_stress(ps, tk.stress);
  }
  return std::nullopt;
}

// =================================================================================================
// Fallback (english.py)

namespace {
const char* const DIGIT_WORDS[10] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
U32 translit(U32V s) {
  U32 out;
  for (char32_t c : s) {
    switch (c) {
      case U'ø': out += U"o"; break;
      case U'Ø': out += U"O"; break;
      case U'ß': out += U"ss"; break;
      case U'æ': out += U"ae"; break;
      case U'Æ': out += U"AE"; break;
      case U'œ': out += U"oe"; break;
      case U'Œ': out += U"OE"; break;
      case U'ł': out += U"l"; break;
      case U'Ł': out += U"L"; break;
      case U'đ': out += U"d"; break;
      case U'Đ': out += U"D"; break;
      case U'\u2019': out += U"'"; break;
      default: out.push_back(c);
    }
  }
  return out;
}
std::string regex_escape_set(U32V s) {
  // re.escape then placed inside [...]: escape every non-alphanumeric ASCII char
  std::string out;
  for (char32_t c : s) {
    if (c < 128 && !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'))
      out.push_back('\\');
    out += to_utf8(U32(1, c));
  }
  return out;
}
}  // namespace

Fallback::Fallback(const FeData& d) : cmu_(d.table("lex.cmu")), bart_(d) {
  pieces_ = Regex("(\\d+)|([" + regex_escape_set(bart_.graphemes()) + "]+)|(.)", Regex::DOTALL);
}

OptU32 Fallback::cmu(U32V word) const {
  U32 w = uni::lower(word);
  if (auto v = cmu_.get(to_utf8(w))) return from_utf8(*v);
  if (py::endswith(w, U"'s")) {
    if (auto v = cmu_.get(to_utf8(U32V(w).substr(0, w.size() - 2)))) {
      U32 stem = from_utf8(*v);
      if (stem.empty()) return std::nullopt;
      char32_t c = stem.back();
      if (U32(U"ptkfθ").find(c) != U32::npos) return stem + U"s";
      if (U32(U"szʃʒʧʤ").find(c) != U32::npos) return stem + U"ᵻz";
      return stem + U"z";
    }
  }
  return std::nullopt;
}

U32 Fallback::bart(U32V w) {
  auto it = memo_.find(U32(w));
  if (it != memo_.end()) return it->second;
  U32 out = py::replace(py::replace(bart_.g2p(w), U"ɾ", U"T"), U"ʔ", U"t");
  if (memo_.size() >= 20000) memo_.clear();  // bounded on a long-running app (Python's memo grows forever)
  memo_.emplace(U32(w), out);
  return out;
}

U32 Fallback::word(U32V w, std::vector<std::string>& sources) {
  OptU32 ps = cmu(w);
  if (!ps && py::contains(w, U'-')) {
    std::vector<U32> parts;
    for (const U32& p : py::split(w, U'-'))
      if (!p.empty()) parts.push_back(word(p, sources));
    return py::join(parts, U" ");
  }
  std::string src = (ps && !ps->empty()) ? "CMUdict" : "BART";
  if (std::find(sources.begin(), sources.end(), src) == sources.end()) sources.push_back(src);
  return (ps && !ps->empty()) ? *ps : bart(w);
}

OptU32 Fallback::operator()(U32V text) {
  U32 t = uni::nfkd(translit(text));
  U32 t2;
  for (char32_t c : t)
    if (!uni::combining(c)) t2.push_back(c);
  std::vector<U32> out;
  std::vector<std::string> sources;
  for (const Match& m : pieces_.finditer(t2)) {
    if (m.has(1) && m.end(1) > m.start(1)) {
      std::vector<U32> ds;
      for (char32_t c : m.group(t2, 1)) {
        int v = uni::digit_value(c);
        ds.push_back(word(from_utf8(DIGIT_WORDS[v < 0 ? 0 : v]), sources));
      }
      out.push_back(py::join(ds, U" "));
    } else if (m.has(2) && !uni::strip(m.group(t2, 2), U"'-.").empty()) {
      out.push_back(word(uni::strip(m.group(t2, 2), U"'-."), sources));
    } else if (m.has(3) && !uni::strip(m.group(t2, 3)).empty()) {
      skipped.push_back(m.group(t2, 3));
    }
  }
  std::vector<U32> keep;
  for (auto& p : out)
    if (!p.empty()) keep.push_back(p);
  U32 ps = py::join(keep, U" ");
  if (ps.empty()) {
    skipped.push_back(U32(text));
    return std::nullopt;
  }
  std::sort(sources.begin(), sources.end());
  std::string src;
  for (size_t i = 0; i < sources.size(); ++i) src += (i ? "+" : "") + sources[i];
  used.emplace_back(U32(text), ps, src);
  return ps;
}

// =================================================================================================
// G2P

namespace {

MToken merge_tokens(const std::vector<MToken*>& toks, const OptU32& unk) {
  MToken m;
  std::set<double> stress;
  std::vector<U32> currency;
  for (auto* t : toks) {
    if (t->stress) stress.insert(*t->stress);
    if (t->currency) currency.push_back(*t->currency);
  }
  if (unk) {
    U32 ps;
    for (auto* t : toks) {
      if (t->prespace && !ps.empty() && !uni::is_space(ps.back()) && t->phonemes && !t->phonemes->empty())
        ps.push_back(U' ');
      ps += t->phonemes ? *t->phonemes : *unk;
    }
    m.phonemes = ps;
  }
  for (size_t i = 0; i + 1 < toks.size(); ++i) m.text += toks[i]->text + toks[i]->whitespace;
  m.text += toks.back()->text;
  // tag of the token with the most "capital weight" (first one on ties)
  int best = -1;
  for (auto* t : toks) {
    int w = 0;
    for (char32_t c : t->text) {
      U32 one(1, c);
      w += uni::lower(one) == one ? 1 : 2;
    }
    if (w > best) {
      best = w;
      m.tag = t->tag;
    }
  }
  m.whitespace = toks.back()->whitespace;
  m.is_head = toks[0]->is_head;
  if (stress.size() == 1) m.stress = *stress.begin();
  if (!currency.empty()) m.currency = *std::max_element(currency.begin(), currency.end());
  std::set<char> flags;
  for (auto* t : toks)
    for (char c : t->num_flags) flags.insert(c);
  m.num_flags = std::string(flags.begin(), flags.end());
  m.prespace = toks[0]->prespace;
  return m;
}

const char* const PUNCT_TAGS[] = {".", ",", "-LRB-", "-RRB-", "``", "\"\"", "''", ":", "$", "#", "NFP"};
bool is_punct_tag(const std::string& t) {
  for (const char* p : PUNCT_TAGS)
    if (t == p) return true;
  return false;
}

TokenContext token_context(const TokenContext& ctx, const OptU32& ps, const MToken& token) {
  TokenContext out;
  out.future_vowel = ctx.future_vowel;
  if (ps && !ps->empty()) {
    for (char32_t c : *ps) {
      bool v = VOWELS.find(c) != U32::npos, k = CONSONANTS.find(c) != U32::npos,
           p = NON_QUOTE_PUNCTS.find(c) != U32::npos;
      if (v || k || p) {
        out.future_vowel = p ? std::optional<bool>() : std::optional<bool>(v);
        break;
      }
    }
  }
  out.future_to = token.text == U"to" || token.text == U"To" ||
                  (token.text == U"TO" && (token.tag == "TO" || token.tag == "IN"));
  return out;
}

void resolve_tokens(std::vector<MToken>& tokens) {
  U32 text;
  for (size_t i = 0; i + 1 < tokens.size(); ++i) text += tokens[i].text + tokens[i].whitespace;
  text += tokens.back().text;
  bool prespace = py::contains(text, U' ') || py::contains(text, U'/');
  if (!prespace) {
    std::set<int> kinds;
    for (char32_t c : text) {
      if (SUBTOKEN_JUNKS.find(c) != U32::npos) continue;
      kinds.insert(uni::is_alpha(c) ? 0 : (is_digit_str(U32V(&c, 1)) ? 1 : 2));
    }
    prespace = kinds.size() > 1;
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    MToken& tk = tokens[i];
    if (!tk.phonemes) {
      if (i == tokens.size() - 1 && tk.text.size() == 1 && NON_QUOTE_PUNCTS.find(tk.text[0]) != U32::npos)
        tk.phonemes = tk.text;
      else if (py::all_in(tk.text, SUBTOKEN_JUNKS))
        tk.phonemes = U32();
    } else if (i > 0) {
      tk.prespace = prespace;
    }
  }
  if (prespace) return;
  std::vector<std::tuple<bool, int, int>> idx;
  for (size_t i = 0; i < tokens.size(); ++i)
    if (tokens[i].phonemes && !tokens[i].phonemes->empty())
      idx.emplace_back(py::contains(*tokens[i].phonemes, PRIMARY), stress_weight(tokens[i].phonemes), (int)i);
  if (idx.size() == 2 && tokens[std::get<2>(idx[0])].text.size() == 1) {
    int i = std::get<2>(idx[1]);
    tokens[i].phonemes = apply_stress(tokens[i].phonemes, -0.5);
    return;
  }
  int nprim = 0;
  for (auto& t : idx) nprim += std::get<0>(t);
  if (idx.size() < 2 || nprim <= ((int)idx.size() + 1) / 2) return;
  std::sort(idx.begin(), idx.end());
  idx.resize(idx.size() / 2);
  for (auto& t : idx) {
    int i = std::get<2>(t);
    tokens[i].phonemes = apply_stress(tokens[i].phonemes, -0.5);
  }
}

}  // namespace

Misaki::Misaki(const FeData& d, Fallback* fallback)
    : tok_(d),
      tag_(d),
      lex_(d),
      fallback_(fallback),
      subtok_(
          "^['‘’]+|\\p{Lu}(?=\\p{Lu}\\p{Ll})|(?:^-)?(?:\\d?[,.]?\\d)+|[-_]+|['‘’]{2,}|\\p{L}*?(?:['‘’]\\p{L})*?\\p{Ll}(?=\\p{Lu})|\\p{L}+(?:['‘’]\\p{L})*|[^-_\\p{L}'‘’\\d]|['‘’]+$",
          Regex::REGEX_MODULE) {}

U32 Misaki::operator()(U32V text_in, std::vector<U32>* unsaid) const {
  U32 text = uni::lstrip(text_in);  // preprocess(): see the note at the top
  std::vector<SpToken> sp = tok_(text);
  std::vector<std::string> tags = tag_(sp);
  std::vector<MToken> base(sp.size());
  for (size_t i = 0; i < sp.size(); ++i) {
    base[i].text = sp[i].text;
    base[i].tag = tags[i];
    base[i].whitespace = sp[i].spacy ? U32(U" ") : U32();
  }
  // fold_left: a no-op without link features (every token is a head)

  // retokenize -> words: a single token, or a list of tokens written without spaces between them
  struct Word {
    bool is_list = false;
    std::vector<MToken> toks;
  };
  std::vector<Word> words;
  OptU32 currency;
  for (size_t i = 0; i < base.size(); ++i) {
    const MToken& token = base[i];
    std::vector<MToken> tks;
    if (!token.alias && !token.phonemes) {
      for (const Match& m : subtok_.finditer(token.text)) {
        MToken t;
        t.text = m.group(token.text);
        t.tag = token.tag;
        t.num_flags = token.num_flags;
        t.stress = token.stress;
        tks.push_back(std::move(t));
      }
    } else {
      tks.push_back(token);
    }
    if (tks.empty()) continue;  // Python: IndexError (no subtoken matched)
    tks.back().whitespace = token.whitespace;
    for (size_t j = 0; j < tks.size(); ++j) {
      MToken& tk = tks[j];
      if (tk.alias || tk.phonemes) {
      } else if (tk.tag == "$" && (tk.text == U"$" || tk.text == U"£" || tk.text == U"€")) {
        currency = tk.text;
        tk.phonemes = U32();
      } else if (tk.tag == ":" && (tk.text == U"-" || tk.text == U"–")) {
        tk.phonemes = U32(U"—");
      } else if (is_punct_tag(tk.tag) && !std::all_of(tk.text.begin(), tk.text.end(), [](char32_t c) {
                   U32 l = uni::lower(U32(1, c));
                   // ord(c.lower()) needs a one-char lower(); multi-char lowers raise in Python
                   return l.size() == 1 && l[0] >= 97 && l[0] <= 122;
                 })) {
        if (tk.tag == "-LRB-") tk.phonemes = U32(U"(");
        else if (tk.tag == "-RRB-") tk.phonemes = U32(U")");
        else if (tk.tag == "``") tk.phonemes = U32(U"\u201c");
        else if (tk.tag == "\"\"" || tk.tag == "''") tk.phonemes = U32(U"\u201d");
        else {
          U32 p;
          for (char32_t c : tk.text)
            if (PUNCTS.find(c) != U32::npos) p.push_back(c);
          tk.phonemes = p;
        }
      } else if (currency) {
        if (tk.tag != "CD") currency.reset();
        else if (j + 1 == tks.size() && (i + 1 == base.size() || base[i + 1].tag != "CD")) tk.currency = currency;
      } else if (0 < j && j + 1 < tks.size() && tk.text == U"2") {
        U32 pair = U32(1, tks[j - 1].text.back()) + U32(1, tks[j + 1].text[0]);
        if (uni::is_alpha(U32V(pair))) tk.alias = U32(U"to");
      }
      if (tk.alias || tk.phonemes) {
        Word w;
        w.toks.push_back(tk);
        words.push_back(std::move(w));
      } else if (!words.empty() && words.back().is_list && words.back().toks.back().whitespace.empty()) {
        tk.is_head = false;
        words.back().toks.push_back(tk);
      } else {
        Word w;
        w.is_list = tk.whitespace.empty();
        w.toks.push_back(tk);
        words.push_back(std::move(w));
      }
    }
  }
  for (auto& w : words)
    if (w.is_list && w.toks.size() == 1) w.is_list = false;

  TokenContext ctx;
  for (size_t wi = words.size(); wi-- > 0;) {
    Word& W = words[wi];
    if (!W.is_list) {
      MToken& w = W.toks[0];
      if (!w.phonemes) w.phonemes = lex_(w, &ctx);
      if (!w.phonemes && fallback_) w.phonemes = (*fallback_)(w.text);
      ctx = token_context(ctx, w.phonemes, w);
      continue;
    }
    std::vector<MToken>& w = W.toks;
    size_t left = 0, right = w.size();
    bool should_fallback = false;
    while (left < right) {
      bool blocked = false;
      for (size_t k = left; k < right; ++k)
        if (w[k].alias || w[k].phonemes) { blocked = true; break; }
      OptU32 ps;
      MToken tk;
      if (!blocked) {
        std::vector<MToken*> span;
        for (size_t k = left; k < right; ++k) span.push_back(&w[k]);
        tk = merge_tokens(span, std::nullopt);
        ps = lex_(tk, &ctx);
      }
      if (ps) {
        w[left].phonemes = ps;
        for (size_t k = left + 1; k < right; ++k) w[k].phonemes = U32();
        ctx = token_context(ctx, ps, tk);
        right = left;
        left = 0;
      } else if (left + 1 < right) {
        ++left;
      } else {
        --right;
        MToken& t = w[right];
        if (!t.phonemes) {
          if (py::all_in(t.text, SUBTOKEN_JUNKS)) {
            t.phonemes = U32();
          } else if (fallback_) {
            should_fallback = true;
            break;
          }
        }
        left = 0;
      }
    }
    if (should_fallback) {
      std::vector<MToken*> all;
      for (auto& t : w) all.push_back(&t);
      MToken tk = merge_tokens(all, std::nullopt);
      w[0].phonemes = (*fallback_)(tk.text);
      for (size_t k = 1; k < w.size(); ++k) w[k].phonemes = U32();
    } else {
      resolve_tokens(w);
    }
  }
  U32 result;
  const OptU32 unk = U32();
  for (auto& W : words) {
    MToken t;
    if (W.is_list) {
      std::vector<MToken*> all;
      for (auto& x : W.toks) all.push_back(&x);
      t = merge_tokens(all, unk);
    } else {
      t = W.toks[0];
      if (!t.phonemes && unsaid) unsaid->push_back(t.text);
    }
    if (t.phonemes && !t.phonemes->empty())
      t.phonemes = py::replace(py::replace(*t.phonemes, U"ɾ", U"T"), U"ʔ", U"t");
    result += (t.phonemes ? *t.phonemes : *unk) + t.whitespace;
  }
  return result;
}

}  // namespace kt::fe
