// Tables derived from the Unicode Character Database via CPython (Unicode License v3; PSF).
// See THIRD_PARTY_NOTICES.md.
// See unicode.h. The final-sigma rule follows CPython's unicodeobject.c (handle_capital_sigma):
// U+03A3 lowers to U+03C2 when the nearest non-case-ignorable character before it is cased and the
// nearest one after it is not. CASED / CASE_IGN in the tables were probed from Python itself.
#include "unicode.h"

#include <algorithm>
#include <cstddef>

namespace bb::fe {
namespace {
struct FlagRange { uint32_t lo, hi, v; };
struct MapRow { uint32_t cp, off, len; };
struct Pair { uint32_t a, b; };
struct Triple { uint32_t a, b, c; };
#include "unicode_tables.inc"

template <class T, size_t N>
const T* find_range(const T (&tab)[N], uint32_t c) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (tab[mid].hi < c) lo = mid + 1;
    else hi = mid;
  }
  return (lo < N && tab[lo].lo <= c && c <= tab[lo].hi) ? &tab[lo] : nullptr;
}

uint32_t flags_of(char32_t c) {
  static uint32_t ascii[128];
  static bool init = [] {
    for (uint32_t i = 0; i < 128; ++i) {
      const FlagRange* r = find_range(kFlagRanges, i);
      ascii[i] = r ? r->v : 0;
    }
    return true;
  }();
  (void)init;
  if (c < 128) return ascii[c];
  const FlagRange* r = find_range(kFlagRanges, (uint32_t)c);
  return r ? r->v : 0;
}

template <size_t N>
const MapRow* find_map(const MapRow (&tab)[N], uint32_t c) {
  auto it = std::lower_bound(tab, tab + N, c, [](const MapRow& r, uint32_t v) { return r.cp < v; });
  return (it != tab + N && it->cp == c) ? it : nullptr;
}

template <size_t N>
const Pair* find_pair(const Pair (&tab)[N], uint32_t c) {
  auto it = std::lower_bound(tab, tab + N, c, [](const Pair& r, uint32_t v) { return r.a < v; });
  return (it != tab + N && it->a == c) ? it : nullptr;
}

template <size_t N>
void append_map(U32& out, const MapRow (&tab)[N], char32_t c) {
  if (const MapRow* m = find_map(tab, (uint32_t)c)) out.append(kPool + m->off, m->len);
  else out.push_back(c);
}

constexpr char32_t SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
constexpr int LCount = 19, VCount = 21, TCount = 28, NCount = VCount * TCount, SCount = LCount * NCount;

void canonical_order(U32& s) {
  // stable bubble of non-starters by combining class, as in unicodedata
  size_t n = s.size();
  for (size_t i = 0; i < n;) {
    if (uni::combining(s[i]) == 0) { ++i; continue; }
    size_t j = i;
    while (j < n && uni::combining(s[j]) != 0) ++j;
    std::stable_sort(s.begin() + i, s.begin() + j,
                     [](char32_t a, char32_t b) { return uni::combining(a) < uni::combining(b); });
    i = j;
  }
}

template <size_t N>
U32 decompose(U32V s, const MapRow (&tab)[N]) {
  U32 out;
  out.reserve(s.size());
  for (char32_t c : s) {
    if (c >= SBase && c < SBase + SCount) {
      int si = (int)(c - SBase);
      out.push_back(LBase + si / NCount);
      out.push_back(VBase + (si % NCount) / TCount);
      if (si % TCount) out.push_back(TBase + si % TCount);
    } else {
      append_map(out, tab, c);
    }
  }
  canonical_order(out);
  return out;
}

char32_t compose_pair(char32_t a, char32_t b) {
  if (a >= LBase && a < LBase + LCount && b >= VBase && b < VBase + VCount)
    return SBase + ((a - LBase) * VCount + (b - VBase)) * TCount;
  if (a >= SBase && a < SBase + SCount && (a - SBase) % TCount == 0 && b > TBase && b < TBase + TCount)
    return a + (b - TBase);
  const Triple* t = std::lower_bound(std::begin(kCompose), std::end(kCompose), std::make_pair(a, b),
                                     [](const Triple& r, std::pair<char32_t, char32_t> v) {
                                       return r.a != v.first ? r.a < v.first : r.b < v.second;
                                     });
  if (t != std::end(kCompose) && t->a == a && t->b == b) return t->c;
  return 0;
}

U32 compose(U32 s) {
  // canonical composition, as the reference algorithm of UAX #15 (and CPython's nfc_nfkc)
  if (s.empty()) return s;
  size_t starter = 0, out = 1;
  int last = uni::combining(s[0]) ? 256 : 0;
  for (size_t i = 1; i < s.size(); ++i) {
    char32_t c = s[i];
    int cc = uni::combining(c);
    char32_t comp = last == 256 ? 0 : compose_pair(s[starter], c);
    if (comp && (last < cc || last == 0)) {
      s[starter] = comp;
      continue;
    }
    if (cc == 0) starter = out;
    last = cc;
    s[out++] = c;
  }
  s.resize(out);
  return s;
}

bool cased(char32_t c) { return flags_of(c) & F_CASED; }
bool case_ign(char32_t c) { return flags_of(c) & F_CASE_IGN; }

bool final_sigma(U32V s, size_t i) {
  size_t j = i;
  while (j > 0 && case_ign(s[j - 1])) --j;
  if (j == 0 || !cased(s[j - 1])) return false;
  j = i + 1;
  while (j < s.size() && case_ign(s[j])) ++j;
  return j == s.size() || !cased(s[j]);
}
}  // namespace

U32 from_utf8(std::string_view s) {
  U32 out;
  out.reserve(s.size());
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  size_t n = s.size(), i = 0;
  while (i < n) {
    unsigned c = p[i];
    if (c < 0x80) { out.push_back(c); ++i; continue; }
    int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 0;
    if (len == 0 || c >= 0xF8 || i + len > n) { out.push_back(0xFFFD); ++i; continue; }
    char32_t cp = c & (0x3F >> (len - 1));
    bool ok = true;
    for (int k = 1; k < len; ++k) {
      if ((p[i + k] & 0xC0) != 0x80) { ok = false; break; }
      cp = (cp << 6) | (p[i + k] & 0x3F);
    }
    static const char32_t mins[5] = {0, 0, 0x80, 0x800, 0x10000};
    if (!ok || cp < mins[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
      out.push_back(0xFFFD); ++i; continue;
    }
    out.push_back(cp);
    i += len;
  }
  return out;
}

std::string to_utf8(U32V s) {
  std::string out;
  out.reserve(s.size());
  for (char32_t c : s) {
    if (c < 0x80) out.push_back((char)c);
    else if (c < 0x800) { out.push_back((char)(0xC0 | (c >> 6))); out.push_back((char)(0x80 | (c & 0x3F))); }
    else if (c < 0x10000) {
      out.push_back((char)(0xE0 | (c >> 12)));
      out.push_back((char)(0x80 | ((c >> 6) & 0x3F)));
      out.push_back((char)(0x80 | (c & 0x3F)));
    } else {
      out.push_back((char)(0xF0 | (c >> 18)));
      out.push_back((char)(0x80 | ((c >> 12) & 0x3F)));
      out.push_back((char)(0x80 | ((c >> 6) & 0x3F)));
      out.push_back((char)(0x80 | (c & 0x3F)));
    }
  }
  return out;
}

namespace uni {
bool is_alpha(char32_t c) { return flags_of(c) & F_ALPHA; }
bool is_digit(char32_t c) { return flags_of(c) & F_DIGIT; }
bool is_decimal(char32_t c) { return flags_of(c) & F_DECIMAL; }
bool is_numeric(char32_t c) { return flags_of(c) & F_NUMERIC; }
bool is_alnum(char32_t c) { return flags_of(c) & (F_ALPHA | F_DIGIT | F_DECIMAL | F_NUMERIC); }
bool is_space(char32_t c) { return flags_of(c) & F_SPACE; }
bool is_upper(char32_t c) { return flags_of(c) & F_UPPER; }
bool is_lower(char32_t c) { return flags_of(c) & F_LOWER; }
bool is_title(char32_t c) { return flags_of(c) & F_TITLE; }
bool is_printable(char32_t c) { return flags_of(c) & F_PRINTABLE; }
bool is_word(char32_t c) { return c == U'_' || is_alnum(c); }
bool p_Lu(char32_t c) { return flags_of(c) & F_P_LU; }
bool p_Ll(char32_t c) { return flags_of(c) & F_P_LL; }
bool p_L(char32_t c) { return flags_of(c) & F_P_L; }
bool rx_digit(char32_t c) { return flags_of(c) & F_RX_D; }
bool sre_cased(char32_t c) { return flags_of(c) & F_SRE_CASED; }
char32_t sre_lower(char32_t c) {
  if (c < 128) return (c >= 'A' && c <= 'Z') ? c + 32 : c;
  const Pair* p = find_pair(kSreLower, (uint32_t)c);
  return p ? p->b : c;
}
char32_t sre_upper(char32_t c) {
  if (c < 128) return (c >= 'a' && c <= 'z') ? c - 32 : c;
  const Pair* p = find_pair(kSreUpper, (uint32_t)c);
  return p ? p->b : c;
}
int combining(char32_t c) {
  if (c < 0x300) return 0;
  const FlagRange* r = find_range(kCccRanges, (uint32_t)c);
  return r ? (int)r->v : 0;
}
int digit_value(char32_t c) {
  if (c >= '0' && c <= '9') return (int)(c - '0');
  const Pair* p = find_pair(kNumeric, (uint32_t)c);
  return p ? (int)p->b : -1;
}

#define BB_ALL(pred)                         \
  if (s.empty()) return false;               \
  for (char32_t c : s) if (!pred(c)) return false; \
  return true;
bool is_alpha(U32V s) { BB_ALL(is_alpha) }
bool is_digit(U32V s) { BB_ALL(is_digit) }
bool is_decimal(U32V s) { BB_ALL(is_decimal) }
bool is_space(U32V s) { BB_ALL(is_space) }
bool is_alnum(U32V s) { BB_ALL(is_alnum) }
#undef BB_ALL

bool is_upper(U32V s) {
  bool any = false;
  for (char32_t c : s) {
    if (is_lower(c) || is_title(c)) return false;
    if (is_upper(c)) any = true;
  }
  return any;
}
bool is_lower(U32V s) {
  bool any = false;
  for (char32_t c : s) {
    if (is_upper(c) || is_title(c)) return false;
    if (is_lower(c)) any = true;
  }
  return any;
}

U32 lower(U32V s) {
  U32 out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    char32_t c = s[i];
    if (c < 128) out.push_back((c >= 'A' && c <= 'Z') ? c + 32 : c);
    else if (c == 0x3A3) out.push_back(final_sigma(s, i) ? 0x3C2 : 0x3C3);
    else append_map(out, kLower, c);
  }
  return out;
}
U32 upper(U32V s) {
  U32 out;
  out.reserve(s.size());
  for (char32_t c : s) {
    if (c < 128) out.push_back((c >= 'a' && c <= 'z') ? c - 32 : c);
    else append_map(out, kUpper, c);
  }
  return out;
}
U32 capitalize(U32V s) {
  if (s.empty()) return U32();
  U32 out;
  append_map(out, kTitle, s[0]);
  // CPython lowers the rest in the context of the whole string (final sigma looks back at s[0])
  for (size_t i = 1; i < s.size(); ++i) {
    char32_t c = s[i];
    if (c == 0x3A3) out.push_back(final_sigma(s, i) ? 0x3C2 : 0x3C3);
    else if (c < 128) out.push_back((c >= 'A' && c <= 'Z') ? c + 32 : c);
    else append_map(out, kLower, c);
  }
  return out;
}

U32 nfd(U32V s) { return decompose(s, kNfd); }
U32 nfkd(U32V s) { return decompose(s, kNfkd); }
U32 nfkc(U32V s) {
  bool ascii = true;
  for (char32_t c : s) if (c >= 0x80) { ascii = false; break; }
  if (ascii) return U32(s);
  return compose(decompose(s, kNfkd));
}

U32 strip(U32V s) {
  size_t a = 0, b = s.size();
  while (a < b && is_space(s[a])) ++a;
  while (b > a && is_space(s[b - 1])) --b;
  return U32(s.substr(a, b - a));
}
U32 strip(U32V s, U32V chars) {
  size_t a = 0, b = s.size();
  while (a < b && chars.find(s[a]) != U32V::npos) ++a;
  while (b > a && chars.find(s[b - 1]) != U32V::npos) --b;
  return U32(s.substr(a, b - a));
}
U32 lstrip(U32V s) {
  size_t a = 0;
  while (a < s.size() && is_space(s[a])) ++a;
  return U32(s.substr(a));
}
U32 rstrip(U32V s, U32V chars) {
  size_t b = s.size();
  while (b > 0 && chars.find(s[b - 1]) != U32V::npos) --b;
  return U32(s.substr(0, b));
}
}  // namespace uni
}  // namespace bb::fe
