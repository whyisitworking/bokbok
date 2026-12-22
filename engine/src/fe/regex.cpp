// Derived from CPython 3.11's re module (Lib/re/_parser.py, _compiler.py, _casefix.py; Modules/_sre),
// Copyright (c) 2001-2026 Python Software Foundation, PSF License v2. Changed: rewritten in C++.
// See THIRD_PARTY_NOTICES.md and licenses/PSF-Python-3.11.txt.
// Backtracking regex engine reproducing CPython 3.11 `re` (sre) semantics on code-point strings.
//
// Structure mirrors CPython: a parser that builds the same tree as re/_parser.py (including its
// prefix-factoring and branch-to-set rewrites), a compiler that emits sre-style opcodes following
// re/_compiler.py (including the IGNORECASE rules and the _casefix table), and an interpreter that is
// a port of sre_lib.h's SRE(match) with an explicit context stack (no native recursion), so the
// mark/backtracking behaviour (lastmark restore, MARK_PUSH/POP in repeats, zero-width repeat
// protection, must_advance for empty matches) is the same as CPython's.
//
// On top of that there are speed-ups that do not change results: a first-character predicate for
// the whole pattern (used to skip search positions), a literal-prefix scan, and a per-BRANCH
// dispatch table that only tries the alternatives whose first character can match.
#include "regex.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace kt::fe {

namespace {

constexpr uint32_t MAXREPEAT = 0xFFFFFFFFu;
constexpr uint64_t MAXWIDTH = ~uint64_t(0);
constexpr long NULLPTR = -2;  // "NULL" mark / last_ptr

// ---------------------------------------------------------------------------------------------
// Flags (internal, sre-like)
enum : int {
  F_I = 1,      // IGNORECASE
  F_S = 2,      // DOTALL
  F_M = 4,      // MULTILINE
  F_RX = 8,     // regex-module dialect
};

// ---------------------------------------------------------------------------------------------
// _casefix._EXTRA_CASES
struct Fix {
  char32_t k;
  char32_t v[2];
  int n;
};
const Fix kFixes[] = {
    {0x69, {0x131}, 1},           {0x73, {0x17f}, 1},           {0xb5, {0x3bc}, 1},
    {0x131, {0x69}, 1},           {0x17f, {0x73}, 1},           {0x345, {0x3b9, 0x1fbe}, 2},
    {0x390, {0x1fd3}, 1},         {0x3b0, {0x1fe3}, 1},         {0x3b2, {0x3d0}, 1},
    {0x3b5, {0x3f5}, 1},          {0x3b8, {0x3d1}, 1},          {0x3b9, {0x345, 0x1fbe}, 2},
    {0x3ba, {0x3f0}, 1},          {0x3bc, {0xb5}, 1},           {0x3c0, {0x3d6}, 1},
    {0x3c1, {0x3f1}, 1},          {0x3c2, {0x3c3}, 1},          {0x3c3, {0x3c2}, 1},
    {0x3c6, {0x3d5}, 1},          {0x3d0, {0x3b2}, 1},          {0x3d1, {0x3b8}, 1},
    {0x3d5, {0x3c6}, 1},          {0x3d6, {0x3c0}, 1},          {0x3f0, {0x3ba}, 1},
    {0x3f1, {0x3c1}, 1},          {0x3f5, {0x3b5}, 1},          {0x432, {0x1c80}, 1},
    {0x434, {0x1c81}, 1},         {0x43e, {0x1c82}, 1},         {0x441, {0x1c83}, 1},
    {0x442, {0x1c84, 0x1c85}, 2}, {0x44a, {0x1c86}, 1},         {0x463, {0x1c87}, 1},
    {0x1c80, {0x432}, 1},         {0x1c81, {0x434}, 1},         {0x1c82, {0x43e}, 1},
    {0x1c83, {0x441}, 1},         {0x1c84, {0x442, 0x1c85}, 2}, {0x1c85, {0x442, 0x1c84}, 2},
    {0x1c86, {0x44a}, 1},         {0x1c87, {0x463}, 1},         {0x1c88, {0xa64b}, 1},
    {0x1e61, {0x1e9b}, 1},        {0x1e9b, {0x1e61}, 1},        {0x1fbe, {0x345, 0x3b9}, 2},
    {0x1fd3, {0x390}, 1},         {0x1fe3, {0x3b0}, 1},         {0xa64b, {0x1c88}, 1},
    {0xfb05, {0xfb06}, 1},        {0xfb06, {0xfb05}, 1},
};
const Fix* find_fix(char32_t c) {
  for (const Fix& f : kFixes)
    if (f.k == c) return &f;
  return nullptr;
}

// ---------------------------------------------------------------------------------------------
// Parse tree (same shape as re._parser's SubPattern lists)
enum POp { P_LITERAL, P_NOT_LITERAL, P_ANY, P_IN, P_AT, P_BRANCH, P_SUBPATTERN, P_MAX_REPEAT,
           P_MIN_REPEAT, P_ASSERT, P_ASSERT_NOT, P_GROUPREF, P_GROUPREF_EXISTS };
enum SetK { S_NEGATE, S_LITERAL, S_RANGE, S_CATEGORY };
enum Cat { C_DIGIT, C_NOT_DIGIT, C_SPACE, C_NOT_SPACE, C_WORD, C_NOT_WORD, C_PL, C_NOT_PL, C_PLU,
           C_NOT_PLU, C_PLL, C_NOT_PLL, C_RXDIGIT, C_NOT_RXDIGIT };
enum AtK { AT_BEGINNING, AT_BEGINNING_LINE, AT_BEGINNING_STRING, AT_BOUNDARY, AT_NON_BOUNDARY,
           AT_END, AT_END_LINE, AT_END_STRING };

struct SetItem {
  SetK k;
  uint32_t a = 0, b = 0;
  bool operator==(const SetItem& o) const { return k == o.k && a == o.a && b == o.b; }
};

struct Node;
using Seq = std::vector<Node>;
struct Node {
  POp op;
  uint32_t v = 0;            // literal / AT code / group number / assert dir (1 = lookbehind)
  std::vector<SetItem> set;  // P_IN
  std::vector<Seq> subs;     // BRANCH alts; [body] for SUBPATTERN/REPEAT/ASSERT; [yes,no] for EXISTS
  int group = 0;             // SUBPATTERN group (0 = none)
  int addf = 0, delf = 0;    // SUBPATTERN flags
  uint32_t mn = 0, mx = 0;   // repeats
  bool hasno = false;        // GROUPREF_EXISTS
};

// tuple equality as Python compares (op, av): SubPattern objects compare by identity -> never equal
bool node_eq(const Node& a, const Node& b) {
  if (a.op != b.op) return false;
  switch (a.op) {
    case P_LITERAL: case P_NOT_LITERAL: case P_AT: case P_GROUPREF: return a.v == b.v;
    case P_ANY: return true;
    case P_IN: return a.set == b.set;
    default: return false;
  }
}

struct Width {
  uint64_t lo, hi;
};
uint64_t sat_add(uint64_t a, uint64_t b) { return a > MAXWIDTH - b ? MAXWIDTH : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  return a > MAXWIDTH / b ? MAXWIDTH : a * b;
}

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("regex: " + msg); }

bool is_ascii_digit(char32_t c) { return c >= '0' && c <= '9'; }
bool is_oct(char32_t c) { return c >= '0' && c <= '7'; }
bool is_hex(char32_t c) {
  return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}
bool is_ascii_letter(char32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
int hexval(char32_t c) {
  if (c <= '9') return c - '0';
  if (c >= 'a') return c - 'a' + 10;
  return c - 'A' + 10;
}

bool is_identifier(U32V s) {
  // close enough for group names: ASCII identifier rules plus any letters
  if (s.empty()) return false;
  for (size_t i = 0; i < s.size(); i++) {
    char32_t c = s[i];
    bool ok = c == '_' || uni::is_alpha(c) || (i > 0 && uni::is_decimal(c));
    if (!ok) return false;
  }
  return true;
}

class Parser {
 public:
  Parser(U32V p, int flags) : p_(p), flags_(flags) {
    gwidth_.push_back({0, 0});
    closed_.push_back(true);
  }
  U32V p_;
  size_t i_ = 0;
  int flags_;
  int groups_ = 1;  // state.groups (next group number)
  std::vector<Width> gwidth_;
  std::vector<bool> closed_;
  std::map<U32, int> names_;

  bool eof() const { return i_ >= p_.size(); }
  bool next_is(char32_t c) const { return i_ < p_.size() && p_[i_] == c; }
  bool match(char32_t c) {
    if (next_is(c)) { i_++; return true; }
    return false;
  }
  // a "token" in Python's tokenizer: '\\' + char forms one token
  bool next_tok_in_digits() const { return i_ < p_.size() && is_ascii_digit(p_[i_]); }

  Seq parse_top() {
    Seq s = parse_sub(0);
    if (!eof()) fail("unbalanced parenthesis");
    return s;
  }

  U32 getuntil(char32_t term) {
    U32 r;
    for (;;) {
      if (eof()) fail("missing terminator, unterminated name");
      char32_t c = p_[i_++];
      if (c == term) {
        if (r.empty()) fail("missing group name");
        break;
      }
      r += c;
    }
    return r;
  }

  Node mk(POp op, uint32_t v = 0) {
    Node n;
    n.op = op;
    n.v = v;
    return n;
  }
  Node mk_cat(Cat c) {
    Node n = mk(P_IN);
    n.set.push_back({S_CATEGORY, (uint32_t)c, 0});
    return n;
  }

  bool parse_prop(Cat& out, bool upper) {
    // \p{L} \p{Lu} \p{Ll} (regex dialect)
    if (!match('{')) fail("missing { after \\p");
    U32 name = getuntil('}');
    std::string n = to_utf8(name);
    Cat c;
    if (n == "L" || n == "Letter") c = C_PL;
    else if (n == "Lu" || n == "Uppercase_Letter") c = C_PLU;
    else if (n == "Ll" || n == "Lowercase_Letter") c = C_PLL;
    else fail("unsupported property \\p{" + n + "}");
    if (upper) c = (Cat)(c + 1);
    out = c;
    return true;
  }

  Cat digit_cat(bool neg) const {
    if (flags_ & F_RX) return neg ? C_NOT_RXDIGIT : C_RXDIGIT;
    return neg ? C_NOT_DIGIT : C_DIGIT;
  }

  // escape inside a class; returns either a LITERAL node or an IN node with one category
  Node class_escape(char32_t c) {
    switch (c) {
      case 'a': return mk(P_LITERAL, 7);
      case 'b': return mk(P_LITERAL, 8);
      case 'f': return mk(P_LITERAL, 12);
      case 'n': return mk(P_LITERAL, 10);
      case 'r': return mk(P_LITERAL, 13);
      case 't': return mk(P_LITERAL, 9);
      case 'v': return mk(P_LITERAL, 11);
      case '\\': return mk(P_LITERAL, '\\');
      case 'd': return mk_cat(digit_cat(false));
      case 'D': return mk_cat(digit_cat(true));
      case 's': return mk_cat(C_SPACE);
      case 'S': return mk_cat(C_NOT_SPACE);
      case 'w': return mk_cat(C_WORD);
      case 'W': return mk_cat(C_NOT_WORD);
      default: break;
    }
    if ((flags_ & F_RX) && (c == 'p' || c == 'P')) {
      Cat cat;
      parse_prop(cat, c == 'P');
      return mk_cat(cat);
    }
    if (c == 'x' || c == 'u' || c == 'U') return mk(P_LITERAL, hex_escape(c));
    if (c == 'N') fail("\\N{...} escapes are not supported");
    if (is_oct(c)) {
      uint32_t v = c - '0';
      for (int k = 0; k < 2 && i_ < p_.size() && is_oct(p_[i_]); k++) v = v * 8 + (p_[i_++] - '0');
      if (v > 0377) fail("octal escape value outside of range 0-0o377");
      return mk(P_LITERAL, v);
    }
    if (is_ascii_digit(c)) fail("bad escape");
    if (is_ascii_letter(c)) fail("bad escape");
    return mk(P_LITERAL, c);
  }

  uint32_t hex_escape(char32_t c) {
    int n = c == 'x' ? 2 : c == 'u' ? 4 : 8;
    uint32_t v = 0;
    int k = 0;
    for (; k < n && i_ < p_.size() && is_hex(p_[i_]); k++) v = v * 16 + hexval(p_[i_++]);
    if (k != n) fail("incomplete escape");
    if (v > 0x10FFFF) fail("bad escape");
    return v;
  }

  Node escape(char32_t c) {
    switch (c) {
      case 'A': return mk(P_AT, AT_BEGINNING_STRING);
      case 'b': return mk(P_AT, AT_BOUNDARY);
      case 'B': return mk(P_AT, AT_NON_BOUNDARY);
      case 'Z': return mk(P_AT, AT_END_STRING);
      case 'd': return mk_cat(digit_cat(false));
      case 'D': return mk_cat(digit_cat(true));
      case 's': return mk_cat(C_SPACE);
      case 'S': return mk_cat(C_NOT_SPACE);
      case 'w': return mk_cat(C_WORD);
      case 'W': return mk_cat(C_NOT_WORD);
      case 'a': return mk(P_LITERAL, 7);
      case 'f': return mk(P_LITERAL, 12);
      case 'n': return mk(P_LITERAL, 10);
      case 'r': return mk(P_LITERAL, 13);
      case 't': return mk(P_LITERAL, 9);
      case 'v': return mk(P_LITERAL, 11);
      case '\\': return mk(P_LITERAL, '\\');
      default: break;
    }
    if ((flags_ & F_RX) && (c == 'p' || c == 'P')) {
      Cat cat;
      parse_prop(cat, c == 'P');
      return mk_cat(cat);
    }
    if (c == 'x' || c == 'u' || c == 'U') return mk(P_LITERAL, hex_escape(c));
    if (c == 'N') fail("\\N{...} escapes are not supported");
    if (c == '0') {
      uint32_t v = 0;
      for (int k = 0; k < 2 && i_ < p_.size() && is_oct(p_[i_]); k++) v = v * 8 + (p_[i_++] - '0');
      return mk(P_LITERAL, v);
    }
    if (is_ascii_digit(c)) {
      U32 esc(1, c);
      if (next_tok_in_digits()) {
        esc += p_[i_++];
        if (is_oct(esc[0]) && is_oct(esc[1]) && i_ < p_.size() && is_oct(p_[i_])) {
          esc += p_[i_++];
          uint32_t v = (esc[0] - '0') * 64 + (esc[1] - '0') * 8 + (esc[2] - '0');
          if (v > 0377) fail("octal escape value outside of range 0-0o377");
          return mk(P_LITERAL, v);
        }
      }
      int g = 0;
      for (char32_t d : esc) g = g * 10 + (d - '0');
      if (g < groups_) {
        if (!closed_[g]) fail("cannot refer to an open group");
        return mk(P_GROUPREF, g);
      }
      fail("invalid group reference " + std::to_string(g));
    }
    if (is_ascii_letter(c)) fail(std::string("bad escape \\") + (char)c);
    return mk(P_LITERAL, c);
  }

  static std::vector<SetItem> uniq(const std::vector<SetItem>& v) {
    std::vector<SetItem> out;
    for (const SetItem& s : v)
      if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
    return out;
  }

  Seq parse_sub(int nested) {
    std::vector<Seq> items;
    for (;;) {
      items.push_back(parse(nested + 1, nested == 0 && items.empty()));
      if (!match('|')) break;
    }
    if (items.size() == 1) return std::move(items[0]);
    Seq sub;
    // common prefix
    for (;;) {
      const Node* prefix = nullptr;
      bool all = true;
      for (Seq& it : items) {
        if (it.empty()) { all = false; break; }
        if (!prefix) prefix = &it[0];
        else if (!node_eq(it[0], *prefix)) { all = false; break; }
      }
      if (!all) break;
      sub.push_back(items[0][0]);
      for (Seq& it : items) it.erase(it.begin());
    }
    // branch -> character set
    std::vector<SetItem> set;
    bool allset = true;
    for (Seq& it : items) {
      if (it.size() != 1) { allset = false; break; }
      const Node& n = it[0];
      if (n.op == P_LITERAL) set.push_back({S_LITERAL, n.v, 0});
      else if (n.op == P_IN && n.set[0].k != S_NEGATE) set.insert(set.end(), n.set.begin(), n.set.end());
      else { allset = false; break; }
    }
    if (allset) {
      Node n = mk(P_IN);
      n.set = uniq(set);
      sub.push_back(std::move(n));
      return sub;
    }
    Node b = mk(P_BRANCH);
    b.subs = std::move(items);
    sub.push_back(std::move(b));
    return sub;
  }

  void parse_flags(char32_t c, int& add, int& del, bool& global) {
    auto flagbit = [&](char32_t ch) -> int {
      switch (ch) {
        case 'i': return F_I;
        case 's': return F_S;
        case 'm': return F_M;
        case 'u': return 0;
        case 'x': fail("verbose flag (?x) is not supported");
        case 'a': fail("ASCII flag (?a) is not supported");
        case 'L': fail("bad inline flags: cannot use 'L' flag with a str pattern");
        case 't': fail("template flag is not supported");
        default: return -1;
      }
    };
    add = del = 0;
    global = false;
    if (c != '-') {
      for (;;) {
        int f = flagbit(c);
        add |= f;
        if (eof()) fail("missing -, : or )");
        c = p_[i_++];
        if (c == ')' || c == '-' || c == ':') break;
        if (flagbit(c) < 0) fail("unknown flag");
      }
    }
    if (c == ')') { global = true; return; }
    if (c == '-') {
      if (eof()) fail("missing flag");
      c = p_[i_++];
      if (flagbit(c) < 0) fail("unknown flag");
      for (;;) {
        if (c == 'u') fail("bad inline flags: cannot turn off flags 'a', 'u' and 'L'");
        del |= flagbit(c);
        if (eof()) fail("missing :");
        c = p_[i_++];
        if (c == ':') break;
        if (flagbit(c) < 0) fail("unknown flag");
      }
    }
    if (add & del) fail("bad inline flags: flag turned on and off");
  }

  Seq parse(int nested, bool first) {
    Seq sp;
    while (!eof()) {
      char32_t th = p_[i_];
      if (th == '|' || th == ')') break;
      i_++;
      if (th == '\\') {
        if (eof()) fail("bad escape (end of pattern)");
        char32_t c = p_[i_++];
        sp.push_back(escape(c));
      } else if (th == '[') {
        std::vector<SetItem> set;
        bool negate = match('^');
        for (;;) {
          if (eof()) fail("unterminated character set");
          char32_t t = p_[i_++];
          Node code1;
          if (t == ']' && !set.empty()) break;  // a leading ']' is a literal, as in Python
          if (t == '\\') {
            if (eof()) fail("unterminated character set");
            code1 = class_escape(p_[i_++]);
          } else {
            code1 = mk(P_LITERAL, t);
          }
          if (match('-')) {
            if (eof()) fail("unterminated character set");
            char32_t that = p_[i_++];
            if (that == ']') {
              if (code1.op == P_IN) set.push_back(code1.set[0]);
              else set.push_back({S_LITERAL, code1.v, 0});
              set.push_back({S_LITERAL, '-', 0});
              break;
            }
            Node code2;
            if (that == '\\') {
              if (eof()) fail("unterminated character set");
              code2 = class_escape(p_[i_++]);
            } else {
              code2 = mk(P_LITERAL, that);
            }
            if (code1.op != P_LITERAL || code2.op != P_LITERAL) fail("bad character range");
            if (code2.v < code1.v) fail("bad character range");
            set.push_back({S_RANGE, code1.v, code2.v});
          } else {
            if (code1.op == P_IN) set.push_back(code1.set[0]);
            else set.push_back({S_LITERAL, code1.v, 0});
          }
        }
        set = uniq(set);
        if (set.size() == 1 && set[0].k == S_LITERAL) {
          sp.push_back(mk(negate ? P_NOT_LITERAL : P_LITERAL, set[0].a));
        } else {
          if (negate) set.insert(set.begin(), SetItem{S_NEGATE, 0, 0});
          Node n = mk(P_IN);
          n.set = std::move(set);
          sp.push_back(std::move(n));
        }
      } else if (th == '*' || th == '+' || th == '?' || th == '{') {
        size_t here = i_;
        uint32_t mn = 0, mx = MAXREPEAT;
        if (th == '?') { mn = 0; mx = 1; }
        else if (th == '*') { mn = 0; mx = MAXREPEAT; }
        else if (th == '+') { mn = 1; mx = MAXREPEAT; }
        else {
          if (next_is('}')) {
            sp.push_back(mk(P_LITERAL, '{'));
            continue;
          }
          U32 lo, hi;
          while (next_tok_in_digits()) lo += p_[i_++];
          if (match(',')) {
            while (next_tok_in_digits()) hi += p_[i_++];
          } else {
            hi = lo;
          }
          if (!match('}')) {
            sp.push_back(mk(P_LITERAL, '{'));
            i_ = here;
            continue;
          }
          auto num = [](const U32& s) -> uint64_t {
            uint64_t v = 0;
            for (char32_t d : s) {
              v = v * 10 + (d - '0');
              if (v >= MAXREPEAT) fail("the repetition number is too large");
            }
            return v;
          };
          if (!lo.empty()) mn = (uint32_t)num(lo);
          if (!hi.empty()) {
            mx = (uint32_t)num(hi);
            if (mx < mn) fail("min repeat greater than max repeat");
          }
        }
        if (sp.empty() || sp.back().op == P_AT) fail("nothing to repeat");
        if (sp.back().op == P_MAX_REPEAT || sp.back().op == P_MIN_REPEAT) fail("multiple repeat");
        Seq item;
        Node& last = sp.back();
        if (last.op == P_SUBPATTERN && last.group == 0 && !last.addf && !last.delf)
          item = std::move(last.subs[0]);
        else
          item.push_back(std::move(last));
        Node r;
        if (match('?')) r = mk(P_MIN_REPEAT);
        else if (next_is('+')) fail("possessive quantifiers are not supported");
        else r = mk(P_MAX_REPEAT);
        r.mn = mn;
        r.mx = mx;
        r.subs.push_back(std::move(item));
        sp.back() = std::move(r);
      } else if (th == '.') {
        sp.push_back(mk(P_ANY));
      } else if (th == '(') {
        bool capture = true;
        U32 name;
        bool named = false;
        int addf = 0, delf = 0;
        if (match('?')) {
          if (eof()) fail("unexpected end of pattern");
          char32_t c = p_[i_++];
          if (c == 'P') {
            if (match('<')) {
              name = getuntil('>');
              if (!is_identifier(name)) fail("bad character in group name");
              named = true;
            } else if (match('=')) {
              U32 nm = getuntil(')');
              auto it = names_.find(nm);
              if (it == names_.end()) fail("unknown group name");
              if (!closed_[it->second]) fail("cannot refer to an open group");
              sp.push_back(mk(P_GROUPREF, it->second));
              continue;
            } else {
              fail("unknown extension ?P");
            }
          } else if (c == ':') {
            capture = false;
          } else if (c == '#') {
            for (;;) {
              if (eof()) fail("missing ), unterminated comment");
              if (p_[i_++] == ')') break;
            }
            continue;
          } else if (c == '=' || c == '!' || c == '<') {
            uint32_t dir = 0;
            if (c == '<') {
              if (eof()) fail("unexpected end of pattern");
              c = p_[i_++];
              if (c != '=' && c != '!') fail("unknown extension ?<");
              dir = 1;
            }
            Seq p = parse_sub(nested + 1);
            if (!match(')')) fail("missing ), unterminated subpattern");
            Node n = mk(c == '=' ? P_ASSERT : P_ASSERT_NOT, dir);
            n.subs.push_back(std::move(p));
            sp.push_back(std::move(n));
            continue;
          } else if (c == '(') {
            U32 cn = getuntil(')');
            int cg;
            if (is_identifier(cn)) {
              auto it = names_.find(cn);
              if (it == names_.end()) fail("unknown group name");
              cg = it->second;
            } else {
              cg = 0;
              for (char32_t d : cn) {
                if (!is_ascii_digit(d)) fail("bad character in group name");
                cg = cg * 10 + (d - '0');
                if (cg > 1000000) fail("invalid group reference");
              }
              if (!cg) fail("bad group number");
            }
            Seq yes = parse(nested + 1, false);
            Seq no;
            bool hasno = false;
            if (match('|')) {
              no = parse(nested + 1, false);
              hasno = true;
              if (next_is('|')) fail("conditional backref with more than two branches");
            }
            if (!match(')')) fail("missing ), unterminated subpattern");
            if (cg >= groups_) fail("invalid group reference");  // Python errors at compile time
            Node n = mk(P_GROUPREF_EXISTS, cg);
            n.subs.push_back(std::move(yes));
            n.subs.push_back(std::move(no));
            n.hasno = hasno;
            sp.push_back(std::move(n));
            continue;
          } else if (c == '>') {
            fail("atomic groups are not supported");
          } else if (c == 'i' || c == 'L' || c == 'm' || c == 's' || c == 'x' || c == 'a' ||
                     c == 't' || c == 'u' || c == '-') {
            bool global;
            parse_flags(c, addf, delf, global);
            if (global) {
              if (!first || !sp.empty()) fail("global flags not at the start of the expression");
              flags_ |= addf;
              continue;
            }
            capture = false;
          } else {
            fail("unknown extension ?" + to_utf8(U32(1, c)));
          }
        }
        int group = 0;
        if (capture) {
          group = groups_++;
          if (named) {
            if (names_.count(name)) fail("redefinition of group name");
            names_[name] = group;
          }
          closed_.push_back(false);
          gwidth_.push_back({0, 0});
        }
        Seq p = parse_sub(nested + 1);
        if (!match(')')) fail("missing ), unterminated subpattern");
        if (group) {
          closed_[group] = true;
          gwidth_[group] = getwidth(p);
        }
        Node n = mk(P_SUBPATTERN);
        n.group = group;
        n.addf = addf;
        n.delf = delf;
        n.subs.push_back(std::move(p));
        sp.push_back(std::move(n));
      } else if (th == '^') {
        sp.push_back(mk(P_AT, AT_BEGINNING));
      } else if (th == '$') {
        sp.push_back(mk(P_AT, AT_END));
      } else {
        sp.push_back(mk(P_LITERAL, th));
      }
    }
    // unpack non-capturing groups
    Seq out;
    out.reserve(sp.size());
    for (Node& n : sp) {
      if (n.op == P_SUBPATTERN && n.group == 0 && !n.addf && !n.delf) {
        for (Node& m : n.subs[0]) out.push_back(std::move(m));
      } else {
        out.push_back(std::move(n));
      }
    }
    return out;
  }

  Width getwidth(const Seq& s) const {
    uint64_t lo = 0, hi = 0;
    for (const Node& n : s) {
      switch (n.op) {
        case P_BRANCH: {
          uint64_t i = MAXWIDTH, j = 0;
          for (const Seq& a : n.subs) {
            Width w = getwidth(a);
            i = std::min(i, w.lo);
            j = std::max(j, w.hi);
          }
          lo = sat_add(lo, i);
          hi = sat_add(hi, j);
          break;
        }
        case P_SUBPATTERN: {
          Width w = getwidth(n.subs[0]);
          lo = sat_add(lo, w.lo);
          hi = sat_add(hi, w.hi);
          break;
        }
        case P_MAX_REPEAT: case P_MIN_REPEAT: {
          Width w = getwidth(n.subs[0]);
          lo = sat_add(lo, sat_mul(w.lo, n.mn));
          if (n.mx == MAXREPEAT && w.hi) hi = MAXWIDTH;
          else hi = sat_add(hi, sat_mul(w.hi, n.mx));
          break;
        }
        case P_LITERAL: case P_NOT_LITERAL: case P_ANY: case P_IN:
          lo = sat_add(lo, 1);
          hi = sat_add(hi, 1);
          break;
        case P_GROUPREF: {
          Width w = gwidth_[n.v];
          lo = sat_add(lo, w.lo);
          hi = sat_add(hi, w.hi);
          break;
        }
        case P_GROUPREF_EXISTS: {
          Width w = getwidth(n.subs[0]);
          uint64_t i = w.lo, j = w.hi;
          if (n.hasno) {
            Width w2 = getwidth(n.subs[1]);
            i = std::min(i, w2.lo);
            j = std::max(j, w2.hi);
          } else {
            i = 0;
          }
          lo = sat_add(lo, i);
          hi = sat_add(hi, j);
          break;
        }
        default: break;
      }
    }
    return {lo, hi};
  }
};

// ---------------------------------------------------------------------------------------------
// Opcodes
enum Op : uint32_t {
  OP_FAILURE = 0, OP_SUCCESS, OP_ANY, OP_ANY_ALL, OP_ASSERT, OP_ASSERT_NOT, OP_AT, OP_BRANCH,
  OP_GROUPREF, OP_GROUPREF_EXISTS, OP_IN, OP_JUMP, OP_LITERAL, OP_MARK, OP_MAX_UNTIL,
  OP_MIN_UNTIL, OP_NOT_LITERAL, OP_REPEAT, OP_REPEAT_ONE, OP_MIN_REPEAT_ONE,
  OP_GROUPREF_UNI_IGNORE, OP_IN_UNI_IGNORE, OP_LITERAL_UNI_IGNORE, OP_NOT_LITERAL_UNI_IGNORE,
};

using Ranges = std::vector<std::pair<char32_t, char32_t>>;

void merge_ranges(Ranges& r) {
  std::sort(r.begin(), r.end());
  Ranges out;
  for (auto& x : r) {
    if (!out.empty() && (uint64_t)x.first <= (uint64_t)out.back().second + 1)
      out.back().second = std::max(out.back().second, x.second);
    else
      out.push_back(x);
  }
  r.swap(out);
}

bool in_ranges(const Ranges& r, char32_t c) {
  // binary search over sorted, merged ranges
  size_t lo = 0, hi = r.size();
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (r[mid].second < c) lo = mid + 1;
    else hi = mid;
  }
  return lo < r.size() && r[lo].first <= c;
}

bool cat_test(int cat, char32_t c) {
  switch (cat) {
    case C_DIGIT: return uni::is_decimal(c);
    case C_NOT_DIGIT: return !uni::is_decimal(c);
    case C_SPACE: return uni::is_space(c);
    case C_NOT_SPACE: return !uni::is_space(c);
    case C_WORD: return uni::is_word(c);
    case C_NOT_WORD: return !uni::is_word(c);
    case C_PL: return uni::p_L(c);
    case C_NOT_PL: return !uni::p_L(c);
    case C_PLU: return uni::p_Lu(c);
    case C_NOT_PLU: return !uni::p_Lu(c);
    case C_PLL: return uni::p_Ll(c);
    case C_NOT_PLL: return !uni::p_Ll(c);
    case C_RXDIGIT: return uni::rx_digit(c);
    case C_NOT_RXDIGIT: return !uni::rx_digit(c);
  }
  return false;
}

struct CharSet {
  bool negate = false;
  Ranges ranges;
  Ranges uni_ranges;  // RANGE_UNI_IGNORE: ch (already lowered) or upper(ch) in range
  uint32_t cats = 0;
  uint64_t ascii[2] = {0, 0};

  bool slow(char32_t c) const {
    bool ok = in_ranges(ranges, c);
    if (!ok && cats) {
      for (int k = 0; k < 14 && !ok; k++)
        if ((cats >> k) & 1) ok = cat_test(k, c);
    }
    if (!ok) {
      for (auto& r : uni_ranges) {
        if (r.first <= c && c <= r.second) { ok = true; break; }
        char32_t u = uni::sre_upper(c);
        if (r.first <= u && u <= r.second) { ok = true; break; }
      }
    }
    return ok != negate;
  }
  void finish() {
    merge_ranges(ranges);
    for (char32_t c = 0; c < 128; c++)
      if (slow(c)) ascii[c >> 6] |= uint64_t(1) << (c & 63);
  }
  bool test(char32_t c) const {
    if (c < 128) return (ascii[c >> 6] >> (c & 63)) & 1;
    return slow(c);
  }
  bool pure_ranges() const { return !negate && !cats && uni_ranges.empty(); }
};

// first-character predicate
struct Pred {
  bool all = false;
  Ranges ranges;
  std::vector<std::pair<uint32_t, uint32_t>> ops;  // unit op + arg, tested directly
  bool simple() const { return !all && ops.empty(); }
};

struct BranchTable {
  std::vector<uint32_t> alt_pc;  // code index of each alternative's <skip> slot
  std::vector<uint8_t> complex;  // per alternative: needs runtime predicate test
  std::vector<Pred> preds;
  std::vector<char32_t> bounds;  // segment start points (bounds[0] == 0)
  std::vector<uint32_t> seg_off; // size bounds.size()+1
  std::vector<uint32_t> flat;
  std::vector<uint32_t> end_list;
};

}  // namespace

struct Regex::Prog {
  std::vector<uint32_t> code;
  std::vector<CharSet> sets;
  std::vector<BranchTable> branches;
  int ngroups = 0;
  int flags = 0;
  std::map<U32, int> groupindex;
  Pred first;
  bool first_nullable = true;
  U32 prefix;
  uint64_t minwidth = 0;
  bool anchored = false;  // starts with AT_BEGINNING / AT_BEGINNING_STRING

  bool unit_test(uint32_t op, uint32_t arg, char32_t c) const {
    switch (op) {
      case OP_ANY: return c != '\n';
      case OP_ANY_ALL: return true;
      case OP_IN: return sets[arg].test(c);
      case OP_IN_UNI_IGNORE: return sets[arg].test(uni::sre_lower(c));
      case OP_LITERAL: return c == arg;
      case OP_NOT_LITERAL: return c != arg;
      case OP_LITERAL_UNI_IGNORE: return uni::sre_lower(c) == arg;
      case OP_NOT_LITERAL_UNI_IGNORE: return uni::sre_lower(c) != arg;
    }
    return true;
  }
  bool pred_test(const Pred& p, char32_t c) const {
    if (p.all) return true;
    if (!p.ranges.empty() && in_ranges(p.ranges, c)) return true;
    for (auto& o : p.ops)
      if (unit_test(o.first, o.second, c)) return true;
    return false;
  }
};

namespace {

using Prog = Regex::Prog;

// ---------------------------------------------------------------------------------------------
// Compiler (re/_compiler.py)
class Compiler {
 public:
  explicit Compiler(Prog& P) : P_(P) {}
  Prog& P_;
  std::vector<uint32_t>& code() { return P_.code; }
  std::vector<uint32_t> branch_pcs;  // code index of each BRANCH op

  void emit(uint32_t x) { P_.code.push_back(x); }

  // _optimize_charset + choice of IN / IN_UNI_IGNORE
  void compile_set(const std::vector<SetItem>& items, int flags, bool& uni_ignore, uint32_t& idx) {
    CharSet cs;
    bool ignore = flags & F_I;
    bool hascased = false;
    for (const SetItem& it : items) {
      switch (it.k) {
        case S_NEGATE: cs.negate = !cs.negate; break;
        case S_CATEGORY: cs.cats |= 1u << it.a; break;
        case S_LITERAL:
          if (ignore) {
            char32_t lo = uni::sre_lower(it.a);
            if (lo < 0x10000) {
              cs.ranges.push_back({lo, lo});
              if (const Fix* f = find_fix(lo))
                for (int k = 0; k < f->n; k++) cs.ranges.push_back({f->v[k], f->v[k]});
              if (!hascased && uni::sre_cased(it.a)) hascased = true;
            } else {
              cs.ranges.push_back({it.a, it.a});  // non-BMP literal kept as is
              hascased = true;
            }
          } else {
            cs.ranges.push_back({it.a, it.a});
          }
          break;
        case S_RANGE:
          if (ignore) {
            bool bmp = true;
            Ranges add;
            for (uint32_t c = it.a; c <= it.b; c++) {
              char32_t lo = uni::sre_lower(c);
              if (lo >= 0x10000) { bmp = false; break; }
              add.push_back({lo, lo});
              if (const Fix* f = find_fix(lo))
                for (int k = 0; k < f->n; k++) add.push_back({f->v[k], f->v[k]});
            }
            merge_ranges(add);
            cs.ranges.insert(cs.ranges.end(), add.begin(), add.end());
            if (bmp) {
              if (!hascased)
                for (uint32_t c = it.a; c <= it.b; c++)
                  if (uni::sre_cased(c)) { hascased = true; break; }
            } else {
              hascased = true;
              cs.uni_ranges.push_back({(char32_t)it.a, (char32_t)it.b});
            }
          } else {
            cs.ranges.push_back({(char32_t)it.a, (char32_t)it.b});
          }
          break;
      }
    }
    cs.finish();
    uni_ignore = ignore && hascased;
    idx = (uint32_t)P_.sets.size();
    P_.sets.push_back(std::move(cs));
  }

  static bool simple(const Seq& p) {
    if (p.size() != 1) return false;
    const Node& n = p[0];
    if (n.op == P_SUBPATTERN) return n.group == 0 && simple(n.subs[0]);
    return n.op == P_LITERAL || n.op == P_NOT_LITERAL || n.op == P_ANY || n.op == P_IN;
  }

  void compile(const Seq& seq, int flags) {
    for (const Node& n : seq) {
      switch (n.op) {
        case P_LITERAL: case P_NOT_LITERAL: {
          bool lit = n.op == P_LITERAL;
          if (!(flags & F_I) || !uni::sre_cased(n.v)) {
            emit(lit ? OP_LITERAL : OP_NOT_LITERAL);
            emit(n.v);
          } else {
            char32_t lo = uni::sre_lower(n.v);
            const Fix* f = find_fix(lo);
            if (!f) {
              emit(lit ? OP_LITERAL_UNI_IGNORE : OP_NOT_LITERAL_UNI_IGNORE);
              emit(lo);
            } else {
              CharSet cs;
              cs.negate = !lit;
              cs.ranges.push_back({lo, lo});
              for (int k = 0; k < f->n; k++) cs.ranges.push_back({f->v[k], f->v[k]});
              cs.finish();
              emit(OP_IN_UNI_IGNORE);
              emit((uint32_t)P_.sets.size());
              P_.sets.push_back(std::move(cs));
            }
          }
          break;
        }
        case P_IN: {
          bool ui;
          uint32_t idx;
          compile_set(n.set, flags, ui, idx);
          emit(ui ? OP_IN_UNI_IGNORE : OP_IN);
          emit(idx);
          break;
        }
        case P_ANY:
          emit((flags & F_S) ? OP_ANY_ALL : OP_ANY);
          break;
        case P_MAX_REPEAT: case P_MIN_REPEAT: {
          bool greedy = n.op == P_MAX_REPEAT;
          if (simple(n.subs[0])) {
            emit(greedy ? OP_REPEAT_ONE : OP_MIN_REPEAT_ONE);
            size_t skip = code().size();
            emit(0);
            emit(n.mn);
            emit(n.mx);
            compile(n.subs[0], flags);
            emit(OP_SUCCESS);
            code()[skip] = (uint32_t)(code().size() - skip);
          } else {
            emit(OP_REPEAT);
            size_t skip = code().size();
            emit(0);
            emit(n.mn);
            emit(n.mx);
            compile(n.subs[0], flags);
            code()[skip] = (uint32_t)(code().size() - skip);
            emit(greedy ? OP_MAX_UNTIL : OP_MIN_UNTIL);
          }
          break;
        }
        case P_SUBPATTERN: {
          if (n.group) {
            emit(OP_MARK);
            emit((n.group - 1) * 2);
          }
          compile(n.subs[0], (flags | n.addf) & ~n.delf);
          if (n.group) {
            emit(OP_MARK);
            emit((n.group - 1) * 2 + 1);
          }
          break;
        }
        case P_ASSERT: case P_ASSERT_NOT: {
          emit(n.op == P_ASSERT ? OP_ASSERT : OP_ASSERT_NOT);
          size_t skip = code().size();
          emit(0);
          if (n.v == 0) {
            emit(0);
          } else {
            Width w = parser->getwidth(n.subs[0]);
            if (w.lo > 0xFFFFFFFFull) fail("looks too much behind");
            if (w.lo != w.hi) fail("look-behind requires fixed-width pattern");
            emit((uint32_t)w.lo);
          }
          compile(n.subs[0], flags);
          emit(OP_SUCCESS);
          code()[skip] = (uint32_t)(code().size() - skip);
          break;
        }
        case P_AT: {
          emit(OP_AT);
          uint32_t a = n.v;
          if (flags & F_M) {
            if (a == AT_BEGINNING) a = AT_BEGINNING_LINE;
            else if (a == AT_END) a = AT_END_LINE;
          }
          emit(a);
          break;
        }
        case P_BRANCH: {
          size_t bpc = code().size();
          emit(OP_BRANCH);
          emit(0);  // branch table index, filled later
          branch_pcs.push_back((uint32_t)bpc);
          std::vector<size_t> tails;
          for (const Seq& alt : n.subs) {
            size_t skip = code().size();
            emit(0);
            compile(alt, flags);
            emit(OP_JUMP);
            tails.push_back(code().size());
            emit(0);
            code()[skip] = (uint32_t)(code().size() - skip);
          }
          emit(OP_FAILURE);
          for (size_t t : tails) code()[t] = (uint32_t)(code().size() - t);
          break;
        }
        case P_GROUPREF:
          emit((flags & F_I) ? OP_GROUPREF_UNI_IGNORE : OP_GROUPREF);
          emit(n.v - 1);
          break;
        case P_GROUPREF_EXISTS: {
          emit(OP_GROUPREF_EXISTS);
          emit(n.v - 1);
          size_t skipyes = code().size();
          emit(0);
          compile(n.subs[0], flags);
          if (n.hasno) {
            emit(OP_JUMP);
            size_t skipno = code().size();
            emit(0);
            code()[skipyes] = (uint32_t)(code().size() - skipyes + 1);
            compile(n.subs[1], flags);
            code()[skipno] = (uint32_t)(code().size() - skipno);
          } else {
            code()[skipyes] = (uint32_t)(code().size() - skipyes + 1);
          }
          break;
        }
      }
    }
  }
  const Parser* parser = nullptr;

  // ---- first-character analysis on compiled code ----
  struct First {
    Pred pred;
    bool nullable = false;
  };
  static void add_unit(Pred& p, const Prog& P, uint32_t op, uint32_t arg) {
    if (p.all) return;
    switch (op) {
      case OP_LITERAL: p.ranges.push_back({arg, arg}); break;
      case OP_NOT_LITERAL:
        if (arg > 0) p.ranges.push_back({0, arg - 1});
        if (arg < 0x10FFFF) p.ranges.push_back({arg + 1, 0x10FFFF});
        break;
      case OP_ANY:
        p.ranges.push_back({0, 9});
        p.ranges.push_back({11, 0x10FFFF});
        break;
      case OP_ANY_ALL: p.all = true; p.ranges.clear(); p.ops.clear(); break;
      case OP_IN:
        if (P.sets[arg].pure_ranges() && P.sets[arg].ranges.size() < 20000) {
          const Ranges& r = P.sets[arg].ranges;
          p.ranges.insert(p.ranges.end(), r.begin(), r.end());
        } else {
          p.ops.push_back({op, arg});
        }
        break;
      default: p.ops.push_back({op, arg}); break;
    }
  }
  static void merge_pred(Pred& a, const Pred& b) {
    if (a.all) return;
    if (b.all) { a.all = true; a.ranges.clear(); a.ops.clear(); return; }
    a.ranges.insert(a.ranges.end(), b.ranges.begin(), b.ranges.end());
    for (auto& o : b.ops)
      if (std::find(a.ops.begin(), a.ops.end(), o) == a.ops.end()) a.ops.push_back(o);
  }
  // first set of the code sequence starting at pc (up to a JUMP/SUCCESS/UNTIL/FAILURE)
  First first(uint32_t pc) const {
    const std::vector<uint32_t>& c = P_.code;
    First f;
    for (;;) {
      uint32_t op = c[pc];
      switch (op) {
        case OP_LITERAL: case OP_NOT_LITERAL: case OP_ANY: case OP_ANY_ALL: case OP_IN:
        case OP_IN_UNI_IGNORE: case OP_LITERAL_UNI_IGNORE: case OP_NOT_LITERAL_UNI_IGNORE:
          add_unit(f.pred, P_, op, (op == OP_ANY || op == OP_ANY_ALL) ? 0 : c[pc + 1]);
          f.nullable = false;
          return f;
        case OP_MARK: case OP_AT: pc += 2; break;
        case OP_ASSERT: case OP_ASSERT_NOT: pc = pc + 1 + c[pc + 1]; break;
        case OP_REPEAT_ONE: case OP_MIN_REPEAT_ONE: {
          uint32_t mn = c[pc + 2], mx = c[pc + 3];
          if (mx > 0) {
            uint32_t iop = c[pc + 4];
            add_unit(f.pred, P_, iop, (iop == OP_ANY || iop == OP_ANY_ALL) ? 0 : c[pc + 5]);
            if (mn > 0) { f.nullable = false; return f; }
          }
          pc = pc + 1 + c[pc + 1];
          break;
        }
        case OP_REPEAT: {
          uint32_t mn = c[pc + 2], mx = c[pc + 3];
          uint32_t until = pc + 1 + c[pc + 1];
          if (mx > 0) {
            First b = first(pc + 4);
            merge_pred(f.pred, b.pred);
            if (mn > 0 && !b.nullable) { f.nullable = false; return f; }
          }
          pc = until + 1;
          break;
        }
        case OP_BRANCH: {
          bool anynull = false;
          uint32_t q = pc + 2;
          for (;;) {
            // each alternative: <skip> body JUMP <off>; the list ends with FAILURE
            First b = first(q + 1);
            merge_pred(f.pred, b.pred);
            if (b.nullable) anynull = true;
            q += c[q];
            if (c[q] == OP_FAILURE) break;
          }
          // after FAILURE
          uint32_t after = q + 1;
          if (!anynull) { f.nullable = false; return f; }
          pc = after;
          break;
        }
        default:
          // JUMP, SUCCESS, FAILURE, UNTIL -> end of this sequence; GROUPREF* -> unknown
          if (op == OP_GROUPREF || op == OP_GROUPREF_UNI_IGNORE || op == OP_GROUPREF_EXISTS) {
            f.pred.all = true;
            f.pred.ranges.clear();
            f.pred.ops.clear();
          }
          f.nullable = true;
          return f;
      }
    }
  }

  void build_branch_tables() {
    for (uint32_t bpc : branch_pcs) {
      const std::vector<uint32_t>& c = P_.code;
      BranchTable t;
      uint32_t q = bpc + 2;
      for (;;) {
        t.alt_pc.push_back(q);
        q += c[q];
        if (c[q] == OP_FAILURE) break;
      }
      size_t n = t.alt_pc.size();
      t.complex.assign(n, 0);
      t.preds.resize(n);
      std::vector<uint8_t> wild(n, 0), simple_alt(n, 0);
      std::vector<uint32_t> always;
      for (size_t a = 0; a < n; a++) {
        First f = first(t.alt_pc[a] + 1);
        if (f.nullable || f.pred.all) {
          wild[a] = 1;
          t.end_list.push_back((uint32_t)a);
          always.push_back((uint32_t)a);
        } else if (f.pred.simple()) {
          merge_ranges(f.pred.ranges);
          simple_alt[a] = 1;
          t.preds[a] = std::move(f.pred);
        } else {
          merge_ranges(f.pred.ranges);
          t.complex[a] = 1;
          t.preds[a] = std::move(f.pred);
          always.push_back((uint32_t)a);
        }
      }
      // segment boundaries
      std::vector<char32_t> b{0};
      for (size_t a = 0; a < n; a++)
        if (simple_alt[a])
          for (auto& r : t.preds[a].ranges) {
            b.push_back(r.first);
            if (r.second < 0x10FFFF) b.push_back(r.second + 1);
          }
      std::sort(b.begin(), b.end());
      b.erase(std::unique(b.begin(), b.end()), b.end());
      size_t nseg = b.size();
      std::vector<std::vector<uint32_t>> segs(nseg);
      size_t total = 0;
      for (size_t a = 0; a < n; a++) {
        if (!simple_alt[a]) continue;
        for (auto& r : t.preds[a].ranges) {
          size_t s0 = std::lower_bound(b.begin(), b.end(), r.first) - b.begin();
          for (size_t s = s0; s < nseg && b[s] <= r.second; s++) {
            segs[s].push_back((uint32_t)a);
            total++;
          }
        }
        if (total > 4000000) break;
      }
      if (total + nseg * always.size() > 4000000) {
        // too big: single segment with every alternative, all tested at runtime
        t.bounds = {0};
        t.seg_off = {0, (uint32_t)n};
        for (size_t a = 0; a < n; a++) {
          t.flat.push_back((uint32_t)a);
          if (simple_alt[a]) t.complex[a] = 1;
        }
      } else {
        t.bounds = b;
        t.seg_off.push_back(0);
        std::vector<uint32_t> merged;
        for (size_t s = 0; s < nseg; s++) {
          merged.clear();
          std::merge(segs[s].begin(), segs[s].end(), always.begin(), always.end(),
                     std::back_inserter(merged));
          t.flat.insert(t.flat.end(), merged.begin(), merged.end());
          t.seg_off.push_back((uint32_t)t.flat.size());
        }
      }
      P_.code[bpc + 1] = (uint32_t)P_.branches.size();
      P_.branches.push_back(std::move(t));
    }
  }
};

// ---------------------------------------------------------------------------------------------
// Matcher state (sre's SRE_STATE)
struct Rep {
  long count;
  const uint32_t* pattern;
  long last_ptr;
  int prev;
};

enum Jump : int {
  J_NONE, J_MAX_UNTIL_1, J_MAX_UNTIL_2, J_MAX_UNTIL_3, J_MIN_UNTIL_1, J_MIN_UNTIL_2,
  J_MIN_UNTIL_3, J_REPEAT, J_REPEAT_ONE_1, J_REPEAT_ONE_2, J_MIN_REPEAT_ONE, J_BRANCH, J_ASSERT,
  J_ASSERT_NOT
};

struct Ctx {
  const uint32_t* pattern;
  long ptr;
  long count;
  long saved_last_ptr;
  const uint32_t* list;
  uint32_t nlist, li;
  int lastmark;
  int rep;
  uint32_t chr;
  int jump;
  bool toplevel;
  bool pushed;
  int repeat_of_tail;
};

struct State {
  const char32_t* str = nullptr;
  long end = 0;
  long start = 0;
  long ptr = 0;
  bool must_advance = false;
  bool match_all = false;
  std::vector<long> mark;
  int lastmark = -1;
  int repeat = -1;
  std::vector<Rep> reps;
  std::vector<long> mstack;
  std::vector<Ctx> ctxs;

  void init(U32V s, int ngroups) {
    str = s.data();
    end = (long)s.size();
    mark.assign((size_t)ngroups * 2 + 2, NULLPTR);
    reset();
  }
  void reset() {
    lastmark = -1;
    repeat = -1;
    reps.clear();
    mstack.clear();
    ctxs.clear();
  }
};

// thread-local pool of states so repeated calls do not reallocate; supports re-entrancy
struct StatePool {
  std::vector<State*> free;
  ~StatePool() {
    for (State* s : free) delete s;
  }
};
thread_local StatePool g_pool;
struct StateHolder {
  State* s;
  StateHolder() {
    if (g_pool.free.empty()) s = new State();
    else { s = g_pool.free.back(); g_pool.free.pop_back(); }
  }
  ~StateHolder() {
    if (s->ctxs.capacity() > 65536) { delete s; return; }
    if (g_pool.free.size() < 8) g_pool.free.push_back(s);
    else delete s;
  }
  State* operator->() { return s; }
  State& operator*() { return *s; }
};

inline bool at_test(const State& st, long ptr, uint32_t at) {
  const char32_t* S = st.str;
  switch (at) {
    case AT_BEGINNING: case AT_BEGINNING_STRING: return ptr == 0;
    case AT_BEGINNING_LINE: return ptr == 0 || S[ptr - 1] == '\n';
    case AT_END: return ptr == st.end || (ptr + 1 == st.end && S[ptr] == '\n');
    case AT_END_LINE: return ptr == st.end || S[ptr] == '\n';
    case AT_END_STRING: return ptr == st.end;
    case AT_BOUNDARY: case AT_NON_BOUNDARY: {
      if (st.end == 0) return false;
      bool that = ptr > 0 ? uni::is_word(S[ptr - 1]) : false;
      bool thisp = ptr < st.end ? uni::is_word(S[ptr]) : false;
      return at == AT_BOUNDARY ? thisp != that : thisp == that;
    }
  }
  return false;
}

// SRE(count): how many times the single-character item at `pat` matches from st.ptr
long sre_count(const Prog& P, State& st, const uint32_t* pat, uint64_t maxcount) {
  const char32_t* S = st.str;
  long ptr = st.ptr;
  long end = st.end;
  if (maxcount != MAXREPEAT && (uint64_t)(end - ptr) > maxcount) end = ptr + (long)maxcount;
  uint32_t arg = pat[1];
  switch (pat[0]) {
    case OP_IN: {
      const CharSet& cs = P.sets[arg];
      while (ptr < end && cs.test(S[ptr])) ptr++;
      break;
    }
    case OP_IN_UNI_IGNORE: {
      const CharSet& cs = P.sets[arg];
      while (ptr < end && cs.test(uni::sre_lower(S[ptr]))) ptr++;
      break;
    }
    case OP_ANY: while (ptr < end && S[ptr] != '\n') ptr++; break;
    case OP_ANY_ALL: ptr = end; break;
    case OP_LITERAL: while (ptr < end && S[ptr] == arg) ptr++; break;
    case OP_NOT_LITERAL: while (ptr < end && S[ptr] != arg) ptr++; break;
    case OP_LITERAL_UNI_IGNORE: while (ptr < end && uni::sre_lower(S[ptr]) == arg) ptr++; break;
    case OP_NOT_LITERAL_UNI_IGNORE:
      while (ptr < end && uni::sre_lower(S[ptr]) != arg) ptr++;
      break;
    default: break;  // not reached: only unit items are compiled as single-char repeats
  }
  return ptr - st.ptr;
}

inline void mark_push(State& st, int lastmark) {
  if (lastmark >= 0) {
    st.mstack.insert(st.mstack.end(), st.mark.begin(), st.mark.begin() + lastmark + 1);
  }
}
inline void mark_pop_keep(State& st, int lastmark) {
  if (lastmark >= 0) {
    size_t n = (size_t)lastmark + 1;
    std::copy(st.mstack.end() - n, st.mstack.end(), st.mark.begin());
  }
}
inline void mark_pop_discard(State& st, int lastmark) {
  if (lastmark >= 0) st.mstack.resize(st.mstack.size() - ((size_t)lastmark + 1));
}
inline void mark_pop(State& st, int lastmark) {
  mark_pop_keep(st, lastmark);
  mark_pop_discard(st, lastmark);
}

// Port of sre_lib.h SRE(match). Returns 1 on match (st.ptr = end of match), 0 otherwise.
int sre_match(const Prog& P, State& st, const uint32_t* start_pattern, bool toplevel_arg) {
  const char32_t* S = st.str;
  const long end = st.end;
  const uint32_t* code0 = P.code.data();
  std::vector<Ctx>& stack = st.ctxs;
  const size_t base = stack.size();
  const uint32_t* pattern;
  const uint32_t* nextpat;
  long ptr;
  int ret = 0;
  int jump;
  long i;
  Ctx* ctx;
  char32_t ch;
  const BranchTable* bt;
  uint32_t a;
  bool tlv;

#define CTX_AT() (ctx = &stack.back())
#define LASTMARK_SAVE() (ctx->lastmark = st.lastmark)
#define LASTMARK_RESTORE() (st.lastmark = ctx->lastmark)
#define RETURN_FAILURE do { ret = 0; goto exit; } while (0)
#define RETURN_SUCCESS do { ret = 1; goto exit; } while (0)
#define DO_JUMPX(jv, label, np, tl)              \
  do {                                           \
    nextpat = (np);                              \
    ctx->pattern = pattern;                      \
    ctx->ptr = ptr;                              \
    tlv = (tl);                                  \
    stack.emplace_back();                        \
    CTX_AT();                                    \
    ctx->jump = (jv);                            \
    ctx->toplevel = tlv;                         \
    pattern = nextpat;                           \
    goto entrance;                               \
    label:;                                      \
  } while (0)
#define DO_JUMP(jv, label, np) DO_JUMPX(jv, label, np, ctx->toplevel)
#define DO_JUMP0(jv, label, np) DO_JUMPX(jv, label, np, false)

  stack.emplace_back();
  CTX_AT();
  ctx->jump = J_NONE;
  ctx->toplevel = toplevel_arg;
  pattern = start_pattern;

entrance:
  ptr = st.ptr;

  for (;;) {
    switch (*pattern++) {
      case OP_MARK:
        i = pattern[0];
        if (i > st.lastmark) {
          long j = st.lastmark + 1;
          while (j < i) st.mark[j++] = NULLPTR;
          st.lastmark = (int)i;
        }
        st.mark[i] = ptr;
        pattern++;
        break;

      case OP_AT:
        if (!at_test(st, ptr, pattern[0])) RETURN_FAILURE;
        pattern++;
        break;

      case OP_ANY:
        if (ptr >= end || S[ptr] == '\n') RETURN_FAILURE;
        ptr++;
        break;

      case OP_ANY_ALL:
        if (ptr >= end) RETURN_FAILURE;
        ptr++;
        break;

      case OP_IN:
        if (ptr >= end || !P.sets[pattern[0]].test(S[ptr])) RETURN_FAILURE;
        pattern++;
        ptr++;
        break;

      case OP_IN_UNI_IGNORE:
        if (ptr >= end || !P.sets[pattern[0]].test(uni::sre_lower(S[ptr]))) RETURN_FAILURE;
        pattern++;
        ptr++;
        break;

      case OP_LITERAL:
        if (ptr >= end || S[ptr] != pattern[0]) RETURN_FAILURE;
        pattern++;
        ptr++;
        break;

      case OP_NOT_LITERAL:
        if (ptr >= end || S[ptr] == pattern[0]) RETURN_FAILURE;
        pattern++;
        ptr++;
        break;

      case OP_LITERAL_UNI_IGNORE:
        if (ptr >= end || uni::sre_lower(S[ptr]) != pattern[0]) RETURN_FAILURE;
        pattern++;
        ptr++;
        break;

      case OP_NOT_LITERAL_UNI_IGNORE:
        if (ptr >= end || uni::sre_lower(S[ptr]) == pattern[0]) RETURN_FAILURE;
        pattern++;
        ptr++;
        break;

      case OP_JUMP:
        pattern += pattern[0];
        break;

      case OP_SUCCESS:
        if (ctx->toplevel &&
            ((st.match_all && ptr != end) || (st.must_advance && ptr == st.start)))
          RETURN_FAILURE;
        st.ptr = ptr;
        RETURN_SUCCESS;

      case OP_FAILURE:
        RETURN_FAILURE;

      case OP_BRANCH:
        // <BRANCH> <table> (<skip> code <JUMP> <off>)* <FAILURE>
        bt = &P.branches[pattern[0]];
        LASTMARK_SAVE();
        ctx->pushed = st.repeat >= 0;
        if (ctx->pushed) mark_push(st, ctx->lastmark);
        if (ptr < end) {
          ch = S[ptr];
          {
            auto it = std::upper_bound(bt->bounds.begin(), bt->bounds.end(), ch);
            size_t seg = (size_t)(it - bt->bounds.begin()) - 1;
            ctx->list = bt->flat.data() + bt->seg_off[seg];
            ctx->nlist = bt->seg_off[seg + 1] - bt->seg_off[seg];
          }
        } else {
          ctx->list = bt->end_list.data();
          ctx->nlist = (uint32_t)bt->end_list.size();
        }
        for (ctx->li = 0; ctx->li < ctx->nlist; ctx->li++) {
          bt = &P.branches[pattern[0]];
          a = ctx->list[ctx->li];
          if (bt->complex[a] && !(ptr < end && P.pred_test(bt->preds[a], S[ptr]))) continue;
          st.ptr = ptr;
          DO_JUMP(J_BRANCH, jump_branch, code0 + bt->alt_pc[a] + 1);
          if (ret) {
            if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
            RETURN_SUCCESS;
          }
          if (ctx->pushed) mark_pop_keep(st, ctx->lastmark);
          LASTMARK_RESTORE();
        }
        if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
        RETURN_FAILURE;

      case OP_REPEAT_ONE:
        // <REPEAT_ONE> <skip> <1=min> <2=max> item <SUCCESS> tail
        if ((long long)pattern[1] > (long long)(end - ptr)) RETURN_FAILURE;
        st.ptr = ptr;
        ctx->count = sre_count(P, st, pattern + 3, pattern[2]);
        ptr += ctx->count;
        if (ctx->count < (long)pattern[1]) RETURN_FAILURE;
        if (pattern[pattern[0]] == OP_SUCCESS && ptr == end &&
            !(ctx->toplevel && st.must_advance && ptr == st.start)) {
          st.ptr = ptr;
          RETURN_SUCCESS;
        }
        LASTMARK_SAVE();
        ctx->pushed = st.repeat >= 0;
        if (ctx->pushed) mark_push(st, ctx->lastmark);
        if (pattern[pattern[0]] == OP_LITERAL) {
          ctx->chr = pattern[pattern[0] + 1];
          for (;;) {
            while (ctx->count >= (long)pattern[1] && (ptr >= end || S[ptr] != ctx->chr)) {
              ptr--;
              ctx->count--;
            }
            if (ctx->count < (long)pattern[1]) break;
            st.ptr = ptr;
            DO_JUMP(J_REPEAT_ONE_1, jump_repeat_one_1, pattern + pattern[0]);
            if (ret) {
              if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
              RETURN_SUCCESS;
            }
            if (ctx->pushed) mark_pop_keep(st, ctx->lastmark);
            LASTMARK_RESTORE();
            ptr--;
            ctx->count--;
          }
          if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
        } else {
          while (ctx->count >= (long)pattern[1]) {
            st.ptr = ptr;
            DO_JUMP(J_REPEAT_ONE_2, jump_repeat_one_2, pattern + pattern[0]);
            if (ret) {
              if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
              RETURN_SUCCESS;
            }
            if (ctx->pushed) mark_pop_keep(st, ctx->lastmark);
            LASTMARK_RESTORE();
            ptr--;
            ctx->count--;
          }
          if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
        }
        RETURN_FAILURE;

      case OP_MIN_REPEAT_ONE:
        // <MIN_REPEAT_ONE> <skip> <1=min> <2=max> item <SUCCESS> tail
        if ((long long)pattern[1] > (long long)(end - ptr)) RETURN_FAILURE;
        st.ptr = ptr;
        if (pattern[1] == 0) {
          ctx->count = 0;
        } else {
          ctx->count = sre_count(P, st, pattern + 3, pattern[1]);
          if (ctx->count < (long)pattern[1]) RETURN_FAILURE;
          ptr += ctx->count;
        }
        if (pattern[pattern[0]] == OP_SUCCESS &&
            !(ctx->toplevel &&
              ((st.match_all && ptr != end) || (st.must_advance && ptr == st.start)))) {
          st.ptr = ptr;
          RETURN_SUCCESS;
        } else {
          LASTMARK_SAVE();
          ctx->pushed = st.repeat >= 0;
          if (ctx->pushed) mark_push(st, ctx->lastmark);
          while (pattern[2] == MAXREPEAT || ctx->count <= (long)pattern[2]) {
            st.ptr = ptr;
            DO_JUMP(J_MIN_REPEAT_ONE, jump_min_repeat_one, pattern + pattern[0]);
            if (ret) {
              if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
              RETURN_SUCCESS;
            }
            if (ctx->pushed) mark_pop_keep(st, ctx->lastmark);
            LASTMARK_RESTORE();
            st.ptr = ptr;
            if (sre_count(P, st, pattern + 3, 1) == 0) break;
            ptr++;
            ctx->count++;
          }
          if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
        }
        RETURN_FAILURE;

      case OP_REPEAT:
        // <REPEAT> <skip> <1=min> <2=max> item <UNTIL> tail
        st.reps.push_back(Rep{-1, pattern, NULLPTR, st.repeat});
        ctx->rep = (int)st.reps.size() - 1;
        st.repeat = ctx->rep;
        st.ptr = ptr;
        DO_JUMP(J_REPEAT, jump_repeat, pattern + pattern[0]);
        st.repeat = st.reps[ctx->rep].prev;
        if (ctx->rep == (int)st.reps.size() - 1) st.reps.pop_back();
        if (ret) RETURN_SUCCESS;
        RETURN_FAILURE;

      case OP_MAX_UNTIL:
        ctx->rep = st.repeat;
        if (ctx->rep < 0) RETURN_FAILURE;  // SRE_ERROR_STATE; cannot happen
        st.ptr = ptr;
        ctx->count = st.reps[ctx->rep].count + 1;
        if (ctx->count < (long)st.reps[ctx->rep].pattern[1]) {
          // not enough matches
          st.reps[ctx->rep].count = ctx->count;
          DO_JUMP(J_MAX_UNTIL_1, jump_max_until_1, st.reps[ctx->rep].pattern + 3);
          if (ret) RETURN_SUCCESS;
          st.reps[ctx->rep].count = ctx->count - 1;
          st.ptr = ptr;
          RETURN_FAILURE;
        }
        if ((ctx->count < (long)st.reps[ctx->rep].pattern[2] ||
             st.reps[ctx->rep].pattern[2] == MAXREPEAT) &&
            st.ptr != st.reps[ctx->rep].last_ptr) {
          // we may have enough matches, but if we can match another item, do so
          st.reps[ctx->rep].count = ctx->count;
          LASTMARK_SAVE();
          mark_push(st, ctx->lastmark);
          // zero-width match protection
          ctx->saved_last_ptr = st.reps[ctx->rep].last_ptr;
          st.reps[ctx->rep].last_ptr = st.ptr;
          DO_JUMP(J_MAX_UNTIL_2, jump_max_until_2, st.reps[ctx->rep].pattern + 3);
          st.reps[ctx->rep].last_ptr = ctx->saved_last_ptr;
          if (ret) {
            mark_pop_discard(st, ctx->lastmark);
            RETURN_SUCCESS;
          }
          mark_pop(st, ctx->lastmark);
          LASTMARK_RESTORE();
          st.reps[ctx->rep].count = ctx->count - 1;
          st.ptr = ptr;
        }
        // cannot match more repeated items here. make sure the tail matches
        st.repeat = st.reps[ctx->rep].prev;
        DO_JUMP(J_MAX_UNTIL_3, jump_max_until_3, pattern);
        st.repeat = ctx->rep;
        if (ret) RETURN_SUCCESS;
        st.ptr = ptr;
        RETURN_FAILURE;

      case OP_MIN_UNTIL:
        ctx->rep = st.repeat;
        if (ctx->rep < 0) RETURN_FAILURE;
        st.ptr = ptr;
        ctx->count = st.reps[ctx->rep].count + 1;
        if (ctx->count < (long)st.reps[ctx->rep].pattern[1]) {
          st.reps[ctx->rep].count = ctx->count;
          DO_JUMP(J_MIN_UNTIL_1, jump_min_until_1, st.reps[ctx->rep].pattern + 3);
          if (ret) RETURN_SUCCESS;
          st.reps[ctx->rep].count = ctx->count - 1;
          st.ptr = ptr;
          RETURN_FAILURE;
        }
        // see if the tail matches
        st.repeat = st.reps[ctx->rep].prev;
        LASTMARK_SAVE();
        ctx->pushed = st.repeat >= 0;
        if (ctx->pushed) mark_push(st, ctx->lastmark);
        DO_JUMP(J_MIN_UNTIL_2, jump_min_until_2, pattern);
        st.repeat = ctx->rep;
        if (ret) {
          if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
          RETURN_SUCCESS;
        }
        if (ctx->pushed) mark_pop(st, ctx->lastmark);
        LASTMARK_RESTORE();
        st.ptr = ptr;
        if ((ctx->count >= (long)st.reps[ctx->rep].pattern[2] &&
             st.reps[ctx->rep].pattern[2] != MAXREPEAT) ||
            st.ptr == st.reps[ctx->rep].last_ptr)
          RETURN_FAILURE;
        st.reps[ctx->rep].count = ctx->count;
        ctx->saved_last_ptr = st.reps[ctx->rep].last_ptr;
        st.reps[ctx->rep].last_ptr = st.ptr;
        DO_JUMP(J_MIN_UNTIL_3, jump_min_until_3, st.reps[ctx->rep].pattern + 3);
        st.reps[ctx->rep].last_ptr = ctx->saved_last_ptr;
        if (ret) RETURN_SUCCESS;
        st.reps[ctx->rep].count = ctx->count - 1;
        st.ptr = ptr;
        RETURN_FAILURE;

      case OP_GROUPREF:
      case OP_GROUPREF_UNI_IGNORE: {
        bool ign = pattern[-1] == OP_GROUPREF_UNI_IGNORE;
        i = pattern[0];
        long groupref = i + i;
        if (groupref >= st.lastmark) RETURN_FAILURE;
        long p = st.mark[groupref], e = st.mark[groupref + 1];
        if (p == NULLPTR || e == NULLPTR || e < p) RETURN_FAILURE;
        while (p < e) {
          if (ptr >= end) RETURN_FAILURE;
          if (ign ? uni::sre_lower(S[ptr]) != uni::sre_lower(S[p]) : S[ptr] != S[p])
            RETURN_FAILURE;
          p++;
          ptr++;
        }
        pattern++;
        break;
      }

      case OP_GROUPREF_EXISTS: {
        i = pattern[0];
        long groupref = i + i;
        if (groupref >= st.lastmark) {
          pattern += pattern[1];
          break;
        }
        long p = st.mark[groupref], e = st.mark[groupref + 1];
        if (p == NULLPTR || e == NULLPTR || e < p) {
          pattern += pattern[1];
          break;
        }
        pattern += 2;
        break;
      }

      case OP_ASSERT:
        // <ASSERT> <skip> <back> <pattern>
        if ((unsigned long)ptr < pattern[1]) RETURN_FAILURE;
        st.ptr = ptr - pattern[1];
        DO_JUMP0(J_ASSERT, jump_assert, pattern + 2);
        if (!ret) RETURN_FAILURE;
        pattern += pattern[0];
        break;

      case OP_ASSERT_NOT:
        if ((unsigned long)ptr >= pattern[1]) {
          st.ptr = ptr - pattern[1];
          LASTMARK_SAVE();
          ctx->pushed = st.repeat >= 0;
          if (ctx->pushed) mark_push(st, ctx->lastmark);
          DO_JUMP0(J_ASSERT_NOT, jump_assert_not, pattern + 2);
          if (ret) {
            if (ctx->pushed) mark_pop_discard(st, ctx->lastmark);
            RETURN_FAILURE;
          }
          if (ctx->pushed) mark_pop(st, ctx->lastmark);
          LASTMARK_RESTORE();
        }
        pattern += pattern[0];
        break;

      default:
        RETURN_FAILURE;
    }
  }

exit:
  jump = ctx->jump;
  stack.pop_back();
  if (stack.size() == base) return ret;
  CTX_AT();
  pattern = ctx->pattern;
  ptr = ctx->ptr;
  switch (jump) {
    case J_MAX_UNTIL_1: goto jump_max_until_1;
    case J_MAX_UNTIL_2: goto jump_max_until_2;
    case J_MAX_UNTIL_3: goto jump_max_until_3;
    case J_MIN_UNTIL_1: goto jump_min_until_1;
    case J_MIN_UNTIL_2: goto jump_min_until_2;
    case J_MIN_UNTIL_3: goto jump_min_until_3;
    case J_REPEAT: goto jump_repeat;
    case J_REPEAT_ONE_1: goto jump_repeat_one_1;
    case J_REPEAT_ONE_2: goto jump_repeat_one_2;
    case J_MIN_REPEAT_ONE: goto jump_min_repeat_one;
    case J_BRANCH: goto jump_branch;
    case J_ASSERT: goto jump_assert;
    case J_ASSERT_NOT: goto jump_assert_not;
    default: return ret;
  }
#undef CTX_AT
#undef LASTMARK_SAVE
#undef LASTMARK_RESTORE
#undef RETURN_FAILURE
#undef RETURN_SUCCESS
#undef DO_JUMPX
#undef DO_JUMP
#undef DO_JUMP0
}

// one match attempt at st.start (sets st.ptr on success)
inline bool attempt(const Prog& P, State& st, long pos, bool must_advance, bool toplevel) {
  st.lastmark = -1;
  st.repeat = -1;
  st.reps.clear();
  st.mstack.clear();
  st.ctxs.clear();
  st.start = st.ptr = pos;
  st.must_advance = must_advance;
  return sre_match(P, st, P.code.data(), toplevel) > 0;
}

// SRE(search) from `pos`; must_advance applies to the first position only
bool do_search(const Prog& P, State& st, long pos, bool must_advance) {
  long end = st.end;
  st.match_all = false;
  if (pos > end) return false;
  if (P.minwidth && (uint64_t)(end - pos) < P.minwidth) return false;
  if (P.anchored) {
    if (pos != 0) return false;
    return attempt(P, st, pos, must_advance, true);
  }
  const char32_t* S = st.str;
  long last = P.minwidth ? end - (long)P.minwidth : end;  // last possible start
  if (!P.first_nullable) {
    if (P.prefix.size() >= 2) {
      U32V sv(S, (size_t)end);
      size_t p = (size_t)pos;
      for (;;) {
        p = sv.find(P.prefix, p);
        if (p == U32V::npos || (long)p > last) return false;
        if (attempt(P, st, (long)p, must_advance && (long)p == pos, (long)p == pos)) return true;
        p++;
      }
    }
    for (long p = pos; p <= last && p < end; p++) {
      if (!P.pred_test(P.first, S[p])) continue;
      if (attempt(P, st, p, must_advance && p == pos, p == pos)) return true;
    }
    return false;
  }
  for (long p = pos; p <= last; p++) {
    if (attempt(P, st, p, must_advance && p == pos, p == pos)) return true;
  }
  return false;
}

Match make_match(const Prog& P, const State& st) {
  Match m;
  m.ok = true;
  m.spans.resize((size_t)P.ngroups + 1);
  m.spans[0] = {st.start, st.ptr};
  for (int g = 1; g <= P.ngroups; g++) {
    int j = 2 * (g - 1);
    if (j + 1 <= st.lastmark && st.mark[j] != NULLPTR && st.mark[j + 1] != NULLPTR)
      m.spans[g] = {st.mark[j], st.mark[j + 1]};
    else
      m.spans[g] = {-1, -1};
  }
  return m;
}

// sub template (re._parser.parse_template)
struct Template {
  std::vector<U32> lits;   // literal pieces
  std::vector<int> grp;    // -1 = literal piece at same index
};

Template parse_template(U32V t, const Prog& P) {
  Template tp;
  U32 lit;
  auto flush = [&]() {
    if (!lit.empty()) {
      tp.lits.push_back(lit);
      tp.grp.push_back(-1);
      lit.clear();
    }
  };
  auto addgroup = [&](long idx) {
    if (idx > P.ngroups) fail("invalid group reference " + std::to_string(idx));
    flush();
    tp.lits.emplace_back();
    tp.grp.push_back((int)idx);
  };
  size_t i = 0;
  while (i < t.size()) {
    char32_t c = t[i++];
    if (c != '\\') {
      lit += c;
      continue;
    }
    if (i >= t.size()) fail("bad escape (end of pattern)");
    c = t[i++];
    if (c == 'g') {
      if (i >= t.size() || t[i] != '<') fail("missing <");
      i++;
      U32 name;
      for (;;) {
        if (i >= t.size()) fail("missing >, unterminated name");
        char32_t d = t[i++];
        if (d == '>') break;
        name += d;
      }
      if (name.empty()) fail("missing group name");
      long idx;
      if (is_identifier(name)) {
        auto it = P.groupindex.find(name);
        if (it == P.groupindex.end()) fail("unknown group name");
        idx = it->second;
      } else {
        idx = 0;
        for (char32_t d : name) {
          if (!uni::is_decimal(d) || d > 127) fail("bad character in group name");
          idx = idx * 10 + (d - '0');
          if (idx > 1000000) fail("invalid group reference");
        }
      }
      addgroup(idx);
    } else if (c == '0') {
      uint32_t v = 0;
      for (int k = 0; k < 2 && i < t.size() && is_oct(t[i]); k++) v = v * 8 + (t[i++] - '0');
      lit += (char32_t)(v & 0xff);
    } else if (is_ascii_digit(c)) {
      U32 num(1, c);
      bool isoctal = false;
      if (i < t.size() && is_ascii_digit(t[i])) {
        num += t[i++];
        if (is_oct(num[0]) && is_oct(num[1]) && i < t.size() && is_oct(t[i])) {
          num += t[i++];
          isoctal = true;
          uint32_t v = (num[0] - '0') * 64 + (num[1] - '0') * 8 + (num[2] - '0');
          if (v > 0377) fail("octal escape value outside of range 0-0o377");
          lit += (char32_t)v;
        }
      }
      if (!isoctal) {
        long idx = 0;
        for (char32_t d : num) idx = idx * 10 + (d - '0');
        addgroup(idx);
      }
    } else {
      switch (c) {
        case 'a': lit += (char32_t)7; break;
        case 'b': lit += (char32_t)8; break;
        case 'f': lit += (char32_t)12; break;
        case 'n': lit += (char32_t)10; break;
        case 'r': lit += (char32_t)13; break;
        case 't': lit += (char32_t)9; break;
        case 'v': lit += (char32_t)11; break;
        case '\\': lit += (char32_t)'\\'; break;
        default:
          if (is_ascii_letter(c)) fail(std::string("bad escape \\") + (char)c);
          lit += (char32_t)'\\';
          lit += c;
      }
    }
  }
  flush();
  return tp;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Public API

Regex::Regex(std::string_view pattern_utf8, int flags) {
  auto P = std::make_shared<Prog>();
  U32 pat = from_utf8(pattern_utf8);
  int f = 0;
  if (flags & IGNORECASE) f |= F_I;
  if (flags & DOTALL) f |= F_S;
  if (flags & MULTILINE) f |= F_M;
  if (flags & REGEX_MODULE) f |= F_RX;
  Parser ps(pat, f);
  Seq tree = ps.parse_top();
  f = ps.flags_;
  P->flags = f;
  P->ngroups = ps.groups_ - 1;
  for (auto& kv : ps.names_) P->groupindex[kv.first] = kv.second;
  Width w = ps.getwidth(tree);
  P->minwidth = w.lo > 0xFFFFFFFFull ? 0xFFFFFFFFull : w.lo;

  Compiler c(*P);
  c.parser = &ps;
  c.compile(tree, f);
  c.emit(OP_SUCCESS);
  c.build_branch_tables();

  Compiler::First fs = c.first(0);
  P->first_nullable = fs.nullable || fs.pred.all;
  if (!P->first_nullable) {
    merge_ranges(fs.pred.ranges);
    P->first = std::move(fs.pred);
  }
  // literal prefix (case-sensitive literals at the very start)
  {
    const auto& code = P->code;
    size_t pc = 0;
    while (pc + 1 < code.size() && code[pc] == OP_LITERAL) {
      P->prefix += (char32_t)code[pc + 1];
      pc += 2;
    }
  }
  P->anchored = P->code.size() >= 2 && P->code[0] == OP_AT &&
                (P->code[1] == AT_BEGINNING || P->code[1] == AT_BEGINNING_STRING);
  prog_ = std::move(P);
}

Regex::~Regex() = default;

int Regex::groups() const { return prog_ ? prog_->ngroups : 0; }

Match Regex::search(U32V s, size_t pos) const {
  if (!prog_) return Match();
  StateHolder st;
  st->init(s, prog_->ngroups);
  if (pos > s.size()) pos = s.size();
  if (!do_search(*prog_, *st, (long)pos, false)) return Match();
  return make_match(*prog_, *st);
}

Match Regex::match(U32V s, size_t pos) const {
  if (!prog_) return Match();
  StateHolder st;
  st->init(s, prog_->ngroups);
  if (pos > s.size()) pos = s.size();
  st->match_all = false;
  if (prog_->minwidth && (uint64_t)(s.size() - pos) < prog_->minwidth) return Match();
  if (!attempt(*prog_, *st, (long)pos, false, true)) return Match();
  return make_match(*prog_, *st);
}

Match Regex::fullmatch(U32V s) const {
  if (!prog_) return Match();
  StateHolder st;
  st->init(s, prog_->ngroups);
  st->match_all = true;
  if (prog_->minwidth && (uint64_t)s.size() < prog_->minwidth) return Match();
  bool ok = attempt(*prog_, *st, 0, false, true);
  st->match_all = false;
  if (!ok) return Match();
  return make_match(*prog_, *st);
}

std::vector<Match> Regex::finditer(U32V s) const {
  std::vector<Match> out;
  if (!prog_) return out;
  StateHolder st;
  st->init(s, prog_->ngroups);
  long pos = 0;
  bool must_advance = false;
  while (pos <= (long)s.size()) {
    if (!do_search(*prog_, *st, pos, must_advance)) break;
    out.push_back(make_match(*prog_, *st));
    must_advance = st->ptr == st->start;
    pos = st->ptr;
  }
  return out;
}

U32 Regex::sub(U32V s, const std::function<U32(const Match&)>& repl, int count) const {
  if (!prog_) return U32(s);
  U32 out;
  StateHolder st;
  st->init(s, prog_->ngroups);
  long pos = 0, i = 0;
  bool must_advance = false;
  int n = 0;
  while (count <= 0 || n < count) {
    if (!do_search(*prog_, *st, pos, must_advance)) break;
    long b = st->start, e = st->ptr;
    if (i < b) out.append(s.substr((size_t)i, (size_t)(b - i)));
    Match m = make_match(*prog_, *st);
    out += repl(m);
    i = e;
    n++;
    must_advance = st->ptr == st->start;
    pos = st->ptr;
  }
  if (i < (long)s.size()) out.append(s.substr((size_t)i));
  return out;
}

U32 Regex::sub(U32V s, U32V repl, int count) const {
  if (!prog_) return U32(s);
  Template tp = parse_template(repl, *prog_);
  return sub(
      s,
      [&](const Match& m) {
        U32 r;
        for (size_t k = 0; k < tp.grp.size(); k++) {
          if (tp.grp[k] < 0) r += tp.lits[k];
          else if (m.has(tp.grp[k])) r += m.group(s, tp.grp[k]);
        }
        return r;
      },
      count);
}

std::vector<U32> Regex::split(U32V s, int maxsplit, std::vector<bool>* unset) const {
  std::vector<U32> out;
  if (unset) unset->clear();
  auto push = [&](U32 v, bool u) {
    out.push_back(std::move(v));
    if (unset) unset->push_back(u);
  };
  if (!prog_) {
    push(U32(s), false);
    return out;
  }
  StateHolder st;
  st->init(s, prog_->ngroups);
  long last = 0, pos = 0;
  bool must_advance = false;
  int n = 0;
  while (maxsplit <= 0 || n < maxsplit) {
    if (!do_search(*prog_, *st, pos, must_advance)) break;
    push(U32(s.substr((size_t)last, (size_t)(st->start - last))), false);
    Match m = make_match(*prog_, *st);
    for (int g = 1; g <= prog_->ngroups; g++) {
      if (m.has(g)) push(m.group(s, g), false);
      else push(U32(), true);
    }
    n++;
    must_advance = st->ptr == st->start;
    last = pos = st->ptr;
  }
  push(U32(s.substr((size_t)last)), false);
  return out;
}

}  // namespace kt::fe
