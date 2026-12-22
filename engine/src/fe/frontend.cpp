// Derived from KittenTTS kittentts2_tiny/frontend (Copyright KittenML, Apache-2.0). Changed: ported to
// C++, plus input limits. See THIRD_PARTY_NOTICES.md.
// Ports of frontend/__init__.py (front_end, _wrap, Frontend), english.py (EnglishG2P.__call__),
// phonemize_v1.py (phonemize: strip + FOLD) and KittenTTS2Tiny._tokens.
#include "frontend.h"

#include <algorithm>
#include <cstring>
#include <set>

#include "../common.h"
#include "data.h"
#include "misaki.h"
#include "pystr.h"
#include "regex.h"
#include "tts_norm.h"

namespace kt::fe {
namespace {
constexpr size_t MAX_PHON = 350;
// Input limits (not in the Python, which has the same costs): misaki's search over a word written without
// spaces grows with about the cube of its length ("ab-ab-ab..." of 1.2 K characters takes 6 s in either
// language), and memory and several regexes grow with the whole text. Real words stay far below
// MAX_RUN, so this changes nothing on real text; very long text should be split by the caller.
constexpr size_t MAX_CHARS = 10000;
constexpr int END_TOKEN = 10;

const std::vector<std::pair<U32, U32>>& fold_table() {
  static const std::vector<std::pair<U32, U32>> t = {
      {U"\u032a", U""}, {U"\u0329", U""}, {U"\u030d", U""}, {U"\u032f", U""}, {U"\u026d", U"l"},
      {U"\u026b", U"l"}, {U"\u0275", U"\u00f8"}, {U"\u03b5", U"\u025b"}, {U"\u0005", U""}, {U"\u0006", U""},
      {U"\u0007", U""}, {U"\u0008", U""}, {U"{", U""}, {U"}", U""}, {U"[", U""}, {U"]", U""},
      {U"\u00bf", U""}, {U"\u00a1", U""}, {U"\u202f", U" "}};
  return t;
}

struct G2PRes {
  U32 text, phonemes;
  std::vector<std::tuple<U32, U32, std::string>> fallback;
  std::vector<U32> skipped, dropped;
};
}  // namespace

struct Frontend::Impl {
  FeData data;
  Fallback fallback;
  Misaki misaki;
  TtsNorm norm;
  StrTable vocab;
  Regex sent_multi{"(?<=[.!?…।])\\s+|(?<=[。！？])"};

  explicit Impl(const std::string& path)
      : data(path), fallback(data), misaki(data, &fallback), vocab(data.table("vocab")) {}

  std::optional<int> vocab_id(char32_t c) const {
    auto v = vocab.get(to_utf8(U32(1, c)));
    if (!v) return std::nullopt;
    KT_CHECK(v->size() == 4, "bad vocab entry");
    uint32_t id;
    std::memcpy(&id, v->data(), 4);
    return (int)id;
  }
  // English filters with the v1 symbol set: the vocab without U+0289
  bool in_v1(char32_t c) const { return c != 0x289 && vocab_id(c).has_value(); }

  G2PRes g2p(U32V text_in, bool normalise) {
    G2PRes r;
    r.text = normalise ? norm(text_in) : U32(text_in);
    fallback.reset();
    std::vector<U32> unsaid;
    U32 ps = misaki(r.text, &unsaid);
    ps = uni::strip(ps);
    for (auto& kv : fold_table())
      if (py::contains(ps, kv.first)) ps = py::replace(ps, kv.first, kv.second);
    std::set<char32_t> dropped;
    for (char32_t c : ps)
      if (!in_v1(c)) dropped.insert(c);
    if (!dropped.empty()) {
      U32 kept;
      for (char32_t c : ps)
        if (in_v1(c)) kept.push_back(c);
      ps = kept;
    }
    for (char32_t c : dropped) r.dropped.push_back(U32(1, c));
    r.phonemes = ps;
    r.fallback = fallback.used;
    for (auto* list : {&fallback.skipped, &unsaid})
      for (auto& s : *list)
        if (std::find(r.skipped.begin(), r.skipped.end(), s) == r.skipped.end()) r.skipped.push_back(s);
    return r;
  }

  static std::vector<U32> wrap(U32 ps) {
    std::vector<U32> out;
    while (ps.size() > MAX_PHON) {
      size_t cut = U32V(ps).substr(0, MAX_PHON).rfind(U' ');
      cut = (cut != U32::npos && cut > 0) ? cut : MAX_PHON;
      out.push_back(ps.substr(0, cut));
      ps = uni::strip(U32V(ps).substr(cut));
    }
    if (!ps.empty()) out.push_back(ps);
    return out;
  }

  FeResult run(U32V text_in) {
    KT_CHECK(text_in.size() <= MAX_CHARS,
             "text longer than " + std::to_string(MAX_CHARS) + " characters: split it (e.g. by paragraph)");
    FeResult res;
    G2PRes whole = g2p(text_in, true);
    res.text = whole.text;
    if (whole.phonemes.size() <= MAX_PHON) {
      if (!whole.phonemes.empty()) res.chunks.push_back(whole.phonemes);
      res.phonemes = whole.phonemes;
      res.fallback = whole.fallback;
      res.skipped = whole.skipped;
      res.dropped = whole.dropped;
    } else {
      U32 cur;
      for (const U32& sent : sent_multi.split(whole.text)) {
        if (uni::strip(sent).empty()) continue;
        G2PRes r = g2p(sent, false);
        auto merge = [](auto& dst, const auto& src) {
          std::vector<std::decay_t<decltype(src[0])>> add;
          for (auto& x : src)
            if (std::find(dst.begin(), dst.end(), x) == dst.end()) add.push_back(x);
          dst.insert(dst.end(), add.begin(), add.end());
        };
        merge(res.fallback, r.fallback);
        merge(res.skipped, r.skipped);
        merge(res.dropped, r.dropped);
        for (U32& ps : wrap(r.phonemes)) {
          if (!cur.empty() && cur.size() + 1 + ps.size() > MAX_PHON) {
            res.chunks.push_back(cur);
            cur = ps;
          } else {
            cur = uni::strip(cur + U" " + ps);
          }
        }
      }
      if (!cur.empty()) res.chunks.push_back(cur);
      res.phonemes = py::join(res.chunks, U" | ");
    }
    int comma = vocab_id(U',').value_or(-1);
    for (const U32& c : res.chunks) {
      std::vector<int> ids = {0};
      for (char32_t ch : c) {
        if (auto id = vocab_id(ch)) ids.push_back(*id);
        else if ((ch == U'(' || ch == U')') && comma >= 0) ids.push_back(comma);
      }
      ids.push_back(END_TOKEN);
      ids.push_back(0);
      res.tokens.push_back(std::move(ids));
    }
    return res;
  }
};

Frontend::Frontend(const std::string& ktf_path) : impl_(new Impl(ktf_path)) {}
Frontend::~Frontend() = default;
FeResult Frontend::operator()(U32V text) { return impl_->run(text); }
FeResult Frontend::operator()(std::string_view utf8) { return impl_->run(from_utf8(utf8)); }
U32 Frontend::normalize(U32V text) const { return impl_->norm(text); }

}  // namespace kt::fe
