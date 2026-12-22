// Derived from spaCy 3.8 and thinc (Copyright ExplosionAI GmbH, spaCy GmbH, Matthew Honnibal; MIT).
// Changed: ported to C++. See THIRD_PARTY_NOTICES.md and licenses/MIT-spaCy.txt.
// See spacy.h. The tokenizer follows spacy/tokenizer.pyx (3.8) line by line: whitespace chunking in
// _tokenize_affixes, _split_affixes, _attach_tokens, then _apply_special_cases (a phrase matcher over
// the special cases that contain affixes, infixes or spaces). spaCy's tokenization cache is left out:
// it only ever returns what recomputation would.
//
// The tagger: tok2vec = MultiHashEmbed(NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE; 96 wide) ->
// Maxout(96, pieces 3) + LayerNorm, then 4 x residual(window 1 -> Maxout + LayerNorm) run over the
// sequence padded with 4 zero rows on each side (thinc's with_array(pad=4)); tagger = Linear(50, 96)
// and argmax. Sums are accumulated in double; numpy's float32 BLAS differs in the last bits, which
// can only matter for a near-tie between two tags.
#include "spacy.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

#include "../common.h"
#include "dot.h"

namespace kt::fe {

uint64_t murmur64a(const void* key, size_t len, uint64_t seed) {
  const uint64_t m = 0xc6a4a7935bd1e995ULL;
  const int r = 47;
  uint64_t h = seed ^ ((uint64_t)len * m);
  const auto* p = static_cast<const unsigned char*>(key);
  size_t nblocks = len / 8;
  for (size_t i = 0; i < nblocks; ++i) {
    uint64_t k;
    std::memcpy(&k, p + 8 * i, 8);
    k *= m;
    k ^= k >> r;
    k *= m;
    h ^= k;
    h *= m;
  }
  const unsigned char* t = p + 8 * nblocks;
  switch (len & 7) {
    case 7: h ^= (uint64_t)t[6] << 48; [[fallthrough]];
    case 6: h ^= (uint64_t)t[5] << 40; [[fallthrough]];
    case 5: h ^= (uint64_t)t[4] << 32; [[fallthrough]];
    case 4: h ^= (uint64_t)t[3] << 24; [[fallthrough]];
    case 3: h ^= (uint64_t)t[2] << 16; [[fallthrough]];
    case 2: h ^= (uint64_t)t[1] << 8; [[fallthrough]];
    case 1: h ^= (uint64_t)t[0]; h *= m;
  }
  h ^= h >> r;
  h *= m;
  h ^= h >> r;
  return h;
}

static inline uint64_t fmix64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return k;
}

void murmur3_x86_128_u64(uint64_t val, uint32_t seed, uint32_t out[4]) {
  // thinc/backends/numpy_ops.pyx MurmurHash3_x86_128_uint64: despite the name, MurmurHash3_x64_128 of
  // the key's 8 bytes (a single tail word)
  uint64_t h1 = val;
  h1 *= 0x87c37b91114253d5ULL;
  h1 = (h1 << 31) | (h1 >> 33);
  h1 *= 0x4cf5ad432745937fULL;
  h1 ^= seed;
  h1 ^= 8;
  uint64_t h2 = seed;
  h2 ^= 8;
  h1 += h2;
  h2 += h1;
  h1 = fmix64(h1);
  h2 = fmix64(h2);
  h1 += h2;
  h2 += h1;
  out[0] = (uint32_t)h1;
  out[1] = (uint32_t)(h1 >> 32);
  out[2] = (uint32_t)h2;
  out[3] = (uint32_t)(h2 >> 32);
}

U32 word_shape(U32V s) {
  if (s.size() >= 100) return U"LONG";
  U32 shape;
  char32_t last = 0;
  bool have_last = false;
  int seq = 0;
  for (char32_t c : s) {
    char32_t sc;
    if (uni::is_alpha(c)) sc = uni::is_upper(c) ? U'X' : U'x';
    else if (uni::is_digit(c)) sc = U'd';
    else sc = c;
    if (have_last && sc == last) {
      ++seq;
    } else {
      seq = 0;
      last = sc;
      have_last = true;
    }
    if (seq < 4) shape.push_back(sc);
  }
  return shape;
}

// ------------------------------------------------------------------------------------------------
// Tokenizer

SpacyTokenizer::SpacyTokenizer(const FeData& d) {
  const Weights& w = d.w();
  prefix_ = Regex(w.raw("spacy.prefix_search"));
  suffix_ = Regex(w.raw("spacy.suffix_search"));
  infix_ = Regex(w.raw("spacy.infix_finditer"));
  url_ = Regex(w.raw("spacy.url_match"));
  StrTable rules = d.table("spacy.rules");
  std::vector<U32> keys;
  for (uint32_t i = 0; i < rules.size(); ++i) {
    U32 key = from_utf8(rules.key(i));
    std::vector<SpToken> toks;
    std::string_view v = rules.value(i);
    size_t p = 0;
    while (p <= v.size()) {
      size_t q = v.find('\x1d', p);
      if (q == std::string_view::npos) q = v.size();
      std::string_view tok = v.substr(p, q - p);
      size_t f = tok.find('\x1f');
      KT_CHECK(f != std::string_view::npos, "bad tokenizer rule");
      SpToken t;
      t.text = from_utf8(tok.substr(0, f));
      t.norm = from_utf8(tok.substr(f + 1));
      toks.push_back(std::move(t));
      p = q + 1;
    }
    specials_[key] = std::move(toks);
    keys.push_back(key);
  }
  // add_special_case: only rules the fast path can miss go into the phrase matcher
  std::sort(keys.begin(), keys.end());
  for (const U32& s : keys) {
    if (!(find_prefix(s) || !infix_.finditer(s).empty() || find_suffix(s) || s.find(U' ') != U32::npos))
      continue;
    std::vector<SpToken> toks;
    tokenize_affixes(s, false, toks);
    std::vector<U32> orths;
    for (auto& t : toks) orths.push_back(t.text);
    if (orths.empty()) continue;
    by_first_[orths[0]].push_back((int)patterns_.size());
    patterns_.push_back(std::move(orths));
  }
}

const std::vector<SpToken>* SpacyTokenizer::special(U32V s) const {
  auto it = specials_.find(U32(s));
  return it == specials_.end() ? nullptr : &it->second;
}

size_t SpacyTokenizer::find_prefix(U32V s) const {
  Match m = prefix_.search(s);
  return m ? (size_t)(m.end() - m.start()) : 0;
}

size_t SpacyTokenizer::find_suffix(U32V s) const {
  Match m = suffix_.search(s);
  return m ? (size_t)(m.end() - m.start()) : 0;
}

static SpToken lex(U32V s) {
  SpToken t;
  t.text = U32(s);
  return t;
}

void SpacyTokenizer::tokenize_chunk(U32V span, bool specials, std::vector<SpToken>& doc) const {
  if (specials) {
    if (const auto* sp = special(span)) {
      doc.insert(doc.end(), sp->begin(), sp->end());
      return;
    }
  }
  // _split_affixes
  std::vector<U32> prefixes, suffixes;
  U32 str(span);
  size_t last_size = 0;
  while (!str.empty() && str.size() != last_size) {
    if (specials && special(str)) break;
    last_size = str.size();
    size_t pre_len = find_prefix(str);
    U32 minus_pre;
    if (pre_len != 0) {
      minus_pre = str.substr(pre_len);
      if (!minus_pre.empty() && specials && special(minus_pre)) {
        prefixes.push_back(str.substr(0, pre_len));
        str = minus_pre;
        break;
      }
    }
    size_t suf_len = find_suffix(U32V(str).substr(pre_len));
    U32 minus_suf;
    if (suf_len != 0) {
      minus_suf = str.substr(0, str.size() - suf_len);
      if (!minus_suf.empty() && specials && special(minus_suf)) {
        suffixes.push_back(str.substr(str.size() - suf_len));
        str = minus_suf;
        break;
      }
    }
    if (pre_len && suf_len && pre_len + suf_len <= str.size()) {
      prefixes.push_back(str.substr(0, pre_len));
      suffixes.push_back(str.substr(str.size() - suf_len));
      str = str.substr(pre_len, str.size() - pre_len - suf_len);
    } else if (pre_len) {
      prefixes.push_back(str.substr(0, pre_len));
      str = minus_pre;
    } else if (suf_len) {
      suffixes.push_back(str.substr(str.size() - suf_len));
      str = minus_suf;
    }
  }
  // _attach_tokens
  for (auto& p : prefixes) doc.push_back(lex(p));
  if (!str.empty()) {
    const std::vector<SpToken>* sp = specials ? special(str) : nullptr;
    if (sp) {
      doc.insert(doc.end(), sp->begin(), sp->end());
    } else if (url_.match(str)) {
      doc.push_back(lex(str));
    } else {
      std::vector<Match> ms = infix_.finditer(str);
      if (ms.empty()) {
        doc.push_back(lex(str));
      } else {
        size_t start = 0;
        const size_t start_before_infixes = 0;
        for (const Match& m : ms) {
          size_t a = (size_t)m.start(), b = (size_t)m.end();
          if (a == start_before_infixes) continue;
          if (a != start) doc.push_back(lex(U32V(str).substr(start, a - start)));
          if (a != b) doc.push_back(lex(U32V(str).substr(a, b - a)));
          start = b;
        }
        if (start < str.size()) doc.push_back(lex(U32V(str).substr(start)));
      }
    }
  }
  for (auto it = suffixes.rbegin(); it != suffixes.rend(); ++it) doc.push_back(lex(*it));
}

void SpacyTokenizer::tokenize_affixes(U32V s, bool specials, std::vector<SpToken>& doc) const {
  size_t n = s.size();
  if (n == 0) return;
  size_t start = 0;
  bool in_ws = uni::is_space(s[0]);
  for (size_t i = 0; i < n; ++i) {
    char32_t uc = s[i];
    if (uni::is_space(uc) != in_ws) {
      if (start < i) tokenize_chunk(s.substr(start, i - start), specials, doc);
      if (uc == U' ') {
        // spaCy writes doc.c[doc.length - 1]; a leading ' ' only happens after a non-space chunk
        if (!doc.empty()) doc.back().spacy = true;
        start = i + 1;
      } else {
        start = i;
      }
      in_ws = !in_ws;
    }
  }
  if (start < n) {
    tokenize_chunk(s.substr(start), specials, doc);
    if (!doc.empty()) doc.back().spacy = s[n - 1] == U' ' && !in_ws;
  }
}

void SpacyTokenizer::apply_special_cases(U32V text, std::vector<SpToken>& doc) const {
  (void)text;
  struct Span { int start, end; };
  std::vector<Span> matches;
  int n = (int)doc.size();
  for (int i = 0; i < n; ++i) {
    auto it = by_first_.find(doc[i].text);
    if (it == by_first_.end()) continue;
    for (int pi : it->second) {
      const auto& pat = patterns_[pi];
      if (i + (int)pat.size() > n) continue;
      bool ok = true;
      for (size_t k = 1; k < pat.size(); ++k)
        if (doc[i + k].text != pat[k]) { ok = false; break; }
      if (ok) matches.push_back({i, i + (int)pat.size()});
    }
  }
  if (matches.empty()) return;
  // _filter_special_spans: longest first, then leftmost; keep spans whose first and last token are free
  std::sort(matches.begin(), matches.end(), [](const Span& a, const Span& b) {
    int la = a.end - a.start, lb = b.end - b.start;
    if (la != lb) return la > lb;
    return a.start < b.start;
  });
  std::set<int> seen;
  std::vector<Span> keep;
  for (const Span& m : matches) {
    if (!seen.count(m.start) && !seen.count(m.end - 1)) keep.push_back(m);
    for (int k = m.start; k < m.end; ++k) seen.insert(k);
  }
  std::sort(keep.begin(), keep.end(), [](const Span& a, const Span& b) { return a.start < b.start; });
  // _retokenize_special_spans: a span is replaced only if its text (with inner spaces) is a rule
  std::vector<SpToken> out;
  out.reserve(doc.size());
  size_t ki = 0;
  for (int i = 0; i < n;) {
    if (ki < keep.size() && keep[ki].start == i) {
      const Span& sp = keep[ki++];
      U32 txt;
      for (int k = sp.start; k < sp.end; ++k) {
        txt += doc[k].text;
        if (k + 1 < sp.end && doc[k].spacy) txt.push_back(U' ');
      }
      const std::vector<SpToken>* rule = special(txt);
      if (!rule) {
        for (int k = sp.start; k < sp.end; ++k) out.push_back(doc[k]);
      } else {
        bool final_spacy = doc[sp.end - 1].spacy;
        for (const SpToken& t : *rule) out.push_back(t);
        out.back().spacy = final_spacy;
      }
      i = sp.end;
    } else {
      out.push_back(doc[i++]);
    }
  }
  doc.swap(out);
}

std::vector<SpToken> SpacyTokenizer::operator()(U32V text) const {
  std::vector<SpToken> doc;
  tokenize_affixes(text, true, doc);
  apply_special_cases(text, doc);
  return doc;
}

// ------------------------------------------------------------------------------------------------
// Tagger

SpacyTagger::SpacyTagger(const FeData& d) {
  const Weights& w = d.w();
  symbols_ = d.table("spacy.symbols");
  norms_ = d.table("spacy.norm");
  base_norms_ = d.table("spacy.base_norms");
  std::string_view seeds = w.raw("t2v.seeds");
  KT_CHECK(seeds.size() == 24, "bad tok2vec seeds");
  for (int i = 0; i < 6; ++i) {
    std::memcpy(&seed_[i], seeds.data() + 4 * i, 4);
    const TensorRec& r = w.rec("t2v.embed" + std::to_string(i));
    KT_CHECK(r.kind == 0 && r.ndim == 2 && r.shape[1] == 96 && r.shape[0] > 0, "bad tok2vec embedding");
    nV_[i] = r.shape[0];
    E_[i] = w.f32("t2v.embed" + std::to_string(i), (size_t)r.shape[0] * 96);
  }
  for (int i = 0; i < 5; ++i) {
    std::string p = "t2v.mx" + std::to_string(i), l = "t2v.ln" + std::to_string(i);
    size_t nI = i == 0 ? 576 : 288;
    W_[i] = w.f32(p + ".W", 96 * 3 * nI);
    b_[i] = w.f32(p + ".b", 96 * 3);
    G_[i] = w.f32(l + ".G", 96);
    bn_[i] = w.f32(l + ".b", 96);
  }
  std::string_view lab = w.raw("tagger.labels");
  size_t p = 0;
  while (p <= lab.size()) {
    size_t q = lab.find('\n', p);
    if (q == std::string_view::npos) q = lab.size();
    labels_.emplace_back(lab.substr(p, q - p));
    p = q + 1;
  }
  KT_CHECK(labels_.size() == 50, "unexpected tagger labels");
  tW_ = w.f32("tagger.W", 50 * 96);
  tb_ = w.f32("tagger.b", 50);
}

uint64_t SpacyTagger::string_id(U32V s) const {
  if (s.empty()) return 0;
  std::string u = to_utf8(s);
  if (auto v = symbols_.get(u)) {
    KT_CHECK(v->size() == 8, "bad symbol table entry");
    uint64_t id;
    std::memcpy(&id, v->data(), 8);
    return id;
  }
  return murmur64a(u.data(), u.size(), 1);
}

std::vector<std::array<uint64_t, 6>> SpacyTagger::features(const std::vector<SpToken>& toks) const {
  std::vector<std::array<uint64_t, 6>> f(toks.size());
  for (size_t i = 0; i < toks.size(); ++i) {
    const U32& s = toks[i].text;
    uint64_t norm;
    if (!toks[i].norm.empty()) {
      norm = string_id(toks[i].norm);
    } else {
      // lexeme NORM: the lexeme_norm lookup table (keyed by string id), then BASE_NORMS, else lower()
      uint64_t key = string_id(s);
      char kb[8];
      for (int b = 0; b < 8; ++b) kb[b] = (char)(key >> (56 - 8 * b));  // big-endian, as written
      if (auto v = norms_.get(std::string_view(kb, 8))) norm = string_id(from_utf8(*v));
      else if (auto b = base_norms_.get(to_utf8(s))) norm = string_id(from_utf8(*b));
      else norm = string_id(uni::lower(s));
    }
    f[i][0] = norm;
    f[i][1] = string_id(U32V(s).substr(0, 1));
    f[i][2] = string_id(U32V(s).substr(s.size() >= 3 ? s.size() - 3 : 0));
    f[i][3] = string_id(word_shape(s));
    f[i][4] = toks[i].spacy ? 1 : 0;
    f[i][5] = uni::is_space(U32V(s)) ? 1 : 0;
  }
  return f;
}

namespace {
// Y[t] = LayerNorm(maxout(W X[t] + b)) for T rows; W [96][3][nI].
void maxout_ln(const float* W, const float* b, const float* G, const float* bn, const float* X, int T, int nI,
               float* Y) {
  std::vector<float> best((size_t)T * 96);
  for (int t = 0; t < T; ++t)
    for (int o = 0; o < 96; o += 2) {
      float d[6];  // pieces of outputs o and o + 1
      dot_rows<6>(W + (size_t)o * 3 * nI, nI, X + (size_t)t * nI, nI, d);
      for (int q = 0; q < 2; ++q) {
        float m = d[3 * q] + b[(o + q) * 3];
        for (int p = 1; p < 3; ++p) m = std::max(m, d[3 * q + p] + b[(o + q) * 3 + p]);  // first wins ties
        best[(size_t)t * 96 + o + q] = m;
      }
    }
  for (int t = 0; t < T; ++t) {
    const float* v = best.data() + (size_t)t * 96;
    double mu = 0;
    for (int o = 0; o < 96; ++o) mu += v[o];
    mu /= 96;
    double var = 0;
    for (int o = 0; o < 96; ++o) var += (v[o] - mu) * (v[o] - mu);
    var = var / 96 + 1e-8;
    float rs = (float)std::pow((float)var, -0.5);
    float* y = Y + (size_t)t * 96;
    for (int o = 0; o < 96; ++o) y[o] = (float)((v[o] - (float)mu) * rs) * G[o] + bn[o];
  }
}
}  // namespace

void SpacyTagger::forward(const std::vector<SpToken>& toks, std::vector<float>* t2v,
                          std::vector<float>* logits) const {
  const int N = (int)toks.size();
  auto f = features(toks);
  std::vector<float> emb((size_t)N * 576), x((size_t)N * 96);
  for (int i = 0; i < N; ++i) {
    for (int a = 0; a < 6; ++a) {
      uint32_t h[4];
      murmur3_x86_128_u64(f[i][a], seed_[a], h);
      float* e = emb.data() + (size_t)i * 576 + 96 * a;
      for (int c = 0; c < 96; ++c) e[c] = 0;
      for (int k = 0; k < 4; ++k) {
        const float* row = E_[a] + (size_t)(h[k] % nV_[a]) * 96;
        for (int c = 0; c < 96; ++c) e[c] += row[c];
      }
    }
  }
  maxout_ln(W_[0], b_[0], G_[0], bn_[0], emb.data(), N, 576, x.data());
  // encoder over [4 zero rows | tokens | 4 zero rows]
  const int P = 4, T = N + 2 * P;
  std::vector<float> X((size_t)T * 96, 0.f), Y((size_t)T * 96), win((size_t)T * 288);
  std::copy(x.begin(), x.end(), X.begin() + (size_t)P * 96);
  for (int l = 1; l <= 4; ++l) {
    for (int t = 0; t < T; ++t)
      for (int k = 0; k < 3; ++k) {
        int src = t + k - 1;
        float* dst = win.data() + (size_t)t * 288 + 96 * k;
        if (src < 0 || src >= T) std::fill(dst, dst + 96, 0.f);
        else std::copy(X.begin() + (size_t)src * 96, X.begin() + (size_t)(src + 1) * 96, dst);
      }
    maxout_ln(W_[l], b_[l], G_[l], bn_[l], win.data(), T, 288, Y.data());
    for (size_t k = 0; k < X.size(); ++k) X[k] = X[k] + Y[k];
  }
  if (t2v) t2v->assign(X.begin() + (size_t)P * 96, X.begin() + (size_t)(P + N) * 96);
  if (logits) {
    logits->assign((size_t)N * 50, 0.f);
    for (int i = 0; i < N; ++i) {
      const float* h = X.data() + (size_t)(P + i) * 96;
      matvec_rows(tW_, tb_, 50, 96, h, logits->data() + (size_t)i * 50);
    }
  }
}

std::vector<std::string> SpacyTagger::operator()(const std::vector<SpToken>& toks) const {
  std::vector<float> lg;
  forward(toks, nullptr, &lg);
  std::vector<std::string> tags(toks.size());
  for (size_t i = 0; i < toks.size(); ++i) {
    const float* r = lg.data() + i * 50;
    int best = 0;
    for (int o = 1; o < 50; ++o)
      if (r[o] > r[best]) best = o;
    tags[i] = labels_[best];
  }
  return tags;
}

}  // namespace kt::fe
