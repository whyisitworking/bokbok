// Derived from KittenTTS tts_norm.py (Copyright KittenML, Apache-2.0). Changed: ported to C++.
// See THIRD_PARTY_NOTICES.md.
// Line-by-line port of tts_norm.py (see its docstring for why each rule exists). Python ints here are
// carried as ASCII digit strings so arbitrarily long numbers behave as in Python; num2words goes
// through n2w (which fails exactly where num2words raises). Where the Python itself would raise
// (num2words(..., to="ordinal") on a 307-digit number, int("."), ...), the match is left unchanged.
#include "tts_norm.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "num2words.h"
#include "pystr.h"
#include "regex.h"

namespace kt::fe {
namespace {

// Not in the Python: runs of more than MAX_RUN characters without whitespace get a space every MAX_RUN, because
// misaki's time for a word grows with about the cube of its length.
constexpr size_t MAX_RUN = 80;
U32 break_long_runs(U32V text) {
  U32 out;
  out.reserve(text.size() + text.size() / MAX_RUN);
  size_t run = 0;
  for (char32_t c : text) {
    if (uni::is_space(c)) {
      run = 0;
    } else if (++run > MAX_RUN) {
      out.push_back(U' ');
      run = 1;
    }
    out.push_back(c);
  }
  return out;
}

struct BadInt {};

// int(s) for a string of Unicode decimal digits (what \d matched): canonical ASCII digits
std::string pyint(U32V s) {
  std::string out;
  for (char32_t c : s) {
    int v = uni::is_decimal(c) ? uni::digit_value(c) : -1;
    if (v < 0) throw BadInt{};
    out.push_back((char)('0' + v));
  }
  if (out.empty()) throw BadInt{};
  size_t z = 0;
  while (z + 1 < out.size() && out[z] == '0') ++z;
  return out.substr(z);
}
// value of a canonical digit string, saturating
long long ival(const std::string& d) {
  if (d.size() > 15) return (long long)4e18;
  return std::stoll(d);
}
std::string istr(long long v) { return std::to_string(v); }

U32 S(const std::string& s) { return from_utf8(s); }

U32 card(const std::string& n) {  // _card: num2words(n), or str(n) if it raises
  std::string out;
  if (n2w::cardinal(n, &out)) return S(out);
  return S(n[0] == '+' ? n.substr(1) : n);
}
U32 ordinal(const std::string& n) {  // num2words(n, to="ordinal"): raises -> BadInt
  std::string out;
  if (!n2w::ordinal(n, &out)) throw BadInt{};
  return S(out);
}
U32 year(const std::string& y) {  // _year
  long long v = ival(y);
  if ((1100 <= v && v <= 1999) || (2000 <= v && v <= 2099)) {
    std::string out;
    if (n2w::year(y, &out)) return S(out);
  }
  return card(y);
}

const char* const MONTHS[12] = {"January", "February", "March", "April", "May", "June", "July",
                                "August", "September", "October", "November", "December"};
const std::vector<std::pair<const char*, const char*>> UNITS = {
    {"km", "kilometres"}, {"mi", "miles"}, {"cm", "centimetres"}, {"mm", "millimetres"},
    {"kg", "kilograms"}, {"lb", "pounds"}, {"lbs", "pounds"}, {"oz", "ounces"},
    {"ml", "millilitres"}, {"l", "litres"}, {"ft", "feet"}, {"in", "inches"},
    {"hr", "hours"}, {"hrs", "hours"}, {"min", "minutes"}, {"mins", "minutes"},
    {"sec", "seconds"}, {"secs", "seconds"}, {"ms", "milliseconds"},
    {"gb", "gigabytes"}, {"mb", "megabytes"}, {"kb", "kilobytes"}, {"tb", "terabytes"},
    {"hz", "hertz"}, {"khz", "kilohertz"}, {"mhz", "megahertz"}, {"ghz", "gigahertz"},
    {"kw", "kilowatts"}, {"mph", "miles per hour"}, {"kph", "kilometres per hour"}};
const char* mag(char32_t c) {
  switch (c) {
    case U'k': return "thousand";
    case U'm': return "million";
    case U'b': return "billion";
    case U't': return "trillion";
  }
  return "";
}
const std::vector<std::pair<const char*, const char*>> ABBREV = {
    {"mr", "Mister"}, {"mrs", "Missus"}, {"ms", "Miss"}, {"dr", "Doctor"},
    {"prof", "Professor"}, {"rev", "Reverend"}, {"hon", "Honourable"},
    {"ext", "extension"}, {"approx", "approximately"}, {"vs", "versus"},
    {"est", "estimated"}, {"dept", "department"}, {"univ", "university"},
    {"fig", "figure"}, {"eq", "equation"}, {"ref", "reference"}, {"vol", "volume"},
    {"incl", "including"}, {"excl", "excluding"}, {"min", "minimum"},
    {"max", "maximum"}, {"avg", "average"}, {"mt", "mount"}, {"ft", "fort"},
    {"appt", "appointment"}, {"pp", "pages"}, {"jr", "Junior"}, {"sr", "Senior"},
    {"inc", "Incorporated"}, {"ltd", "Limited"}, {"corp", "Corporation"},
    {"mins", "minutes"}, {"hrs", "hours"}, {"wks", "weeks"}, {"yrs", "years"}};
// {**DAYS, **MONTHS_ABBR} in insertion order
const std::vector<std::pair<const char*, const char*>> DAYS_MONTHS = {
    {"Mon", "Monday"}, {"Tue", "Tuesday"}, {"Tues", "Tuesday"}, {"Wed", "Wednesday"},
    {"Weds", "Wednesday"}, {"Thu", "Thursday"}, {"Thur", "Thursday"}, {"Thurs", "Thursday"},
    {"Fri", "Friday"}, {"Sat", "Saturday"}, {"Sun", "Sunday"},
    {"Jan", "January"}, {"Feb", "February"}, {"Mar", "March"}, {"Apr", "April"}, {"Jun", "June"},
    {"Jul", "July"}, {"Aug", "August"}, {"Sep", "September"}, {"Sept", "September"},
    {"Oct", "October"}, {"Nov", "November"}, {"Dec", "December"}};
const std::vector<std::pair<const char*, const char*>> SYMBOLS = {
    {"%", " percent "}, {"&", " and "}, {"@", " at "}, {"+", " plus "}, {"=", " equals "},
    {"×", " times "}, {"÷", " divided by "}, {"<", " less than "}, {">", " greater than "},
    {"~", " about "}, {"°", " degrees "}, {"€", " euros "}, {"£", " pounds "}, {"¥", " yen "},
    {"©", " copyright "}, {"™", " trademark "}, {"§", " section "}};
const std::vector<std::pair<const char*, int>> ROMAN = {
    {"i", 1}, {"ii", 2}, {"iii", 3}, {"iv", 4}, {"v", 5}, {"vi", 6}, {"vii", 7},
    {"viii", 8}, {"ix", 9}, {"x", 10}, {"xi", 11}, {"xii", 12}};
const char* ROMAN_CTX =
    "(?:chapter|section|part|volume|book|act|phase|appendix|world war|type|class|figure|table|step|stage)";

// _decimal(tok)
U32 decimal(U32V tok_in) {
  U32 tok = py::replace(tok_in, U",", U"");
  bool any = false;
  for (char32_t c : tok) any |= uni::is_digit(c);
  if (!any) return tok;
  size_t dot = tok.find(U'.');
  if (dot != U32::npos) {
    U32 a = tok.substr(0, dot), b = tok.substr(dot + 1);
    U32 out = card(a.empty() ? std::string("0") : pyint(a)) + U" point ";
    for (size_t i = 0; i < b.size(); ++i) {
      if (i) out += U" ";
      out += card(pyint(U32V(b).substr(i, 1)));
    }
    return out;
  }
  return card(pyint(tok));
}

// Python float(amt) then int(num) / is_integer(), for _money's magnitude branch. float() accepts any
// Unicode decimal digits; parsing is exact and independent of the C locale.
bool float_parts(const U32& amt, std::string* int_digits, bool* is_integer) {
  std::string a;
  for (char32_t c : amt) {
    if (c == U'.') a.push_back('.');
    else if (uni::is_decimal(c) && uni::digit_value(c) >= 0) a.push_back((char)('0' + uni::digit_value(c)));
    else return false;
  }
  double x;
  if (!n2w::parse_decimal(a, &x) || !std::isfinite(x)) return false;
  *is_integer = x == std::trunc(x);
  char buf[400];
  std::snprintf(buf, sizeof buf, "%.0f", std::trunc(x));  // an integer: no decimal point, locale-free
  *int_digits = buf;
  return true;
}

}  // namespace

struct TtsNorm::Impl {
  Regex link{R"(https?://\S+|www\.\S+)"};
  Regex email{R"(\b[\w.+-]+@[\w-]+\.[\w.]+\b)"};
  Regex eg{R"(\be\.\s?g\.)", Regex::IGNORECASE}, ie{R"(\bi\.\s?e\.)", Regex::IGNORECASE};
  Regex etc{R"(\betc\.)", Regex::IGNORECASE}, vs{R"(\bvs\.?\b)", Regex::IGNORECASE};
  Regex iso{R"(\b(\d{4})-(\d{1,2})-(\d{1,2})\b)"};
  Regex slash{R"(\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b)"};
  Regex month_date;
  Regex times{R"(\b(\d{1,2}):(\d{2})(?:\s*([ap]\.?m\.?))?)", Regex::IGNORECASE};
  Regex bare_hour{R"(\b(\d{1,2})\s*([ap])\.?m\.?(?![a-z]))", Regex::IGNORECASE};
  Regex phones{R"(\b(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]?\d{0,4}\b)"};
  Regex nondigit{R"(\D)"};
  Regex money{R"(\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?([KkMmBbTt])\b)?)"};
  Regex magnitudes{R"(\b(\d[\d,]*(?:\.\d+)?)\s*([KMBT])\b)"};
  Regex fractions{R"(\b(\d{1,3})/(\d{1,3})\b)"};
  Regex versions{R"(\b(\d+)\.(\d+)\.(\d+)\b)"};
  Regex units, deg{R"(([-−]?[\d.]+)\s?°\s?([CF])\b)"};
  Regex st1{R"(\bSt\.\s+(?=[A-Z]))"}, st2{R"(\bSt\.(?=\s*$))"}, st3{R"(\bSt\.(?=\s*["'\)]))"},
      st4{R"(\bSt\.(?!\s+[A-Z]))"}, ave{R"(\bAve\.)"}, rd{R"(\bRd\.)"}, blvd{R"(\bBlvd\.)"},
      no{R"(\bNo\.\s*(?=\d))"}, nos{R"(\bNos\.\s*(?=\d))"};
  std::vector<std::pair<Regex, U32>> days_months, abbrev;
  Regex romans;
  Regex ordinals{R"(\b(\d+)(?:st|nd|rd|th)\b)", Regex::IGNORECASE};
  Regex ranges{R"(\b(\d+)\s?[-–—]\s?(\d+)\b)"};
  Regex minus{R"((?<![\w.])[-−](\d))"};
  Regex number{R"(\b\d[\d,]*(?:\.\d+)?\b)"}, four{R"(\d{4})"};
  Regex junk{R"([_*`^|\\/\[\]{}<>])"}, sp_punct{R"(\s+([.,!?;]))"}, punct_sp{R"(([.,!?;])(?=[^\s"',.!?;]))"},
      multi_sp{R"(\s{2,})"};

  Impl() {
    std::string mpat = "\\b(";
    for (int i = 0; i < 12; ++i) mpat += std::string(i ? "|" : "") + MONTHS[i];
    month_date = Regex(mpat + ")\\s+(\\d{1,2}),?\\s+(\\d{4})\\b", Regex::IGNORECASE);
    std::vector<std::string> keys;
    for (auto& u : UNITS) keys.push_back(u.first);
    std::stable_sort(keys.begin(), keys.end(), [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
    std::string upat = "\\b(\\d[\\d,]*(?:\\.\\d+)?)\\s?(";
    for (size_t i = 0; i < keys.size(); ++i) upat += (i ? "|" : "") + keys[i];
    units = Regex(upat + ")\\b", Regex::IGNORECASE);
    for (auto& kv : DAYS_MONTHS) days_months.emplace_back(Regex(std::string("\\b") + kv.first + "\\."), S(kv.second));
    for (auto& kv : ABBREV) abbrev.emplace_back(Regex(std::string("\\b") + kv.first + "\\.", Regex::IGNORECASE), S(kv.second));
    romans = Regex(std::string("\\b(") + ROMAN_CTX + ")\\s+([IVX]{1,4})\\b", Regex::IGNORECASE);
  }

  // re.sub with a callback; a callback that hits a Python-raising case keeps the match unchanged
  static U32 sub(const Regex& r, const U32& s, const std::function<U32(const Match&)>& f) {
    return r.sub(s, [&](const Match& m) -> U32 {
      try {
        return f(m);
      } catch (const BadInt&) {
        return m.group(s);
      }
    });
  }

  static U32 keep_final_dot(const U32& s, const Match& m, const U32& out) {
    U32 g = m.group(s);
    if (!py::endswith(g, U".")) return out;
    U32V rest = U32V(s).substr(m.end());
    U32 rs = uni::strip(rest);
    if (rs.empty() || (!rest.empty() && uni::is_space(rest[0]) && uni::is_upper(U32V(rs).substr(0, 1))))
      return out + U".";
    return out;
  }

  U32 dates(U32 s) const {
    s = sub(iso, s, [&](const Match& m) -> U32 {
      std::string y = pyint(m.group(s, 1)), mo = pyint(m.group(s, 2)), d = pyint(m.group(s, 3));
      long long mv = ival(mo), dv = ival(d);
      if (!(1 <= mv && mv <= 12 && 1 <= dv && dv <= 31)) return m.group(s);
      return S(MONTHS[mv - 1]) + U" " + ordinal(d) + U", " + year(y);
    });
    s = sub(slash, s, [&](const Match& m) -> U32 {
      long long a = ival(pyint(m.group(s, 1))), b = ival(pyint(m.group(s, 2))), y = ival(pyint(m.group(s, 3)));
      if (!(1 <= a && a <= 12 && 1 <= b && b <= 31)) return m.group(s);
      if (y < 100) y += y < 50 ? 2000 : 1900;
      return S(MONTHS[a - 1]) + U" " + ordinal(istr(b)) + U", " + year(istr(y));
    });
    s = sub(month_date, s, [&](const Match& m) -> U32 {
      return m.group(s, 1) + U" " + ordinal(pyint(m.group(s, 2))) + U", " + year(pyint(m.group(s, 3)));
    });
    return s;
  }

  U32 do_times(const U32& s) const {
    return sub(times, s, [&](const Match& m) -> U32 {
      long long h = ival(pyint(m.group(s, 1))), mi = ival(pyint(m.group(s, 2)));
      U32 ampm = m.has(3) ? uni::lower(m.group(s, 3)) : U32();
      if (h > 23 || mi > 59) return m.group(s);
      U32 suffix;
      if (!ampm.empty()) suffix = py::startswith(ampm, U"a") ? U" AM" : U" PM";
      else if (h == 0) h = 12, suffix = U" AM";
      U32 spoken;
      if (mi == 0) {
        spoken = suffix.empty() ? card(istr(h)) + U" o'clock" : card(istr(h <= 12 ? h : h - 12));
      } else if (mi < 10) {
        spoken = card(istr((h <= 12 || suffix.empty()) ? h : h - 12)) + U" oh " + card(istr(mi));
      } else {
        spoken = card(istr((h <= 12 || suffix.empty()) ? h : h - 12)) + U" " + card(istr(mi));
      }
      return keep_final_dot(s, m, spoken + suffix);
    });
  }

  U32 do_bare_hour(const U32& s) const {
    return sub(bare_hour, s, [&](const Match& m) -> U32 {
      long long h = ival(pyint(m.group(s, 1)));
      if (!(1 <= h && h <= 12)) return m.group(s);
      bool am = py::startswith(uni::lower(m.group(s, 2)), U"a");
      return keep_final_dot(s, m, card(istr(h)) + (am ? U" AM" : U" PM"));
    });
  }

  U32 do_phones(const U32& s) const {
    return sub(phones, s, [&](const Match& m) -> U32 {
      U32 g = m.group(s);
      U32 digits = nondigit.sub(g, U"");
      size_t n = digits.size();
      if (!(7 <= n && n <= 11)) return g;
      std::vector<U32> groups;
      size_t i = 0;
      if (n == 11 && digits[0] == U'1') {
        groups.push_back(U"one");
        i = 1;
      }
      for (auto ab : {std::make_pair(i, i + 3), std::make_pair(i + 3, i + 6), std::make_pair(i + 6, n)}) {
        if (ab.first < n) {
          std::vector<U32> words;
          for (size_t k = ab.first; k < std::min(ab.second, n); ++k) words.push_back(card(pyint(U32V(digits).substr(k, 1))));
          groups.push_back(py::join(words, U" "));
        }
      }
      std::vector<U32> keep;
      for (auto& g2 : groups)
        if (!g2.empty()) keep.push_back(g2);
      return py::join(keep, U", ");
    });
  }

  U32 do_money(const U32& s) const {
    return sub(money, s, [&](const Match& m) -> U32 {
      U32 amt = py::replace(m.group(s, 1), U",", U"");
      U32 suf = m.has(2) ? uni::lower(m.group(s, 2)) : U32();
      if (!suf.empty()) {
        U32 whole;
        if (py::contains(amt, U'.')) {
          std::string idig;
          bool is_int;
          if (!float_parts(amt, &idig, &is_int)) throw BadInt{};
          if (is_int) {
            whole = card(idig);
          } else {
            whole = card(idig) + U" point ";
            U32 frac = py::split(amt, U'.')[1];
            for (size_t k = 0; k < frac.size(); ++k) whole += (k ? U" " : U"") + card(pyint(U32V(frac).substr(k, 1)));
          }
        } else {
          whole = card(pyint(amt));
        }
        return whole + U" " + S(mag(suf[0])) + U" dollars";
      }
      if (py::contains(amt, U'.')) {
        size_t dot = amt.find(U'.');
        U32 d = amt.substr(0, dot), c = (amt.substr(dot + 1) + U"00").substr(0, 2);
        std::string dd = pyint(d), cc = pyint(c);
        U32 dollars = card(dd) + U" dollar" + (dd == "1" ? U"" : U"s");
        if (cc != "0") return dollars + U" and " + card(cc) + U" cent" + (cc == "1" ? U"" : U"s");
        return dollars;
      }
      std::string a = pyint(amt);
      return card(a) + U" dollar" + (a == "1" ? U"" : U"s");
    });
  }

  U32 normalize(U32V text) const {
    U32 s = uni::nfkc(text);
    s = py::replace(s, U"\u2019", U"'");
    s = py::replace(s, U"\u2018", U"'");
    s = py::replace(s, U"\u201c", U"\"");
    s = py::replace(s, U"\u201d", U"\"");
    s = py::replace(s, U"\u2014", U" - ");
    s = py::replace(s, U"\u2013", U"-");
    s = py::replace(s, U"\u2026", U"...");
    s = link.sub(s, U" link ");
    s = email.sub(s, U" email address ");
    s = break_long_runs(s);  // after the links, which may be long, and after NFKC, which makes text longer
    s = eg.sub(s, U"for example,");
    s = ie.sub(s, U"that is,");
    s = etc.sub(s, U"etcetera");
    s = vs.sub(s, U"versus");
    s = dates(s);
    s = do_times(s);
    s = do_bare_hour(s);
    s = do_phones(s);
    s = do_money(s);
    s = sub(versions, s, [&](const Match& m) -> U32 {
      return card(pyint(m.group(s, 1))) + U" point " + card(pyint(m.group(s, 2))) + U" point " + card(pyint(m.group(s, 3)));
    });
    s = sub(fractions, s, [&](const Match& m) -> U32 {
      long long a = ival(pyint(m.group(s, 1))), b = ival(pyint(m.group(s, 2)));
      if (a == 1 && b == 2) return U"a half";
      if (a == 1 && b == 3) return U"a third";
      if (a == 2 && b == 3) return U"two thirds";
      if (a == 1 && b == 4) return U"a quarter";
      if (a == 3 && b == 4) return U"three quarters";
      if (a == 1 && b == 8) return U"an eighth";
      if (b == 0) return m.group(s);
      return card(istr(a)) + U" " + ordinal(istr(b)) + (a != 1 ? U"s" : U"");
    });
    s = sub(magnitudes, s, [&](const Match& m) -> U32 {
      return decimal(m.group(s, 1)) + U" " + S(mag(uni::lower(m.group(s, 2))[0]));
    });
    s = sub(units, s, [&](const Match& m) -> U32 {
      U32 n = m.group(s, 1);
      std::string unit = to_utf8(uni::lower(m.group(s, 2)));
      U32 val = decimal(n);
      U32 word;
      for (auto& u : UNITS)
        if (unit == u.first) word = S(u.second);
      U32 nn = py::replace(n, U",", U"");
      if (nn == U"1" || nn == U"1.0") word = uni::rstrip(word, U"s");
      return val + U" " + word;
    });
    s = sub(deg, s, [&](const Match& m) -> U32 {
      U32 raw = m.group(s, 1);
      U32 unit = uni::upper(m.group(s, 2));
      bool neg = raw[0] == U'-' || raw[0] == U'\u2212';
      U32 val = decimal(neg ? U32V(raw).substr(1) : U32V(raw));
      return (neg ? U32(U"minus ") : U32()) + val + U" degrees " + (unit == U"C" ? U"Celsius" : U"Fahrenheit");
    });
    // _abbrev
    s = st1.sub(s, U"Saint ");
    s = st2.sub(s, U"Street.");
    s = st3.sub(s, U"Street.");
    s = st4.sub(s, U"Street");
    s = ave.sub(s, U"Avenue");
    s = rd.sub(s, U"Road");
    s = blvd.sub(s, U"Boulevard");
    s = no.sub(s, U"number ");
    s = nos.sub(s, U"numbers ");
    for (auto& kv : days_months) s = kv.first.sub(s, kv.second);
    for (auto& kv : abbrev) s = kv.first.sub(s, kv.second);
    s = sub(romans, s, [&](const Match& m) -> U32 {
      std::string r = to_utf8(uni::lower(m.group(s, 2)));
      for (auto& kv : ROMAN)
        if (r == kv.first) return m.group(s, 1) + U" " + card(istr(kv.second));
      return m.group(s);
    });
    s = sub(ordinals, s, [&](const Match& m) -> U32 { return ordinal(pyint(m.group(s, 1))); });
    s = sub(ranges, s, [&](const Match& m) -> U32 {
      return card(pyint(m.group(s, 1))) + U" to " + card(pyint(m.group(s, 2)));
    });
    for (auto& kv : SYMBOLS) s = py::replace(s, S(kv.first), S(kv.second));
    // _numbers
    s = minus.sub(s, U"minus \\1");
    s = sub(number, s, [&](const Match& m) -> U32 {
      U32 tok = m.group(s);
      if (!py::contains(tok, U',') && four.fullmatch(tok)) {
        std::string y = pyint(tok);
        long long v = ival(y);
        if (1100 <= v && v <= 2099) return year(y);
      }
      return decimal(tok);
    });
    s = py::replace(s, U":", U",");
    s = junk.sub(s, U" ");
    s = sp_punct.sub(s, U"\\1");
    s = punct_sp.sub(s, U"\\1 ");
    s = multi_sp.sub(s, U" ");
    return uni::strip(s);
  }
};

TtsNorm::TtsNorm() : impl_(new Impl()) {}
TtsNorm::~TtsNorm() { delete impl_; }
U32 TtsNorm::operator()(U32V text) const { return impl_->normalize(text); }

}  // namespace kt::fe
