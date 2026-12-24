// See num2words.h. Everything here is plain integer arithmetic, so results are the same on every
// platform: decimal <-> double conversion is done exactly with a small bignum rather than with
// strtod / to_chars, which depend on the locale or on the C++ library version.
#include "num2words.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bb::fe::n2w {
namespace {

// ------------------------------------------------------------------ words

constexpr const char* kOnes[20] = {"zero",    "one",     "two",       "three",    "four",
                                   "five",    "six",     "seven",     "eight",    "nine",
                                   "ten",     "eleven",  "twelve",    "thirteen", "fourteen",
                                   "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
constexpr const char* kTens[10] = {"",      "",      "twenty",  "thirty", "forty",
                                   "fifty", "sixty", "seventy", "eighty", "ninety"};

// Largest accepted magnitude is 10**306 - 1, i.e. at most 306 digits / 102 groups of three.
constexpr size_t kMaxDigits = 306;

// Name of 10**(3*j + 3), j >= 1 (million, billion, ..., centillion).
std::string illion(int j) {
    static constexpr const char* kSmall[10] = {"",           "million",     "billion", "trillion",
                                               "quadrillion", "quintillion", "sextillion",
                                               "septillion",  "octillion",   "nonillion"};
    static constexpr const char* kUnitP[10] = {"",    "un",  "duo",  "tre",  "quattuor",
                                               "quin", "sex", "sept", "octo", "novem"};
    static constexpr const char* kTenP[10] = {"",           "dec",        "vigint",    "trigint",
                                              "quadragint", "quinquagint", "sexagint", "septuagint",
                                              "octogint",   "nonagint"};
    if (j < 10) return kSmall[j];
    if (j >= 100) return "centillion";
    return std::string(kUnitP[j % 10]) + kTenP[j / 10] + "illion";
}

void two_digits(int n, std::string& o) {  // 0 < n < 100
    if (n < 20) {
        o += kOnes[n];
        return;
    }
    o += kTens[n / 10];
    if (n % 10) {
        o += '-';
        o += kOnes[n % 10];
    }
}

void three_digits(int n, std::string& o) {  // 0 < n < 1000
    int h = n / 100, r = n % 100;
    if (h) {
        o += kOnes[h];
        o += " hundred";
        if (r) o += " and ";
    }
    if (r) two_digits(r, o);
}

// digits: no sign, no leading zeros, 1..306 chars.
std::string spell_digits(std::string_view digits) {
    if (digits == "0") return "zero";
    const size_t n = digits.size();
    const size_t ngroups = (n + 2) / 3;
    std::string o;
    size_t pos = 0;
    for (size_t gi = ngroups; gi-- > 0;) {
        size_t len = n - pos - gi * 3;  // digits in this group (1..3)
        int g = 0;
        for (size_t k = 0; k < len; ++k) g = g * 10 + (digits[pos + k] - '0');
        pos += len;
        if (!g) continue;
        if (!o.empty()) o += (gi == 0 && g < 100) ? " and " : ", ";
        three_digits(g, o);
        if (gi == 1) {
            o += " thousand";
        } else if (gi > 1) {
            o += ' ';
            o += illion(static_cast<int>(gi) - 1);
        }
    }
    return o;
}

std::string small_cardinal(int n) {  // 0 <= n < 1000
    if (n == 0) return "zero";
    std::string o;
    three_digits(n, o);
    return o;
}

// Parses an optional sign and digits; strips leading zeros (result "0" for zero).
bool parse_int(std::string_view s, bool* neg, std::string_view* mag) {
    *neg = false;
    if (!s.empty() && (s[0] == '-' || s[0] == '+')) {
        *neg = s[0] == '-';
        s.remove_prefix(1);
    }
    if (s.empty()) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    size_t z = 0;
    while (z + 1 < s.size() && s[z] == '0') ++z;
    *mag = s.substr(z);
    if (*mag == "0") *neg = false;
    return true;
}

std::string to_ordinal_words(std::string w) {
    size_t start = w.find_last_of(" -");
    start = (start == std::string::npos) ? 0 : start + 1;
    std::string last = w.substr(start);
    w.resize(start);
    static constexpr const char* kIrregular[][2] = {
        {"one", "first"}, {"two", "second"}, {"three", "third"}, {"five", "fifth"},
        {"eight", "eighth"}, {"nine", "ninth"}, {"twelve", "twelfth"}};
    for (auto& p : kIrregular)
        if (last == p[0]) return w + p[1];
    if (!last.empty() && last.back() == 'y') {
        last.pop_back();
        return w + last + "ieth";
    }
    return w + last + "th";
}

// ------------------------------------------------------------------ bignum (little-endian base 2^32)

using Big = std::vector<uint32_t>;

void trim(Big& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}

void mul_add_small(Big& a, uint32_t m, uint32_t add) {
    uint64_t carry = add;
    for (auto& d : a) {
        uint64_t t = static_cast<uint64_t>(d) * m + carry;
        d = static_cast<uint32_t>(t);
        carry = t >> 32;
    }
    if (carry) a.push_back(static_cast<uint32_t>(carry));
}

Big from_u64(uint64_t v) {
    Big a;
    while (v) {
        a.push_back(static_cast<uint32_t>(v));
        v >>= 32;
    }
    return a;
}

Big from_decimal(std::string_view digits) {
    Big a;
    size_t i = 0;
    while (i < digits.size()) {
        uint32_t chunk = 0, mul = 1;
        for (int k = 0; k < 9 && i < digits.size(); ++k, ++i) {
            chunk = chunk * 10 + (digits[i] - '0');
            mul *= 10;
        }
        mul_add_small(a, mul, chunk);
    }
    trim(a);
    return a;
}

void mul_pow(Big& a, uint32_t base, int e) {  // a *= base**e
    // largest power of base fitting in 32 bits
    uint32_t chunk = 1;
    int chunk_e = 0;
    while (static_cast<uint64_t>(chunk) * base <= 0xFFFFFFFFu) {
        chunk *= base;
        ++chunk_e;
    }
    for (; e >= chunk_e; e -= chunk_e) mul_add_small(a, chunk, 0);
    uint32_t rest = 1;
    for (; e > 0; --e) rest *= base;
    if (rest != 1) mul_add_small(a, rest, 0);
}

int bit_length(const Big& a) {
    if (a.empty()) return 0;
    uint32_t top = a.back();
    int b = 0;
    while (top) {
        ++b;
        top >>= 1;
    }
    return static_cast<int>(a.size() - 1) * 32 + b;
}

Big shl(const Big& a, int s) {
    if (a.empty()) return a;
    Big r(static_cast<size_t>(s / 32), 0);
    int bs = s % 32;
    uint32_t carry = 0;
    for (uint32_t d : a) {
        r.push_back(bs ? ((d << bs) | carry) : d);
        carry = bs ? (d >> (32 - bs)) : 0;
    }
    if (carry) r.push_back(carry);
    return r;
}

int cmp(const Big& a, const Big& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

void sub_in_place(Big& a, const Big& b) {  // a -= b, a >= b
    int64_t borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        int64_t t = static_cast<int64_t>(a[i]) - (i < b.size() ? b[i] : 0) - borrow;
        borrow = t < 0;
        a[i] = static_cast<uint32_t>(t + (borrow ? (int64_t{1} << 32) : 0));
    }
    trim(a);
}

std::string to_decimal(Big a) {
    if (a.empty()) return "0";
    std::vector<uint32_t> chunks;  // base 1e9, little-endian
    while (!a.empty()) {
        uint64_t rem = 0;
        for (size_t i = a.size(); i-- > 0;) {
            uint64_t cur = (rem << 32) | a[i];
            a[i] = static_cast<uint32_t>(cur / 1000000000u);
            rem = cur % 1000000000u;
        }
        trim(a);
        chunks.push_back(static_cast<uint32_t>(rem));
    }
    std::string s = std::to_string(chunks.back());
    for (size_t i = chunks.size() - 1; i-- > 0;) {
        std::string c = std::to_string(chunks[i]);
        s.append(9 - c.size(), '0');
        s += c;
    }
    return s;
}

// Correctly rounded (round-half-even) value of num/den as a double; +inf on overflow.
double ratio_to_double(const Big& num, const Big& den) {
    if (num.empty()) return 0.0;
    int k = 63 - (bit_length(num) - bit_length(den));  // quotient lands in [2^62, 2^64)
    Big a = k >= 0 ? shl(num, k) : num;
    Big b = k >= 0 ? den : shl(den, -k);
    uint64_t q = 0;
    for (int i = 63; i >= 0; --i) {
        Big bi = shl(b, i);
        if (cmp(a, bi) >= 0) {
            sub_in_place(a, bi);
            q |= uint64_t{1} << i;
        }
    }
    bool sticky = !a.empty();
    int qbits = 0;
    for (uint64_t t = q; t; t >>= 1) ++qbits;
    int e2 = qbits - 1 - k;  // value in [2^e2, 2^(e2+1))
    int drop = qbits - 53;
    if (e2 < -1022) drop += -1022 - e2;
    if (drop > qbits) return 0.0;  // below half the smallest subnormal
    uint64_t mant;
    if (drop <= 0) {
        mant = q << -drop;
    } else {
        mant = drop >= 64 ? 0 : q >> drop;
        uint64_t rem = drop >= 64 ? q : q & ((uint64_t{1} << drop) - 1);
        uint64_t half = uint64_t{1} << (drop - 1);
        if (rem > half || (rem == half && (sticky || (mant & 1)))) ++mant;
    }
    return std::ldexp(static_cast<double>(mant), drop - k);
}

// Correctly rounded double for digits * 10**exp10 (digits: no sign, may have leading zeros).
double decimal_to_double(std::string_view digits, long exp10) {
    size_t z = 0;
    while (z < digits.size() && digits[z] == '0') ++z;
    digits.remove_prefix(z);
    if (digits.empty()) return 0.0;
    long mag = static_cast<long>(digits.size()) + exp10;  // value in [10^(mag-1), 10^mag)
    if (mag > 311) return HUGE_VAL;
    if (mag < -326) return 0.0;
    Big num = from_decimal(digits);
    Big den{1};
    if (exp10 >= 0)
        mul_pow(num, 10, static_cast<int>(exp10));
    else
        mul_pow(den, 10, static_cast<int>(-exp10));
    return ratio_to_double(num, den);
}

// Exact decimal expansion of finite x > 0: x == digits * 10**exp10, digits without trailing zeros.
void exact_decimal(double x, std::string* digits, long* exp10) {
    int e;
    double fr = std::frexp(x, &e);  // x = fr * 2^e, fr in [0.5, 1)
    uint64_t m = static_cast<uint64_t>(std::ldexp(fr, 53));
    int q = e - 53;
    while (!(m & 1)) {
        m >>= 1;
        ++q;
    }
    Big b = from_u64(m);
    long ex = 0;
    if (q >= 0) {
        b = shl(b, q);
    } else {
        mul_pow(b, 5, -q);  // m * 2^q = m * 5^-q / 10^-q
        ex = q;
    }
    std::string s = to_decimal(b);
    size_t nz = s.find_last_not_of('0');
    ex += static_cast<long>(s.size() - 1 - nz);
    s.resize(nz + 1);
    *digits = std::move(s);
    *exp10 = ex;
}

// Number of digits after the point in Python's repr(x) written positionally, i.e. -E where the
// shortest round-tripping decimal is D * 10**E (D without trailing zeros), or 0 if E >= 0.
long repr_frac_digits(double x) {
    x = std::fabs(x);
    std::string s;
    long ex;
    exact_decimal(x, &s, &ex);
    const long len = static_cast<long>(s.size());
    for (long n = 1; n < len; ++n) {
        long e = ex + (len - n);
        std::string fl = s.substr(0, static_cast<size_t>(n));
        std::string ce = fl;  // fl + 1 (s has nonzero digits beyond n: it has no trailing zeros)
        size_t i = ce.size();
        while (i > 0 && ce[i - 1] == '9') ce[--i] = '0';
        if (i == 0)
            ce.insert(ce.begin(), '1');
        else
            ++ce[i - 1];
        const std::string* hit = decimal_to_double(fl, e) == x   ? &fl
                                 : decimal_to_double(ce, e) == x ? &ce
                                                                 : nullptr;
        if (hit) {
            for (size_t k = hit->size(); k > 1 && (*hit)[k - 1] == '0'; --k) ++e;  // "10" -> "1"
            return e < 0 ? -e : 0;
        }
    }
    return ex < 0 ? -ex : 0;
}

// Python's float floor-division and modulo for x >= 0, w > 0 (divmod(x, w)).
void float_divmod(double x, double w, double* q, double* r) {
    double mod = std::fmod(x, w);
    double div = (x - mod) / w;
    double fd = std::floor(div);
    if (div - fd > 0.5) fd += 1.0;
    *q = fd;
    *r = mod;
}

// Words for an integer-valued double v >= 2^53 (and < 10**306). Groups are split off in double
// arithmetic, dividing by the double nearest each 10**(3i), which is what the reference output
// shows: past ~16 significant digits the lower groups are not those of int(v), and a group can
// come out as 1000 ("one thousand octovigintillion").
std::string spell_big_double(double v) {
    struct Group {
        int scale;
        double value;
    };
    std::vector<Group> groups;
    for (;;) {
        if (v < 1000) {
            groups.push_back({0, v});
            break;
        }
        std::string d;
        long e;
        exact_decimal(v, &d, &e);
        long ndig = static_cast<long>(d.size()) + e;  // exact digit count of the integer v
        int i = static_cast<int>((ndig - 1) / 3);   // largest i with 10**(3i) <= v
        if (i > 101) i = 101;
        double q, r;
        float_divmod(v, decimal_to_double("1", 3L * i), &q, &r);
        groups.push_back({i, q});
        if (r == 0) break;
        v = r;
    }
    std::string o;
    for (const Group& g : groups) {
        if (g.value == 0) continue;
        int q = static_cast<int>(g.value);
        if (!o.empty()) o += (g.scale == 0 && q < 100) ? " and " : ", ";
        o += spell_digits(std::to_string(q));
        if (g.scale == 1) {
            o += " thousand";
        } else if (g.scale > 1) {
            o += ' ';
            o += illion(g.scale - 1);
        }
    }
    return o;
}

}  // namespace

// ------------------------------------------------------------------ API

bool parse_decimal(std::string_view s, double* out) {
    std::string digits;
    long exp10 = 0;
    bool dot = false, any = false;
    for (char c : s) {
        if (c == '.' && !dot) { dot = true; continue; }
        if (c < '0' || c > '9') return false;
        digits.push_back(c);
        any = true;
        if (dot) --exp10;
    }
    if (!any) return false;
    *out = decimal_to_double(digits, exp10);
    return true;
}

bool cardinal(std::string_view s, std::string* out) {
    bool neg;
    std::string_view mag;
    if (!parse_int(s, &neg, &mag) || mag.size() > kMaxDigits) return false;
    std::string w = spell_digits(mag);
    *out = neg ? "minus " + w : w;
    return true;
}

bool ordinal(std::string_view s, std::string* out) {
    bool neg;
    std::string_view mag;
    if (!parse_int(s, &neg, &mag) || neg || mag.size() > kMaxDigits) return false;
    *out = to_ordinal_words(spell_digits(mag));
    return true;
}

bool year(std::string_view s, std::string* out) {
    bool neg;
    std::string_view mag;
    if (!parse_int(s, &neg, &mag) || mag.size() > kMaxDigits) return false;
    std::string w;
    int v = -1;
    if (mag.size() <= 4) {
        v = 0;
        for (char c : mag) v = v * 10 + (c - '0');
    }
    int hi = v / 100, lo = v % 100;
    if (v < 0 || hi == 0 || hi >= 100 || (hi % 10 == 0 && lo < 10)) {
        w = spell_digits(mag);
    } else {
        w = small_cardinal(hi);
        if (lo == 0)
            w += " hundred";
        else if (lo < 10)
            w += " oh-" + small_cardinal(lo);
        else
            w += " " + small_cardinal(lo);
    }
    *out = neg ? w + " BC" : w;
    return true;
}

bool cardinal_float(std::string_view s, std::string* out) {
    bool neg = false;
    if (!s.empty() && (s[0] == '-' || s[0] == '+')) {
        neg = s[0] == '-';
        s.remove_prefix(1);
    }
    std::string digits;
    long exp10 = 0;
    bool dot = false;
    for (char c : s) {
        if (c == '.') {
            if (dot) return false;
            dot = true;
        } else if (c >= '0' && c <= '9') {
            digits += c;
            if (dot) --exp10;
        } else {
            return false;
        }
    }
    if (digits.empty()) return false;
    double x = decimal_to_double(digits, exp10);
    if (std::isinf(x)) return false;  // OverflowError: cannot convert float infinity to integer

    // Integer part, exactly (trunc toward zero, sign dropped).
    double ip = std::trunc(x);
    std::string int_digits = "0";
    long int_exp = 0;
    if (ip != 0) {
        exact_decimal(ip, &int_digits, &int_exp);
        int_digits.append(static_cast<size_t>(int_exp), '0');
    }
    if (int_digits.size() > kMaxDigits) return false;  // OverflowError: abs(x) must be less than 10**306
    std::string w = std::fabs(ip) >= 9007199254740992.0 ? spell_big_double(std::fabs(ip))
                                                        : spell_digits(int_digits);
    if (neg && ip != 0) w = "minus " + w;  // the sign lives on the integer part only: -0.5 -> "zero ..."
    if (ip == x) {
        *out = std::move(w);
        return true;
    }

    long p = repr_frac_digits(x);
    if (p > 308) return false;  // OverflowError: int too large to convert to float (10**p)
    double scale = decimal_to_double("1", p);
    double v = (x - ip) * scale;  // both factors are doubles; one rounding, as in Python
    v = std::fabs(v);
    double t = std::floor(v);
    if (v - t >= 0.99) t += 1;  // near-integers round up, everything else truncates
    std::string fd;
    {
        // t < 2^64 here: v ~ (frac digits of repr) <= 10^17.
        uint64_t ti = static_cast<uint64_t>(t);
        fd = std::to_string(ti);
    }
    if (static_cast<long>(fd.size()) < p) fd.insert(0, static_cast<size_t>(p - fd.size()), '0');
    w += " point";
    for (char c : fd) {
        w += ' ';
        w += kOnes[c - '0'];
    }
    *out = std::move(w);
    return true;
}

}  // namespace bb::fe::n2w
