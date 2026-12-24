// Unicode helpers that reproduce CPython 3.11's str methods and unicodedata.normalize exactly.
// Tables come from tools/gen_unicode.py, which reads them off the Python that produced the goldens.
// Strings are std::u32string (one element per code point), so indices match Python str indices.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>

namespace bb::fe {

using U32 = std::u32string;
using U32V = std::u32string_view;

U32 from_utf8(std::string_view s);   // invalid bytes become U+FFFD, as errors="replace"
std::string to_utf8(U32V s);
inline U32 U(std::string_view s) { return from_utf8(s); }

namespace uni {
// ---- per code point, as Python's str methods on a one-character string ----
bool is_alpha(char32_t c);     // str.isalpha
bool is_digit(char32_t c);     // str.isdigit
bool is_decimal(char32_t c);   // str.isdecimal (= re's \d)
bool is_numeric(char32_t c);   // str.isnumeric
bool is_alnum(char32_t c);     // str.isalnum
bool is_space(char32_t c);     // str.isspace (= re's \s)
bool is_upper(char32_t c);     // Py_UNICODE_ISUPPER
bool is_lower(char32_t c);     // Py_UNICODE_ISLOWER
bool is_title(char32_t c);     // Py_UNICODE_ISTITLE (category Lt)
bool is_printable(char32_t c);
bool is_word(char32_t c);      // re's \w: isalnum or '_'
// regex module (not re) classes, used by misaki's subtokenizer
bool p_Lu(char32_t c);
bool p_Ll(char32_t c);
bool p_L(char32_t c);
bool rx_digit(char32_t c);     // regex module's \d
// re IGNORECASE (sre's simple 1:1 mappings) and sre's "iscased"
char32_t sre_lower(char32_t c);
char32_t sre_upper(char32_t c);
bool sre_cased(char32_t c);
int combining(char32_t c);     // unicodedata.combining
int digit_value(char32_t c);   // int(unicodedata.numeric(c)) for isdigit chars, else -1

// ---- whole strings, as the Python str methods ----
bool is_alpha(U32V s);
bool is_digit(U32V s);
bool is_decimal(U32V s);
bool is_space(U32V s);
bool is_alnum(U32V s);
bool is_upper(U32V s);
bool is_lower(U32V s);
U32 lower(U32V s);             // full mappings, with the final-sigma rule
U32 upper(U32V s);
U32 capitalize(U32V s);        // first char to title case, the rest lower (Python >= 3.8)
U32 nfkd(U32V s);
U32 nfkc(U32V s);
U32 nfd(U32V s);
U32 strip(U32V s);             // str.strip() (whitespace)
U32 strip(U32V s, U32V chars); // str.strip(chars)
U32 lstrip(U32V s);
U32 rstrip(U32V s, U32V chars);
}  // namespace uni
}  // namespace bb::fe
