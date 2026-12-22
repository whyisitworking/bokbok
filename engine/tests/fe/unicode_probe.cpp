// Reads NUL-separated UTF-8 strings on stdin; for each writes NUL-separated results of
// lower, upper, capitalize, nfkc, nfkd, nfd, then a flags line, for tests/fe/test_unicode.py.
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>
#include "../../src/fe/unicode.h"
using namespace kt::fe;
int main() {
  std::string all((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
  size_t p = 0;
  std::string out;
  while (p < all.size()) {
    size_t q = all.find('\0', p);
    if (q == std::string::npos) q = all.size();
    U32 s = from_utf8(std::string_view(all).substr(p, q - p));
    p = q + 1;
    for (U32 r : {uni::lower(s), uni::upper(s), uni::capitalize(s), uni::nfkc(s), uni::nfkd(s), uni::nfd(s)}) {
      out += to_utf8(r);
      out.push_back('\0');
    }
    std::string f;
    f += uni::is_alpha(U32V(s)) ? 'a' : '-';
    f += uni::is_digit(U32V(s)) ? 'd' : '-';
    f += uni::is_decimal(U32V(s)) ? 'D' : '-';
    f += uni::is_space(U32V(s)) ? 's' : '-';
    f += uni::is_alnum(U32V(s)) ? 'n' : '-';
    f += uni::is_upper(U32V(s)) ? 'U' : '-';
    f += uni::is_lower(U32V(s)) ? 'L' : '-';
    out += f;
    out.push_back('\0');
  }
  fwrite(out.data(), 1, out.size(), stdout);
}
