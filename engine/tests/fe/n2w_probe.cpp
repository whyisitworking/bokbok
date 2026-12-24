// Reads requests "<kind> <input>" (kind: c=cardinal, o=ordinal, y=year, f=cardinal_float), one per
// line on stdin, and prints one result line each: the words, or "!ERR" where the function returns false.
// Build: c++ -std=c++17 -O2 -I engine/src engine/tests/fe/n2w_probe.cpp engine/src/fe/num2words.cpp
#include <iostream>
#include <string>

#include "fe/num2words.h"

int main() {
    std::ios::sync_with_stdio(false);
    std::string line, out;
    while (std::getline(std::cin, line)) {
        if (line.size() < 2) {
            std::cout << "!BAD\n";
            continue;
        }
        std::string_view in(line);
        in.remove_prefix(2);
        bool ok = false;
        switch (line[0]) {
            case 'c': ok = bb::fe::n2w::cardinal(in, &out); break;
            case 'o': ok = bb::fe::n2w::ordinal(in, &out); break;
            case 'y': ok = bb::fe::n2w::year(in, &out); break;
            case 'f': ok = bb::fe::n2w::cardinal_float(in, &out); break;
        }
        std::cout << (ok ? out : std::string("!ERR")) << '\n';
    }
}
