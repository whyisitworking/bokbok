// English number naming that matches what the text front end got from num2words 0.5.14 (lang "en").
// Written from scratch and checked against that package's output as a black box
// (engine/tests/fe/test_num2words.py); no num2words code was used.
//
// All functions return false exactly where the Python call raises, and leave *out untouched then:
//   cardinal(s)        num2words(int(s))                 OverflowError if |n| >= 10**306
//   ordinal(s)         num2words(int(s), to="ordinal")   TypeError if n < 0 (any size; checked first),
//                                                        OverflowError if n >= 10**306
//   year(s)            num2words(int(s), to="year")      OverflowError if |n| >= 10**306
//   cardinal_float(s)  num2words(float(s))               OverflowError if float(s) is +-inf,
//                                                        if |float(s)| >= 10**306, or if the value is not
//                                                        an integer and its shortest repr needs more than
//                                                        308 digits after the point (e.g. 5e-324)
// Inputs that Python's int()/float() would reject (or that these functions do not parse:
// anything but an optional sign, ASCII digits and, for floats, one '.') also return false.
#pragma once
#include <string>
#include <string_view>

namespace bb::fe::n2w {

// s: optional '+'/'-', then one or more ASCII digits (leading zeros allowed, any length).
bool cardinal(std::string_view s, std::string* out);
bool ordinal(std::string_view s, std::string* out);
bool year(std::string_view s, std::string* out);

// s: optional '+'/'-', then digits with at most one '.', at least one digit ("1.", ".5", "12").
// Reproduces the reference quirks: the value goes through a double; integer-valued doubles read as
// integers ("1.50" -> "one point five", "2.0" -> "two"); the sign is dropped when the integer part
// is 0 ("-0.5" -> "zero point five"); fraction digits come from (x - int(x)) * 10**p truncated
// (rounded up only when within 0.01 of the next integer), p = digits after the point in repr(x);
// integer parts >= 2**53 are split into groups in double arithmetic, so low groups can differ
// from int(x).
bool cardinal_float(std::string_view s, std::string* out);

// float(s) for ASCII digits with at most one '.', correctly rounded and locale-independent.
// Returns false if s has anything else or no digit.
bool parse_decimal(std::string_view s, double* out);

}  // namespace bb::fe::n2w
