"""The library's Unicode helpers vs CPython: every code point alone, plus random mixed strings.

usage: check_unicode.py <unicode_probe>
"""
import random, subprocess, sys, unicodedata

EXE = sys.argv[1]


def expect(s):
    f = "".join(ch if ok else "-" for ch, ok in (
        ("a", s.isalpha()), ("d", s.isdigit()), ("D", s.isdecimal()), ("s", s.isspace()),
        ("n", s.isalnum()), ("U", s.isupper()), ("L", s.islower())))
    return [s.lower(), s.upper(), s.capitalize(), unicodedata.normalize("NFKC", s),
            unicodedata.normalize("NFKD", s), unicodedata.normalize("NFD", s), f]


def main():
    rng = random.Random(0)
    cases = [chr(c) for c in range(1, 0x110000) if not 0xD800 <= c <= 0xDFFF]
    pool = [chr(c) for c in list(range(32, 0x250)) + list(range(0x300, 0x370)) + list(range(0x370, 0x400))
            + list(range(0x1100, 0x1200)) + list(range(0xAC00, 0xAC40)) + list(range(0x1E00, 0x1F00))
            + list(range(0xFB00, 0xFB10)) + list(range(0x2160, 0x2190)) + [0x3A3, 0x345, 0x307, 0x130, 0xDF]]
    for _ in range(200000):
        cases.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 8))))
    data = "\0".join(cases).encode("utf-8", "surrogatepass")
    out = subprocess.run([EXE], input=data, capture_output=True, check=True).stdout.decode("utf-8").split("\0")
    bad = 0
    for i, s in enumerate(cases):
        got = out[i * 7:(i + 1) * 7]
        exp = expect(s)
        if got != exp:
            bad += 1
            if bad <= 15:
                names = ["lower", "upper", "capitalize", "nfkc", "nfkd", "nfd", "flags"]
                for n, g, e in zip(names, got, exp):
                    if g != e:
                        print(f"MISMATCH {n} {s!r} ({[hex(ord(c)) for c in s]}): got {g!r} want {e!r}")
    print(f"{len(cases)} strings, {bad} mismatches")
    sys.exit(1 if bad else 0)


main()
