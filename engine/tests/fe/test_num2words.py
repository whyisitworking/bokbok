"""C++ bb::fe::n2w vs num2words 0.5.14 (English) as a black box.

Usage: python test_num2words.py <path to n2w_probe binary>
Generates cases, runs the probe once, compares with num2words, prints counts and mismatches,
exits 1 on any mismatch. Where Python raises, the probe must print "!ERR".
"""
import collections, math, random, subprocess, sys
from num2words import num2words

EXE = sys.argv[1]
rng = random.Random(12345)
cases = []  # (kind, input string)


def add(kind, s):
    cases.append((kind, s))


def rand_digits(n, lead_nonzero=True):
    if n <= 0:
        return ""
    first = str(rng.randint(1, 9)) if lead_nonzero else str(rng.randint(0, 9))
    return first + "".join(rng.choice("0123456789") for _ in range(n - 1))


def sparse_digits(n):  # mostly zeros: exercises group joining (", " vs " and ")
    d = ["0"] * n
    d[0] = str(rng.randint(1, 9))
    for _ in range(rng.randint(0, 3)):
        d[rng.randrange(n)] = str(rng.randint(0, 9))
    return "".join(d)


# ---- integers: cardinal and ordinal
for i in range(0, 100001):
    add("c", str(i))
    add("o", str(i))
for n in range(1, 321):
    for _ in range(12):
        for gen in (rand_digits, sparse_digits):
            s = gen(n)
            add("c", s); add("c", "-" + s); add("o", s)
    add("o", "-" + rand_digits(n))
B = 10 ** 306
for v in (B - 1, B, B + 1, 10 ** 303, 10 ** 305, 2 * 10 ** 305, 10 ** 400):
    for s in (str(v), "-" + str(v), "000" + str(v)):
        add("c", s); add("o", s); add("y", s)
for s in ("-0", "+0", "000", "-000", "0007", "-0007", "+42", "-1", "-5", "00000000000000000000123",
          "1" + "0" * 305, "9" * 306, "-" + "9" * 306, "0" * 400 + "5"):
    add("c", s); add("o", s); add("y", s)

# ---- years
for i in range(-3000, 10001):
    add("y", str(i))
for n in range(5, 321):
    for _ in range(10):
        s = rand_digits(n) if rng.random() < 0.6 else sparse_digits(n)
        add("y", s); add("y", "-" + s)
for _ in range(3000):
    v = rng.randint(-10 ** 6, 10 ** 6)
    add("y", str(v))

# ---- floats
def fl_cases():
    out = []
    fixed = ["0.5", "3.14", ".25", "1.0", "1.50", "12345.678901", "0.000001", "-0.5", "-0.0", "0.0", "1.",
             "-1.", "-1.0", "0", "-0", "007.50", "1.05", "2.675", "1.23456789012345678",
             "123456789012345678.5", "12345678901234567890.0", "0.1234567890123456789", "100.001",
             "0.9999999999999999", "0.99999999999999999", "1.9999999999999998", "4503599627370495.5",
             "1234567890123.4567", "123456789.123456789", "-0.0001", "9999999999999999.0",
             "9007199254740993.5", "0.30000000000000004", "3.0000000000000004",
             "1" + "0" * 305 + ".5", "9" * 306 + ".0", "9" * 305 + ".9", "9" * 306 + ".9", "1" * 400 + ".5",
             "-" + "1" * 400 + ".5", "1" * 310, "0." + "0" * 307 + "1", "0." + "0" * 308 + "1",
             "0." + "0" * 306 + "1", "0." + "0" * 309 + "1", "0." + "0" * 322 + "5", "0." + "0" * 330 + "5",
             "0." + "0" * 400 + "5", "." + "0" * 290 + "17976931348623157", "0.1", "0.2", "0.3", "0.7"]
    out += fixed
    for _ in range(30000):  # ordinary decimals
        ip = str(rng.randint(0, 10 ** rng.randint(0, 20)))
        fd = rand_digits(rng.randint(1, 20), lead_nonzero=False)
        s = ip + "." + fd
        r = rng.random()
        if r < 0.1:
            s = "." + fd
        elif r < 0.2:
            s += "0" * rng.randint(1, 3)
        if rng.random() < 0.3:
            s = "-" + s
        out.append(s)
    for _ in range(8000):  # short human-style decimals
        s = str(rng.randint(0, 10 ** rng.randint(0, 7))) + "." + rand_digits(rng.randint(1, 4), False)
        out.append(("-" if rng.random() < 0.2 else "") + s)
    for _ in range(6000):  # long fractions where double rounding shows
        s = str(rng.randint(0, 10 ** rng.randint(0, 17))) + "." + rand_digits(rng.randint(10, 25), False)
        out.append(s)
    for _ in range(4000):  # fractions of 9s (carry) and of 0s+digit
        ip = str(rng.randint(0, 10 ** rng.randint(0, 17)))
        k = rng.randint(1, 18)
        out.append(ip + "." + ("9" * k if rng.random() < 0.5 else "0" * (k - 1) + str(rng.randint(1, 9))))
    for _ in range(4000):  # small numbers 1e-1 .. 1e-330
        z = rng.randint(0, 330)
        out.append(("-" if rng.random() < 0.2 else "") + "0." + "0" * z + rand_digits(rng.randint(1, 20)))
    for _ in range(3000):  # large integer parts, up to past the 10**306 limit
        out.append(rand_digits(rng.randint(15, 312)) + "." + rand_digits(rng.randint(0, 5), False))
    for k in range(0, 306):  # doubles at and next to powers of ten (group boundaries), written exactly
        x = float(10 ** k)
        for y in (x, math.nextafter(x, 0), math.nextafter(x, math.inf),
                  float(10 ** k - 1), float(2 * 10 ** k), float(999 * 10 ** k)):
            if math.isfinite(y):
                out.append(str(int(y)))
                out.append(str(int(y)) + ".0")
                out.append("-" + str(int(y)) + ".")
    for _ in range(3000):  # just past 2**53, where float splitting starts to differ from int()
        out.append(str(rng.randint(2 ** 52, 2 ** 64)) + "." + rand_digits(rng.randint(0, 3), False))
    return out


for s in fl_cases():
    add("f", s)


def expect(kind, s):
    try:
        if kind == "c":
            return num2words(int(s)), None
        if kind == "o":
            return num2words(int(s), to="ordinal"), None
        if kind == "y":
            return num2words(int(s), to="year"), None
        return num2words(float(s)), None
    except Exception as e:  # noqa: BLE001 - every exception is an expected "!ERR"
        return "!ERR", type(e).__name__


def main():
    data = "".join("%s %s\n" % c for c in cases).encode()
    got = subprocess.run([EXE], input=data, capture_output=True, check=True).stdout.decode().split("\n")
    bad = 0
    counts = collections.Counter()
    errs = collections.Counter()
    for i, (kind, s) in enumerate(cases):
        exp, exc = expect(kind, s)
        counts[kind] += 1
        if exc:
            errs[(kind, exc)] += 1
        if got[i] != exp:
            bad += 1
            if bad <= 30:
                print("MISMATCH %s %r\n  py:  %s\n  c++: %s" % (kind, s[:80], exp[:300], got[i][:300]))
    print("comparisons:", sum(counts.values()), dict(counts))
    print("python raised:", dict(errs))
    print("mismatches:", bad)
    sys.exit(1 if bad else 0)


main()
