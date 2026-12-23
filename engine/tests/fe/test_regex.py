"""C++ regex engine (src/fe/regex.cpp) vs CPython 3.11 `re` (and the `regex` module for the dialect).

Usage: python test_regex.py [PROBE_EXE]
Without PROBE_EXE the probe is built into $SCRATCH (default /tmp) with c++ -std=c++17 -O2.
Generates operations for every pattern in patterns.json plus focused unit patterns, runs them through
the probe, compares every result with Python, prints mismatches and timings, exits 1 on any mismatch.
"""
import json, os, random, re, subprocess, sys, tempfile, time

import regex as rxmod

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.normpath(os.path.join(HERE, "..", ".."))
SCRATCH = os.environ.get("SCRATCH", tempfile.gettempdir())

# our flag bits
F_I, F_S, F_M, F_RX = 1, 2, 4, 8


def build_probe():
    exe = os.path.join(SCRATCH, "regex_probe")
    cmd = ["c++", "-std=c++17", "-O2", "-o", exe, os.path.join(HERE, "regex_probe.cpp"),
           os.path.join(ENGINE, "src/fe/unicode.cpp"), os.path.join(ENGINE, "src/fe/regex.cpp")]
    subprocess.run(cmd, check=True)
    return exe


def hx(s):
    return s.encode("utf-8", "surrogatepass").hex() if s else "-"


# ------------------------------------------------------------------------------------------------
# patterns

def load_patterns():
    pats = []
    for p in json.load(open(os.path.join(HERE, "patterns.json"))):
        f = 0
        if p["pyflags"] & re.I: f |= F_I
        if p["pyflags"] & re.S: f |= F_S
        if p["pyflags"] & re.M: f |= F_M
        if p["dialect"] == "regex": f |= F_RX
        pats.append((p["pattern"], f, p["source"]))
    return pats


UNIT = r"""
a
a*
a*?
a+?b
a+b
ab*c
(a|ab)(c|bcd)(d*)
(a*)*
(a*)+
(a*)*b
(a|b)*
(a|b)*?c
(?:a|b)*?
(a*?)*?b
x*

^
$
\b
\B
^$
(?m)^
(?m)$
(?m)^a.*$
(?m)^\w+
\Z
\A
\Aa
a\Z
a$
$\n
(?<!\s)\s+([.,!?;])
(a)|b
(a)?b
(a)?(b)?
((a)|b)+
(?:(a)|b)+
(?:(a)|(b))+
(a|(b))+c
(a)(?:x(b)|y)*
(?:(a)|b)*c
(?:(a)b|(a)c)*
((a)|(b))*?c
(a)*
(a)*?b
(?:(a)|b)*?(c)
(?:x(a)?)+
(?:(a)?x)+
(a?)+
(a?)+?b
(?:a(b)?)+
(\w+)\s+\1
(a*)b\1
(?P<x>a+)(?P=x)
(?i)(a+)\1
(?i)\b(\w)\w*\1\b
(a)|\1
(a)?\1
(?:(a)|b)\1
(a|b)*\1
(?<=a)b
(?<!a)b
(?<=ab|cd)e
(?<=\d{2})x
(?<![\w.])-(\d)
(?<=(a))b
(?<=a(b))c
(?<!(a))b
(?<=\b)a
(?<=^)a
(?<=a)
(?<!a)
(?<=a|b)\w*
(?=a)
(?!a)
a(?=b)
(?=(a+))a*b\1
(?!a)\w
(?=(\w))\w*
(?!(a)b)\w
(?:(?=(a))a)+
(?:a(?!b))+
a{2,3}
a{2,3}?
a{,2}
a{2,}
(ab){2}
(ab){0,2}?
a{3}
a{
a{1
{
a{,}
x{2,1}
a{1,2}{3}
a**
a{0}
(ab){0}
(a){0}b
[a-z]+
[^a-z]+
[\d\s]+
[\D]
[\w-]+
[-a]
[a-]
[]a]
[^]a]
[\]]
[^\s]+
[^\S\n]+
\x41\u00e9\U0001F600
[\x00-\x1f]+
\0
\t\n\r\f\v\a
\101
[\101-\132]+
\x{
\u12
\q
[\q]
\8
(a)\2
[a\-z]
[\w\W]
[^\w\W]
.
.+
(?s).+
(?s:.)a.
a.c
a|ab|abc
(?:ab|a)c
(a|ab)(bc|c)
(a+|b+)*c
(a+?)(b*)
(a|b|c|d)+
ab|ac|ad
a(?:b|c)|ad
\s{2,}
(\d+)\s*([KMBT])\b
\d+
\w+
\s+
\W+
\S+
(?u)\w+
(?i:a)b
a(?i:b)c
(?i)(?-i:a)b
(?i)a(?s:.)b
(?s)a(?-s:.)b
(a)(?(1)b|c)
(a)?(?(1)b|c)
(?P<q>a)?(?(q)b)
(?:)
()
(|a)+
(a|)+
(?:a?)*b
(a?)*?b
(a*)+?b
(?:a|b|)+?c
(?:a*?)+
(?:|a)*
(a|b)*?(b|a)*
(?:(?:a|b)(?:c|d))+
(?:a+)+b
(?:ab)+?$
^(?:a|b)+$
(?#comment)a
a(?#x)b
(?P<n1>a)(?P<n2>b)?
(?i)k
(?i)s
(?i)[k-m]+
(?i)[^k]
(?i)σ
(?i)[σ]
(?i)ß
(?i)i
(?i)İ
(?i)[İ]
(?i)[ı]
(?i)ı
(?i)µ
(?i)[µ]
(?i)[a-zA-Z]+
(?i)[\w]+
(?i)[^\W]
(?i)[a\W]+
(?i)[k\d]+
(?i)[\u0100-\u017f]+
(?i)[\U00010400-\U0001044f]
(?i)\U00010400
(?i)\U00010428
(?i)[\U00010400]
(?i)[\U00010428x]
(?i)ﬅ
(?i)[ﬅ]
(?i)[ǅ]
(?i)ǆ
(?i)ͅ
(?i)ι
(?i)[ιx]
(?i)[^ιx]
(?i)[^σ]+
(?i)ς+
(?i)[ϐβ]
(?i)ϑ
(?i)ẞ
(?i)[ß-ẞ]
(?i)[Ⅰ-Ⅻ]+
(?i)ⅰ
(?i)[ⓐ-ⓩ]
(?i)[\u0370-\u03ff]+
(?i)[\u1c80-\u1c88]
(?i)в
(?i)[вx]
(?i)[^в]
(?i)(?:σ|ς)+
(?i)σ|x
(?i)k|ſ
(?i)[\u0400-\u04ff]+
(?i)\w+
(?i)\bmr\.
(?i)[ſ]
(?i)[^s]
(?i)[s-t]
(?i)[r-t]+
(?i)[^r-t]+
(?i)ﬆ
(?i)ΐ
(?i)[ΐ]
(?i)ά
(?i)Ω
(?i)[ω]
(?i)[Ω]
(?i)Ω
(?i)å
(?i)[Å]
(?i)[\u212a]
(?i)K
(?i)[a-z]{2}\b
(?i)(?:é|e)+
(?i)\d
(?i)[0-9a-f]+
(?i)[^0-9]+
(?i)[\s\d]+
(?i)é
(?i)[À-Þ]+
(?i)[à-þ]+
(?i)[^à-þ]
(?i)ǈ
(?i)[ǈ]
(?i)ϴ
(?i)[ϴ]
(?i)θ
(?i)[\u1e9e]
(?i)ꭰ
(?i)Ꭰ
(?i)[ꭰ-ꮿ]
(?i)ⓚ
(?i)[ⓚ]
(?:(a)x|ay)*
(?:(a)x|ay)+$
(?:(a)b|ac)*
(?:(\w)x|\wy)*
(?:(a)b)*ab
(?:(a)b)*a
((a)b)*ab
(?:(a|b))*b
(?:(a)b)*?$
(?:(a)b)*?b
(?:(?!(a)x)\w)+
(?:(?=(\w))\w)*a
(?:(a)|(b))*?(?:a|b)$
(?:(a)(x)?|b)+
(?:(a)(x)?|b)+?$
((a)|(b)|x)*ab
(?:(a)|b(?:(c)|d))*e
(a(b)?)+
(a(b)?)+?$
(?:a(?=(b)))*
(?:(?<=(a))b|a)*
(?:(a)|b)*?c
(?:(a)\1|b)*
(?:(a)|b)+\1
(?:(a)x|(?:(a)y))*
(?:(?:(a)|b)*?c)+
(?:x(?:(a)|b)*?y)+
((?:(a)|b)*?c)*d
(?:(?!(a)b)a)*
(?:(?!(a)b).)*
(?:(?:(a)|b)+?c|(a))+
(?:(a)(?:bc)*?d|(a)e)+
"""

REGEX_UNIT = r"""
\p{L}+
\p{Lu}\p{Ll}*
[^\p{L}\d]+
\d+
[\d]+
\D+
\P{L}+
\P{Lu}+
[\P{Ll}x]+
\p{Ll}+?(?=\p{Lu})
\p{L}*?\p{Ll}(?=\p{Lu})
[-_\p{L}]+
\p{Lu}(?=\p{Lu}\p{Ll})
(?:\d?[,.]?\d)+
"""


def unit_patterns():
    out = []
    for line in UNIT.split("\n")[1:-1]:
        out.append((line, 0, "unit"))
    for line in REGEX_UNIT.strip().split("\n"):
        out.append((line, F_RX, "unit-regex"))
    # flags given as arguments
    for p in ["a.b", "^a", "a$", "^\\w+$", "[a-z]+", "k", "x.$"]:
        for f in (F_I, F_S, F_M, F_I | F_S | F_M):
            out.append((p, f, "unit-flags"))
    return out


def random_pattern(rng, depth=0, state=None):
    """Small random pattern over {a,b,c} exercising groups, repeats, lookarounds and backrefs."""
    if state is None:
        state = {"groups": 0, "closed": []}
    n = rng.randint(1, 4)
    seq = []
    for _ in range(n):
        r = rng.random()
        if r < 0.30 or depth > 3:
            atom = rng.choice(["a", "b", "c", ".", "[ab]", "[^a]", "\\w", "(?i:A)", "x"])
        elif r < 0.55:
            state["groups"] += 1
            g = state["groups"]
            inner = random_pattern(rng, depth + 1, state)
            state["closed"].append(g)
            atom = "(" + inner + ")"
        elif r < 0.68:
            atom = "(?:" + random_pattern(rng, depth + 1, state) + ")"
        elif r < 0.76:
            alts = [random_pattern(rng, depth + 1, state) for _ in range(rng.randint(2, 3))]
            atom = "(?:" + "|".join(alts) + ")"
        elif r < 0.82:
            atom = rng.choice(["(?=", "(?!"]) + random_pattern(rng, depth + 1, state) + ")"
        elif r < 0.87:
            w = rng.choice(["a", "b", "ab", "[ab]", "a|b", "(a)", "ab|ba", "(a|b)c"])
            atom = rng.choice(["(?<=", "(?<!"]) + w + ")"
        elif r < 0.92 and state["closed"]:
            atom = "\\%d" % rng.choice(state["closed"])
        else:
            atom = rng.choice(["^", "$", "\\b", "\\B", "\\A", "\\Z"])
        if not atom.startswith(("^", "$", "\\b", "\\B", "\\A", "\\Z", "(?=", "(?!", "(?<")) and rng.random() < 0.45:
            q = rng.choice(["*", "+", "?", "{2}", "{1,2}", "{0,3}", "{2,}", "{,2}"])
            if rng.random() < 0.4:
                q += "?"
            atom += q
        seq.append(atom)
    return "".join(seq)


def py_compile(pat, f):
    if f & F_RX:
        fl = rxmod.V0
        if f & F_I: fl |= rxmod.I
        if f & F_S: fl |= rxmod.S
        if f & F_M: fl |= rxmod.M
        return rxmod.compile(pat, fl)
    fl = 0
    if f & F_I: fl |= re.I
    if f & F_S: fl |= re.S
    if f & F_M: fl |= re.M
    return re.compile(pat, fl)


# ------------------------------------------------------------------------------------------------
# strings

WORDS = ("the a an of to and in is it you that he was for on are with as I his they be at one have "
         "this from or had by hot word but what some we can out other were all there when up use your "
         "how said each she which do their time if will way about many then them write would like so "
         "these her long make thing see him two has look more day could go come did number sound no "
         "most people my over know water than call first who may down side been now find any new work "
         "part take get place made live where after back little only round man year came show every "
         "good me give our under name very through just form sentence great think say help low line "
         "differ turn cause much mean before move right boy old too same tell does set three want air "
         "well also play small end put home read hand port large spell add even land here must big high "
         "such follow act why ask men change went light kind off need house picture try us again animal "
         "point mother world near build self earth father head stand own page should country found "
         "answer school grow study still learn plant cover food sun four between state keep eye never "
         "last let thought city tree cross farm hard start might story saw far sea draw left late run "
         "don't while press close night real life few north open seem together next white children "
         "begin got walk example ease paper group always music those both mark often letter until mile "
         "river car feet care second book carry took science eat room friend began idea fish mountain "
         "stop once base hear horse cut sure watch color face wood main enough plain girl usual young "
         "ready above ever red list though feel talk bird soon body dog family direct pose leave song "
         "measure door product black short numeral class wind question happen complete ship area half "
         "rock order fire south problem piece told knew pass since top whole king space heard best hour "
         "better true during hundred five remember step early hold west ground interest reach fast verb "
         "sing listen six table travel less morning ten simple several vowel toward war lay against "
         "pattern slow center love person money serve appear road map rain rule govern pull cold notice "
         "voice unit power town fine certain fly fall lead cry dark machine note wait plan figure star "
         "box noun field rest correct able pound done beauty drive stood contain front teach week final "
         "gave green oh quick develop ocean warm free minute strong special mind behind clear tail "
         "produce fact street inch multiply nothing course stay wheel full force blue object decide "
         "surface deep moon island foot system busy test record boat common gold possible plane stead "
         "dry wonder laugh thousand ago ran check game shape equate miss brought heat snow tire bring "
         "yes distant fill east paint language among café naïve résumé Zürich São Paulo Ελλάδα Москва "
         "日本語 東京 中文 한국어 straße İstanbul KELVIN Kelvin ſtate µm").split()
SPECIAL = ["don't", "I'm", "we'll", "it's", "y'all", "rock'n'roll", "can't", "isn't", "they're",
           "O'Neil", "'90s", "’tis", "‘quoted’", "students'", "James's", "1,234.56", "42", "3.14",
           "-7", "−12", "10%", "1st", "22nd", "3rd", "4th", "2024-01-15", "12/25/2023",
           "January 5, 2024", "march 3 1999", "Jan. 5", "3:45 pm", "10:30", "7am", "11 p.m.",
           "9:05a.m.", "$5", "$1,200.50", "$3.5M", "$ 20", "$7 k", "£20", "€15", "¥300", "US$5",
           "5 USD", "https://example.com/path?q=1&r=2#frag", "www.test.org", "http://192.168.0.1:8080/x",
           "ftp://files.example.co.uk/a.txt", "example.com", "foo.bar@mail.com", "john.doe+tag@sub.mail.org",
           "Dr.", "Mr.", "mr.", "St.", "St. Louis", "Main St.", "e.g.", "i.e.", "etc.", "vs.", "vs",
           "U.S.A.", "No. 5", "Ave.", "Mon.", "5km", "10 kg", "3.5 GHz", "72°F", "-5 °C", "100 mph",
           "2 hrs", "(555) 123-4567", "+1-800-555-0199", "555.123.4567", "10-20", "1990–2000",
           "5 — 6", "Chapter IV", "World War II", "part iii", "3/4", "1/2", "1.2.3", "v2.0.1",
           "[link](http://x.y)", "[text]()", "„Hallo“", "“quote”", "«guillemets»", "…", "...", "--",
           "—", "a–b", "well-known", "e-mail", "re-enter", "你好。", "世界！", "テスト？", "नमस्ते।",
           "x*y", "a_b", "snake_case", "CamelCase", "iPhone", "McDonald's", "HTTPServer", "ABCdef",
           "#hashtag", "@user", "50%", "(parens)", "[brackets]", "{braces}", "<tag>", "a/b", "a\\b",
           "C++", "C#", ":)", ";-)", "😀", "👍🏽", "🇺🇸", "A.I.", "No.", "K-9", "4x4", "24/7",
           "1960s", "'til", "o'clock", "naïve", "co-op", "x=y", "a:b", "a<b", "e.g.,", "etc.)",
           "\"quoted\"", "'single'", "3.", "end.", "Hi!", "Why?", "Wait...", "Yes;", "No:", "q.v.",
           "1.5k", "2.5B", "10M", "7T", "3 K", "12 GB", "8th", "21st", "0.5%", "-3.2", "+44",
           "١٢٣", "٣٤", "۱۲", "१२३", "²", "½", "Ⅻ", "①"]
PUNCT = list(".,;:!?…\"'()[]{}<>-–—/\\*&%$#@^_|~`’‘“”«»")


def sentence(rng):
    n = rng.randint(1, 14)
    parts = []
    for _ in range(n):
        r = rng.random()
        if r < 0.35:
            w = rng.choice(SPECIAL)
        else:
            w = rng.choice(WORDS)
            if rng.random() < 0.15: w = w.capitalize()
            if rng.random() < 0.05: w = w.upper()
        if rng.random() < 0.15: w = w + rng.choice(PUNCT)
        if rng.random() < 0.08: w = rng.choice(PUNCT) + w
        parts.append(w)
    sep = rng.choice([" ", " ", " ", "  ", "\n", " \t"])
    s = sep.join(parts)
    if rng.random() < 0.5: s += rng.choice([".", "!", "?", "…", "。", "।", ". ", "\n", ""])
    return s


def pattern_chars(pats):
    cs = set()
    for p, _, _ in pats:
        for ch in p:
            if ord(ch) > 127: cs.add(ch)
    return sorted(cs)


def make_alphabet(extra):
    base = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    base += list(" \n\t.,;:!?'\"()[]{}<>-_/\\*&%$#@+=~`^|")
    base += list("àáâãäåæçèéêëìíîïñòóôõöøùúûüýÿÀÉÎÕÜßœŒ")
    base += list("αβγδεζηθικλμνξοπρσςτυφχψωΑΒΓΔΣΩάέήίόύώΐΰϐϑϕϖϰϱϵ")
    base += list("абвгдежзийклмнопрстуфхцчшщъыьэюяАБВЖЯёЁ")
    base += list("日本語中文한국어テスト")
    base += ["😀", "👍", "🏽", "🇺", "🇸", "\u0301", "\u0308", "\u0345", "\u200d"]
    base += list("İıſKµΣẞǅǄǆǈﬅﬆℌⅠⅰⓐⓚ\u1c80\u1c88\ua64b\u1e9b\u1fbe\u1fd3ꭰᎠ")
    base += ["\U00010400", "\U00010428", "\U0001D400", "\x00", "\x0b", "\x0c", "\x1c", "\x85", "\xa0", "\u2028", "\u3000"]
    base += list("٠١٢٣۴१२३²½①")
    return base + list(extra)


def random_string(rng, alpha, maxlen=24):
    n = rng.choice([0, 1, 2, 3, rng.randint(0, 8), rng.randint(0, maxlen)])
    return "".join(rng.choice(alpha) for _ in range(n))


UNIT_ALPHA = list("aaaabbbccdxy \n_-.0123K") + list("kſsSıiIİσςΣé") + ["ι", "\u0345", "Ι", "\u1fbe",
             "ß", "ẞ", "ǅ", "ǆ", "Ǆ", "µ", "μ", "ﬅ", "ﬆ", "\U00010400", "\U00010428", "Ω", "ω", "Ω", "Å",
             "å", "Å", "\u212a", "ⓚ", "Ⓚ", "в", "ᲀ", "ꭰ", "Ꭰ", "ϴ", "θ", "ϑ", "Ⅻ", "ⅻ", "à", "À", "ΐ",
             "ΐ", "ά", "Ά", "ǈ", "ǉ", "Ǉ", "1", "٣", "AB", "Ab"]


# ------------------------------------------------------------------------------------------------
# expected results

def fmt_span(m, ng):
    return "Y" + "".join(" %d %d" % m.span(g) for g in range(ng + 1))


def template_for(ng):
    t = "[\\g<0>"
    for g in range(1, min(ng, 4) + 1):
        t += "|\\%d" % g if g % 2 else "|\\g<%d>" % g
    return t + "]\\n"


def expected(cp, ng, op, arg, s, repl):
    if op == "S":
        m = cp.search(s, arg)
        return fmt_span(m, ng) if m else "N"
    if op == "M":
        m = cp.match(s, arg)
        return fmt_span(m, ng) if m else "N"
    if op == "F":
        m = cp.fullmatch(s)
        return fmt_span(m, ng) if m else "N"
    if op == "I":
        ms = list(cp.finditer(s))
        return "I %d" % len(ms) + "".join(";" + fmt_span(m, ng)[1:] for m in ms)
    if op == "T":
        return hx(cp.sub(repl, s, count=arg))
    if op == "C":
        return hx(cp.sub(lambda m: "<" + m.group(0) + ">", s, count=arg))
    if op == "X":
        v = cp.split(s, maxsplit=arg)
        return "X %d" % len(v) + "".join(" " + ("~" if x is None else hx(x)) for x in v)
    raise ValueError(op)


def ops_for(rng, s, ng, can_empty_rx):
    L = len(s)
    out = []
    for pos in sorted({0, 1, L // 2, L, rng.randint(0, L + 1)}):
        out.append(("S", pos, None))
    out.append(("M", 0, None))
    if L > 1: out.append(("M", rng.randint(1, L), None))
    out.append(("F", 0, None))
    if can_empty_rx:
        out.append(("I", 0, None))
        out.append(("T", rng.choice([0, 0, 1, 2]), template_for(ng)))
        out.append(("C", 0, None))
        out.append(("X", rng.choice([0, 0, 0, 1, 2]), None))
    return out


# ------------------------------------------------------------------------------------------------

def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else build_probe()
    rng = random.Random(1234)
    pats = load_patterns()
    units = unit_patterns()
    alpha = make_alphabet(pattern_chars(pats))

    sentences = [sentence(rng) for _ in range(1500)]
    tokens = sorted({t for s in sentences for t in s.split()})
    rng.shuffle(tokens)

    req = []   # request lines
    exp = []   # expected result lines (None for P lines -> compared separately)
    meta = []  # description for mismatch reports
    ncomp = 0

    def add_pattern(pid, pat, f):
        nonlocal ncomp
        try:
            cp = py_compile(pat, f)
            ng = cp.groups
            e = "P %s OK %d" % (pid, ng)
        except Exception:
            cp, ng, e = None, 0, "P %s ERR" % pid
        req.append("P %s %d %s" % (pid, f, hx(pat)))
        exp.append(e)
        meta.append((pid, pat, f, "compile", None, None))
        ncomp += 1
        return cp, ng

    def add_ops(pid, pat, f, cp, ng, strings):
        nonlocal ncomp
        rx = bool(f & F_RX)
        can_all = True
        if rx:
            # only use finditer/sub/split for regex-dialect patterns that cannot match empty
            can_all = all(m.end() > m.start() for s in strings[:200] for m in cp.finditer(s))
        for s in strings:
            for op, arg, repl in ops_for(rng, s, ng, can_all):
                req.append("O %s %s %d %s %s" % (pid, op, arg, hx(s), hx(repl) if repl else "-"))
                exp.append(expected(cp, ng, op, arg, s, repl))
                meta.append((pid, pat, f, op, arg, s))
                ncomp += 1

    t0 = time.time()
    # front-end patterns
    for k, (pat, f, src) in enumerate(pats):
        pid = "fe%d" % k
        cp, ng = add_pattern(pid, pat, f)
        if cp is None: continue
        strings = [random_string(rng, alpha) for _ in range(260)]
        strings += [rng.choice(sentences) for _ in range(220)]
        strings += [tokens[(k * 131 + j) % len(tokens)] for j in range(300)]
        strings += ["", "\n", " ", "a", "A.", "...", "a\n", "\na"]
        add_ops(pid, pat, f, cp, ng, strings)
    # unit patterns
    for k, (pat, f, src) in enumerate(units):
        pid = "u%d" % k
        cp, ng = add_pattern(pid, pat, f)
        if cp is None: continue
        strings = [random_string(rng, UNIT_ALPHA, 12) for _ in range(150)]
        strings += [random_string(rng, alpha, 16) for _ in range(30)]
        strings += [rng.choice(sentences) for _ in range(20)]
        strings += ["", "\n", "a", "aa", "ab", "aab", "abab", "abc", "a\n", "\n\n", "axay", "axayax",
                    "ababab", "abac", "acab", "aaxay", "aax", "xax", "ayax", "abaxab", "aaxb", "abace",
                    "abcde", "bcade", "aaa", "abba", "axbyab", "ayaxa", "baab", "aabb", "abacadae"]
        add_ops(pid, pat, f, cp, ng, strings)

    # random patterns (fuzz)
    frng = random.Random(99)
    nfuzz = 0
    while nfuzz < 2500:
        pat = random_pattern(frng)
        f = frng.choice([0, 0, 0, F_I, F_M, F_S])
        try:
            py_compile(pat, f)
        except Exception:
            continue
        pid = "z%d" % nfuzz
        nfuzz += 1
        mark = (len(req), len(exp), len(meta), ncomp)
        tz = time.time()
        cp, ng = add_pattern(pid, pat, f)
        strings = ["".join(frng.choice("aabbcA\n") for _ in range(frng.randint(0, 9))) for _ in range(14)]
        strings += ["", "ab", "abc", "aabbcc", "abab", "cab"]
        add_ops(pid, pat, f, cp, ng, strings)
        if time.time() - tz > 0.3:  # exponential backtracking (in Python too): drop to keep the run short
            del req[mark[0]:], exp[mark[1]:], meta[mark[2]:]
            ncomp = mark[3]

    # long inputs (stack safety + exactness on 100k chars)
    longs = {
        "spaces": "a" + " " * 5000 + "b" * 94999,  # (\s+X on 50k spaces is quadratic, in Python too)
        "letters": "x" * 100000,
        "upper": "A1!" * 33334,
        "text": " ".join(rng.choice(sentences) for _ in range(1200))[:100000],
        "nl": ("ab\n" * 33334)[:100000],
    }
    long_pats = [(r"\s+", 0), (r".*", 0), (r"[^a-z]+", 0), (r"(?:a|b|x)*", 0), (r"(?:x|y)*?$", 0),
                 (r"(x)*", 0), (r"(?s).*?$", 0)]
    long_pats += [(p, f) for p, f, _ in pats]
    for k, (pat, f) in enumerate(long_pats):
        pid = "L%d" % k
        cp, ng = add_pattern(pid, pat, f)
        if cp is None: continue
        for name, s in longs.items():
            if pat.startswith("(?u)^(?:(?:[\\w") and name in ("letters", "upper"):
                continue  # url_match is quadratic on 100k non-space chars, in Python too
            for op, arg in (("S", 0), ("M", 0), ("I", 0)):
                if op == "I" and f & F_RX: continue
                req.append("O %s %s %d %s -" % (pid, op, arg, hx(s)))
                exp.append(expected(cp, ng, op, arg, s, None))
                meta.append((pid, pat, f, op, arg, s[:40] + "...(%d)" % len(s)))
                ncomp += 1
    t_py = time.time() - t0

    reqf = os.path.join(SCRATCH, "regex_requests.txt")
    with open(reqf, "w", encoding="utf-8") as fh:
        fh.write("\n".join(req) + "\n")
    t1 = time.time()
    res = subprocess.run([exe, reqf], capture_output=True, check=True)
    t_cpp = time.time() - t1
    got = res.stdout.decode("utf-8").split("\n")[:-1]
    if len(got) != len(exp):
        print("probe returned %d lines, expected %d" % (len(got), len(exp)))
        print(res.stderr.decode()[:2000])
        sys.exit(1)

    bad = 0
    for g, e, m in zip(got, exp, meta):
        if g != e:
            bad += 1
            if bad <= 40:
                pid, pat, f, op, arg, s = m
                print("MISMATCH %s flags=%d op=%s arg=%s\n  pattern=%r\n  string=%r\n  python=%s\n  c++   =%s"
                      % (pid, f, op, arg, pat[:200], s, e[:300], g[:300]))
    print("comparisons: %d  mismatches: %d  (python %.1fs, c++ %.1fs)" % (ncomp, bad, t_py, t_cpp))

    # timings
    bench = []
    names = {k: src for k, (_, _, src) in enumerate(pats)}
    idx = {src.split()[-1]: k for k, src in names.items()}
    breq = []
    for k, (pat, f, src) in enumerate(pats):
        breq.append("P b%d %d %s" % (k, f, hx(pat)))
    toks = ["hello", "world.", "(don't", "U.S.A.", "$1,200", "e-mail", "it's)", "café!", "10km", "x" * 8,
            "Hello,", "“quote”", "3:45pm", "...", "naïve", "a/b"]
    for src in ("prefix_search", "suffix_search", "infix_finditer", "url_match"):
        k = idx.get(src)
        if k is None: continue
        op = "I" if src == "infix_finditer" else ("M" if src == "url_match" else "S")
        for t in toks:
            breq.append("B b%d %s 20000 %s" % (k, op, hx(t)))
            bench.append((src, op, t))
    for k, (pat, f, src) in enumerate(pats):
        if src.split()[-1] in ("prefix_search", "suffix_search", "infix_finditer", "url_match"):
            breq.append("K 20 %d %s" % (f, hx(pat)))
            bench.append(("construct " + src.split()[-1], "K", ""))
    sent = (" ".join(rng.choice(sentences) for _ in range(40)))[:1000]
    for k, (pat, f, src) in enumerate(pats):
        if src == "tts_norm.py":
            breq.append("B b%d T 2000 %s" % (k, hx(sent)))
            bench.append(("tts_norm sub " + pat[:40], "T", "1000-char sentence"))
    breqf = os.path.join(SCRATCH, "regex_bench.txt")
    with open(breqf, "w", encoding="utf-8") as fh:
        fh.write("\n".join(breq) + "\n")
    bout = [l for l in subprocess.run([exe, breqf], capture_output=True, check=True).stdout.decode().split("\n")
            if l.startswith("B ")]
    agg = {}
    for (src, op, t), line in zip(bench, bout):
        ns = float(line.split()[1])
        agg.setdefault(src, []).append(ns)
    print("timings (ns per call):")
    for src, v in agg.items():
        if src.startswith("tts_norm"):
            continue
        if src.startswith("construct"):
            print("  %-28s %.2f ms" % (src, v[0] / 1e6))
            continue
        print("  %-16s short tokens: mean %.0f  max %.0f" % (src, sum(v) / len(v), max(v)))
    tts = [(src, v[0]) for src, v in agg.items() if src.startswith("tts_norm")]
    tts.sort(key=lambda x: -x[1])
    print("  tts_norm sub on 1000-char text: median %.0f  max %.0f (%s)" % (
        sorted(x[1] for x in tts)[len(tts) // 2], tts[0][1], tts[0][0]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
