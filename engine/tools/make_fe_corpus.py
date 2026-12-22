#!/usr/bin/env python
"""Build the English front-end test corpus (one text per JSON line) from text already on this machine:
Python's own documentation (pydoc_data/topics.py), /usr/share/dict word, name and phrase lists, the
Phase 0 golden texts, hand-written edge cases, and seeded random templates (numbers, money, dates,
times, units, abbreviations, contractions, symbols, Unicode). Long multi-sentence texts exercise the
front end's 350-phoneme chunking. Deterministic for a given seed.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EDGE = r"""Hello world.
The quick brown fox jumps over the lazy dog.
I read the book yesterday, and I will read it again tomorrow.
She wanted to record a new record.
It cost $5.99 at the store.
Dr. Smith lives on St. Paul St.
The meeting is at 3:45pm on 2026-10-13.
NASA's budget rose 12% to $24.5B.
Chapter IV, section 3b.
Call 555-0123 ext. 42.
He ran 5km in 22min.
The temperature is -3°C today.
e.g. apples, i.e. fruit, etc.
She owns 1,234 books & 7 cats.
Flight AA1234 departs from JFK at 07:05.
Version 2.0.1 fixes 3/4 of the bugs.
Revenue grew 150% to $1.2B in Q3 2025.
Mix 250ml water with 1.5kg flour at 180°C.
Visit https://example.com or email a@b.com.
The 3rd of May, 1999 — see pages 10-15.
I can't believe it's not butter!
They're going to the U.S.A. next week.
"Quoted text," she said, 'and more.'
Mr. and Mrs. O'Neil-Smith aren't here; they've gone.
What's up?? Nothing... really!!!
(Parenthetical remarks) [brackets] {braces} <angles>
Rock 'n' roll isn't dead, y'all.
The year 1984 and the year 2001.
In 1066, in 1776, in 1999, in 2000, in 2010, in 2099, in 2100.
He was born on 12/25/1990 and moved on 1/1/05.
Temperatures: 98.6°F, 37°C, -40°F.
Prices: $0.99, $1, $1.00, $10.50, $1,000,000, $3.5M, $20K, $1T.
Numbers: 0, 7, 13, 42, 100, 101, 999, 1000, 1001, 123456, 1000000, 3.14159, .5, 0.001.
Ordinals: 1st, 2nd, 3rd, 4th, 11th, 12th, 13th, 21st, 22nd, 101st, 1000th.
Fractions: 1/2, 1/3, 2/3, 1/4, 3/4, 1/8, 5/8, 7/16, 22/7.
Times: 9am, 9 AM, 11a.m., 12:00, 00:30, 23:59, 7:05 p.m., 14:30 yesterday.
Phone: (555) 123-4567, 555.123.4567, +1 555 123 4567, 1-800-555-0199.
Units: 10 km, 1 mi, 5 cm, 2 mm, 3 kg, 1 lb, 8 oz, 500 ml, 2 l, 6 ft, 12 in, 1 hr, 30 mins, 45 sec, 16 GB, 3.2 GHz, 60 mph.
Ranges: 10-20, 1990–1995, pages 3 — 7.
Symbols: 50% & more @ home + extra = total × 2 ÷ 4 < 5 > 3 ~ 10 © 2024 ™ § 12.
Abbreviations: Prof. Jones, Rev. Lee, Gen. Patton, Jr., Sr., Inc., Ltd., Corp., approx. 5, vs. them, Fig. 3, Eq. 7, Vol. 2, pp. 10-12.
Days and months: Mon., Tue., Wed., Thu., Fri., Sat., Sun., Jan. 5, Feb. 14, Sept. 1, Dec. 31.
Roman: World War II, Chapter XII, Part iii, Henry VIII, Super Bowl LVII.
The café's naïve résumé was à la carte; Søren and Zoë ate crème brûlée in Łódź.
Ελληνικά, русский, 中文, 日本語, 한국어, עברית, العربية, हिन्दी.
Emoji 😀 and symbols ★ ♥ → ✓ ∞ ≈ ≠ ± µ Ω.
ALL CAPS SENTENCE WITH SOME ACRONYMS LIKE FBI, CIA, NATO AND UNESCO.
camelCase, PascalCase, snake_case, kebab-case, SCREAMING_CASE.
The U.K.'s G.D.P. grew; the U.N. met; Ph.D. students; a.m. and p.m.
She said "I'll be there at 5" — then she wasn't.
Don't, won't, shouldn't've, y'know, 'tis, 'twas, ma'am, o'clock.
The 1990s, the '90s, the 80's, mid-2000s.
#hashtag @mention $TICKER 100% *emphasis* _underline_ `code` ^caret | pipe \ backslash / slash.
Email me at first.last+tag@sub.example.co.uk or www.example.org/path?q=1.
https://github.com/KittenML/KittenTTS is the repository.
Lead the way; the lead pipe was heavy. Wind the clock; the wind blew. Tear the paper; a tear fell.
I live here; the live show starts at 8. Close the door; she sat close by. Present the present.
Does he like does? The bass player caught a bass. Polish the Polish furniture.
They refuse to process the refuse. The dove dove into the bushes. I object to that object.
A minute particle took a minute. He wound the bandage around the wound. Produce the produce.
"""


TRACKING = "utm_source=newsletter&utm_medium=email&utm_campaign=spring"
LONG_RUNS = [
    f"Read https://www.example.com/news/articles/2024/03/05/some-long-headline-about-things?{TRACKING} now.",
    f"Two links: www.example.org/a/very/long/path/{'x' * 90}, and http://example.net/?q={'1' * 100}.",
    f"Write to {'a.long.name.' * 9}me@example.com today.",
    f"The hash is {'3f2a9c' * 20}.",
    "Donau" + "dampfschifffahrt" * 8 + " is long.",
    "At \u33d8" + "\u33d8" * 60 + " sharp.",
    "ab-" * 60 + "!",
]


def sentences(text: str):
    text = re.sub(r"\s+", " ", text)
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", text):
        s = s.strip()
        if 15 <= len(s) <= 400:
            yield s


def templates(rng: random.Random, words: list[str], names: list[str]):
    def num():
        k = rng.random()
        if k < 0.3:
            return str(rng.randint(0, 100))
        if k < 0.5:
            return str(rng.randint(100, 10 ** rng.randint(3, 9)))
        if k < 0.65:
            return f"{rng.randint(1, 99999):,}"
        if k < 0.8:
            return f"{rng.uniform(0, 1000):.{rng.randint(1, 4)}f}"
        return str(rng.randint(1100, 2099))
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
              "October", "November", "December"]
    pats = [
        lambda: f"{rng.choice(names)} paid ${num()} for {rng.randint(2, 40)} {rng.choice(words)}s.",
        lambda: f"On {rng.choice(months)} {rng.randint(1, 31)}, {rng.randint(1100, 2099)} we met {rng.choice(names)}.",
        lambda: f"The {rng.choice(words)} is {num()} {rng.choice(['km', 'kg', 'mph', 'GB', 'ml', 'ft', 'in', 'hrs', 'mins'])} long.",
        lambda: f"At {rng.randint(0, 23)}:{rng.randint(0, 59):02d}{rng.choice(['', 'am', ' PM', ' a.m.'])} the {rng.choice(words)} rang.",
        lambda: f"{rng.randint(1, 12)}/{rng.randint(1, 31)}/{rng.choice([str(rng.randint(0, 99)).zfill(2), str(rng.randint(1900, 2030))])} was a {rng.choice(words)} day.",
        lambda: f"Score: {rng.randint(0, 200)}-{rng.randint(0, 200)}, then {num()}% of {num()}.",
        lambda: f"{rng.choice(names)}'s {rng.choice(words)} and {rng.choice(names)}' {rng.choice(words)} aren't {rng.choice(words)}.",
        lambda: f"Item #{rng.randint(1, 999)}: {rng.randint(1, 9)}/{rng.randint(2, 16)} cup of {rng.choice(words)}, {rng.randint(1, 500)}°{rng.choice('CF')}.",
        lambda: f"Call {rng.randint(200, 999)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)} or ext. {rng.randint(1, 999)}.",
        lambda: f"v{rng.randint(0, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 99)} is {rng.randint(2, 50)}x faster than {rng.choice(words).upper()}.",
        lambda: f"The {rng.randint(1, 100)}{rng.choice(['st', 'nd', 'rd', 'th'])} {rng.choice(words)} cost ${rng.randint(1, 999)}.{rng.randint(0, 99):02d}.",
        lambda: " ".join(rng.choice(words) for _ in range(rng.randint(1, 12))) + rng.choice([".", "!", "?", "", "..."]),
        lambda: " ".join(rng.choice(words).capitalize() for _ in range(rng.randint(1, 6))) + ".",
        lambda: " ".join(rng.choice(words).upper() for _ in range(rng.randint(1, 4))),
        lambda: f"{rng.choice(words)}-{rng.choice(words)}, {rng.choice(words)}/{rng.choice(words)}, {rng.choice(words)}'s.",
        lambda: f"{rng.choice(names)} {rng.choice(names)} met {rng.choice(names)} in {rng.randint(1900, 2030)}.",
    ]
    while True:
        yield rng.choice(pats)()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "engine/tests/fe/corpus.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-doc", type=int, default=6000)
    ap.add_argument("--n-words", type=int, default=4000)
    ap.add_argument("--n-names", type=int, default=1200)
    ap.add_argument("--n-phrases", type=int, default=1500)
    ap.add_argument("--n-templates", type=int, default=6000)
    ap.add_argument("--n-long", type=int, default=300)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out: list[str] = []
    out += [l for l in EDGE.splitlines() if l.strip()]
    for p in (ROOT / "phase0/goldens/frontend_v1.jsonl",):
        out += [json.loads(l)["text"] for l in open(p, encoding="utf-8")]
    m = json.load(open(ROOT / "phase0/goldens/nano/manifest.json"))
    out += [c["text"] for c in m["cases"].values()] if isinstance(m.get("cases"), dict) else []
    import pydoc_data.topics as T
    doc = [s for body in T.topics.values() for s in sentences(body)]
    rng.shuffle(doc)
    out += doc[:a.n_doc]
    words = [w.strip() for w in open("/usr/share/dict/words", encoding="utf-8") if w.strip()]
    names = [w.strip() for w in open("/usr/share/dict/propernames", encoding="utf-8") if w.strip()]
    phrases = [w.strip() for w in open("/usr/share/dict/web2a", encoding="utf-8") if w.strip()]
    lw = [w for w in words if w.islower()]
    out += rng.sample(words, a.n_words)
    out += rng.sample(names, min(a.n_names, len(names)))
    out += rng.sample(phrases, a.n_phrases)
    gen = templates(rng, lw, names)
    out += [next(gen) for _ in range(a.n_templates)]
    pool = doc[a.n_doc:] + out
    for _ in range(a.n_long):
        out.append(" ".join(rng.choice(pool) for _ in range(rng.randint(4, 14))))
    out += LONG_RUNS
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for t in uniq:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}: {len(uniq)} texts")


if __name__ == "__main__":
    main()
