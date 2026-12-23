"""Compare the C++ front end with the Python goldens (tools/make_fe_goldens.py), stage by stage.

usage: test_frontend.py <fe_probe> <en_frontend.ktf> [--goldens engine/tests/fe/goldens.jsonl] [--show N]
Exit status 1 if the final token ids differ on any text.
"""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe")
    ap.add_argument("ktf")
    ap.add_argument("--goldens", default=str(ROOT / "engine/tests/fe/goldens.jsonl"))
    ap.add_argument("--show", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    gold = [json.loads(l) for l in open(a.goldens, encoding="utf-8")]
    if a.limit:
        gold = gold[:a.limit]
    data = "\0".join(g["text"] for g in gold).encode()
    p = subprocess.run([a.probe, a.ktf, "--stages"], input=data, capture_output=True)
    sys.stderr.write(p.stderr.decode(errors="replace")[-2000:])
    if p.returncode != 0:
        print("probe failed with", p.returncode)
        sys.exit(1)
    got = [json.loads(l) for l in p.stdout.decode().rstrip("\n").split("\n")]
    assert len(got) == len(gold), (len(got), len(gold))
    bad = collections.Counter()
    shown = collections.Counter()
    first_stage = collections.Counter()
    for g, c in zip(gold, got):
        if "error" in c:
            bad["error"] += 1
            if shown["error"] < a.show:
                shown["error"] += 1
                print(f"ERROR {g['text']!r}: {c['error']}")
            continue
        sp_tok = [t[:2] for t in g["sp"]] == [t[:2] for t in c["sp"]]
        sp_feat = sp_tok and [t[3:] for t in g["sp"]] == [t[3:] for t in c["sp"]]
        sp_tag = sp_tok and [t[2] for t in g["sp"]] == [t[2] for t in c["sp"]]
        checks = [("norm", g["norm"] == c["norm"]), ("spacy_tokens", sp_tok), ("spacy_features", sp_feat),
                  ("spacy_tags", sp_tag), ("misaki", g["misaki"] == c["misaki"]),
                  ("phonemes", g["phonemes"] == c["phonemes"]),
                  ("fallback", [list(x) for x in g["fallback"]] == c["fallback"]),
                  ("skipped", g["skipped"] == c["skipped"]), ("dropped", g["dropped"] == c["dropped"]),
                  ("chunks", g["chunks"] == c["chunks"]), ("tokens", g["tokens"] == c["tokens"])]
        first = None
        for name, ok in checks:
            if not ok:
                bad[name] += 1
                first = first or name
        if first:
            first_stage[first] += 1
            if shown[first] < a.show:
                shown[first] += 1
                print(f"--- first difference at {first}: {g['text']!r}")
                if first == "norm":
                    print(f"  want {g['norm']!r}\n  got  {c['norm']!r}")
                elif first.startswith("spacy"):
                    for x, y in zip(g["sp"], c["sp"] + [None] * len(g["sp"])):
                        if x != y:
                            print(f"  want {x}\n  got  {y}")
                            break
                    if len(g["sp"]) != len(c["sp"]):
                        print(f"  len {len(g['sp'])} vs {len(c['sp'])}: {[t[0] for t in g['sp']]} vs {[t[0] for t in c['sp']]}")
                else:
                    key = first if first in g else "phonemes"
                    print(f"  want {g[key]!r}\n  got  {c[key]!r}")
    n = len(gold)
    print(f"\n{n} texts")
    for name in ["error", "norm", "spacy_tokens", "spacy_features", "spacy_tags", "misaki", "phonemes", "fallback",
                 "skipped", "dropped", "chunks", "tokens"]:
        print(f"  {name:16s} {n - bad[name]:6d}/{n} match   (first difference here: {first_stage[name]})")
    sys.exit(1 if bad["tokens"] or bad["error"] else 0)


if __name__ == "__main__":
    main()
