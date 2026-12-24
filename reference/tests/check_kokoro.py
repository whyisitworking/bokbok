#!/usr/bin/env python3
"""Compare how the front end reads for Kokoro with that model's own package.

usage: check_kokoro.py <fe_probe> <en_frontend.ktf> [--goldens FILE]   (goldens: make_corpus_goldens_kokoro.py)

One text may differ: a web address of more than 510 phonemes, of which the package leaves out the end.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("probe")
    parser.add_argument("ktf")
    parser.add_argument("--goldens", type=Path, default=Path(__file__).resolve().parents[1] / "goldens/corpus_kokoro.jsonl")
    args = parser.parse_args()
    goldens = [json.loads(line) for line in args.goldens.read_text(encoding="utf-8").split("\n") if line]
    texts = "\0".join(golden["text"] for golden in goldens).encode()
    out = subprocess.run([args.probe, args.ktf, "--kokoro"], input=texts, stdout=subprocess.PIPE, check=True).stdout
    results = [json.loads(line) for line in out.decode().rstrip("\n").split("\n")]
    assert len(results) == len(goldens), f"{len(results)} results for {len(goldens)} texts"
    unexpected = same = 0
    for golden, result in zip(goldens, results):
        if all(golden[field] == result.get(field) for field in ("chunks", "tokens")):
            same += 1
        elif not is_only_longer(golden["chunks"], result.get("chunks", [])):
            unexpected += 1
            print(f"{golden['text'][:100]!r}\n  Python: {golden['chunks']}\n  ours:   {result.get('chunks')}")
    print(f"{same}/{len(goldens)} texts match, {len(goldens) - same - unexpected} have a long word that is cut in Python")
    return unexpected > 0


def is_only_longer(expected, actual):
    """Whether what is not expected follows full chunks."""
    actual = iter(actual)
    last = ""
    for chunk in expected:
        for other in actual:
            if other == chunk:
                break
            if len(last) != 510:
                return False
            last = other
        else:
            return False
        last = chunk
    return all(len(last) == 510 for _ in actual)


if __name__ == "__main__":
    sys.exit(main())
