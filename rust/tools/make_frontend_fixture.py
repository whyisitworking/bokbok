#!/usr/bin/env python
"""Pick the texts for tests/frontend.rs from the front end's goldens, and the same texts from those for Kokoro.

usage: rust/tools/make_frontend_fixture.py   (any Python 3; run it after engine/tools/make_fe_goldens.py
and make_kokoro_fe_goldens.py)

Takes every hand-written text of engine/tools/make_fe_corpus.py, a fixed random sample of the others, and a few texts
of several chunks. The output is the same every time.
"""
import importlib.util
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDENS = ROOT / "engine/tests/fe/goldens.jsonl"
OUT = ROOT / "rust/tests/data/frontend.txt"
KOKORO_GOLDENS = ROOT / "engine/tests/fe/goldens_kokoro.jsonl"
KOKORO_OUT = ROOT / "rust/tests/data/frontend_kokoro.txt"
SAMPLE = 300
LONG_SAMPLE = 6

HEADER = """\
# Texts with their phonemes and token ids, as KittenTTS' Python front end makes them.
# Written by rust/tools/make_frontend_fixture.py. Do not edit.
# A text of more than 350 phonemes has several chunks, each with its own "phonemes" and "tokens" line.
"""

KOKORO_HEADER = """\
# Texts with their phonemes and token ids, as Kokoro's Python package makes them with KittenTTS' fallback.
# Written by rust/tools/make_frontend_fixture.py. Do not edit.
"""


def hand_written():
    path = ROOT / "engine/tools/make_fe_corpus.py"
    spec = importlib.util.spec_from_file_location("make_fe_corpus", path)
    corpus = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corpus)
    return [line for line in corpus.EDGE.splitlines() if line.strip()] + corpus.LONG_RUNS


def record(golden):
    text = golden["text"]
    assert len(text.splitlines()) == 1, f"the format has no way to write {text!r}"
    lines = [f"text: {text}"]
    for phonemes, tokens in zip(golden["chunks"], golden["tokens"], strict=True):
        lines += [f"phonemes: {phonemes}", "tokens: " + " ".join(map(str, tokens))]
    return "\n".join(lines) + "\n"


def load(path):
    lines = path.read_text(encoding="utf-8").split("\n")
    return {golden["text"]: golden for golden in (json.loads(line) for line in lines if line)}


def write(path, header, records):
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join([header, *records]), encoding="utf-8")
    print(f"wrote {path}: {len(records)} texts, {path.stat().st_size / 1000:.0f} KB")


def main():
    goldens = load(GOLDENS)
    chosen = hand_written()
    missing = [text for text in chosen if text not in goldens]
    assert not missing, f"not in the goldens: {missing}"
    rest = [text for text in goldens if text not in set(chosen)]
    long = [text for text in rest if len(goldens[text]["chunks"]) > 1]
    rng = random.Random(0)
    chosen += rng.sample([text for text in rest if len(goldens[text]["chunks"]) <= 1], SAMPLE)
    chosen += rng.sample(long, LONG_SAMPLE)
    write(OUT, HEADER, [record(goldens[text]) for text in chosen])

    kokoro = load(KOKORO_GOLDENS)
    hints = [text for text in kokoro if text not in goldens]
    # Python leaves out the end of words this long
    cut = {text for text, golden in kokoro.items() if any(len(chunk) == 510 for chunk in golden["chunks"])}
    chosen = [text for text in hints + chosen if text not in cut]
    write(KOKORO_OUT, KOKORO_HEADER, [record(kokoro[text]) for text in chosen])


if __name__ == "__main__":
    main()
