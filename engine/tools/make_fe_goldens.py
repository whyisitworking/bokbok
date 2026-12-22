#!/usr/bin/env python
"""Run the Python reference front end (KittenTTS' kittentts2_tiny.frontend, as pinned in phase0) over a
corpus and record every stage the C++ port must reproduce, one JSON line per text:

  text      input
  norm      tts_norm.normalize(text)
  sp        spaCy tokens of misaki's preprocessed norm text: [orth, whitespace, tag, NORM, PREFIX,
            SUFFIX, SHAPE, SPACY, IS_SPACE] (feature ids as decimal strings)
  misaki    misaki G2P string for the norm text (before the training FOLD table and vocab filter)
  phonemes, fallback, skipped, dropped    the G2PResult of the whole front end
  chunks, tokens                          phoneme chunks and the model's token ids (v1 vocab)

Usage: make_fe_goldens.py [--corpus engine/tests/fe/corpus.jsonl] [--out engine/tests/fe/goldens.jsonl]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase0" / "third_party" / "KittenTTS"))

END_TOKEN = 10
MAX_RUN = 80   # runs without whitespace get a space every 80 characters (not in the Python)


def limit_runs(text: str) -> str:
    out, run = [], 0
    for c in text:
        if c.isspace():
            run = 0
        else:
            run += 1
            if run > MAX_RUN:
                out.append(" ")
                run = 1
        out.append(c)
    return "".join(out)


def reference_input(text: str) -> str:
    """What to give the Python so that it does the same as the port, which breaks long runs inside the
    normaliser: after NFKC, quotes, links and e-mails, all of which are already final then."""
    s = unicodedata.normalize("NFKC", text)
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", " - "),
                 ("\u2013", "-"), ("\u2026", "...")):
        s = s.replace(a, b)
    s = re.sub(r"https?://\S+|www\.\S+", " link ", s)
    s = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", " email address ", s)
    broken = limit_runs(s)
    return text if broken == s else broken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "engine/tests/fe/corpus.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "engine/tests/fe/goldens.jsonl"))
    ap.add_argument("--model", default="nano")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from kittenml.kittentts2_tiny.frontend import Frontend
    from kittenml.kittentts2_tiny.frontend.tts_norm import normalize
    from misaki import en

    mdir = ROOT / "phase0" / "models" / a.model
    cfg = json.loads((mdir / "config.json").read_text())
    vocab = json.loads((mdir / cfg.get("vocab", "vocab.json")).read_text(encoding="utf-8"))
    fe = Frontend(cfg.get("phonemizer", "v1"), vocab, str(mdir / cfg.get("g2p_dir", "g2p")))
    g2p = fe.g2p("en")              # EnglishG2P
    nlp = g2p.g2p.nlp
    cols = ["NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE"]

    texts = [json.loads(l)["text"] for l in open(a.corpus, encoding="utf-8")]
    if a.limit:
        texts = texts[:a.limit]
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for i, text in enumerate(texts):
            src = reference_input(text)
            norm = normalize(src)
            pre = en.G2P.preprocess(norm)[0]
            doc = nlp(pre)
            arr = doc.to_array(cols)
            sp = [[t.text, t.whitespace_, t.tag_] + [str(int(x)) for x in arr[j]] for j, t in enumerate(doc)]
            misaki_ps = g2p.g2p(norm)[0]
            chunks, rep = fe(src, "en")
            toks = []
            for c in chunks:
                ids = []
                for ch in c:
                    if ch in vocab:
                        ids.append(vocab[ch])
                    elif ch in "()":
                        ids.append(vocab[","])
                toks.append([0] + ids + [END_TOKEN, 0])
            f.write(json.dumps(dict(text=text, norm=norm, sp=sp, misaki=misaki_ps, phonemes=rep.phonemes,
                                    fallback=[list(x) for x in rep.fallback], skipped=rep.skipped,
                                    dropped=rep.dropped, chunks=chunks, tokens=toks),
                               ensure_ascii=False) + "\n")
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    print(f"wrote {a.out}: {len(texts)} texts in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
