#!/usr/bin/env python
"""Pack everything the English text front end needs into one mmappable file (.ktf).

Sources, all as pinned in requirements.txt and weights/revisions.json (the same objects the Python reference loads):
  * misaki 0.9.4 US lexicon: us_gold.json / us_silver.json, after Lexicon.grow_dictionary
  * CMUdict in misaki's alphabet: <model>/g2p/cmu_misaki_us.json
  * the BART G2P: <model>/g2p/g2p_bart_en_us/
  * spaCy en_core_web_sm 3.8.0: tokenizer rules and patterns, lexeme_norm lookups, the symbol
    table, and the tok2vec + tagger weights
  * the model's phoneme vocab: <model>/vocab.json

The container is the library's KTW1 format (see convert_weights.py): kind 0 = f32 tensor,
kind 3 = raw bytes. String maps are "STB1" sorted tables (keys sorted by UTF-8 bytes):
    b"STB1" u32 count | u32 key_off[count+1] | u32 val_off[count+1] | key bytes | value bytes
Lexicon values: b"\\x00" + phonemes, or b"\\x01" + entries joined by \\x1d, each tag \\x1f value,
value \\x1e meaning None. Tokenizer rules: tokens joined by \\x1d, each orth \\x1f norm.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

REC = struct.Struct("<80sII4IQQQ")   # = convert_weights.REC
KIND_PLAIN, KIND_BYTES = 0, 3


class Pack:
    def __init__(self):
        self.items = []

    def f32(self, name, a):
        a = np.ascontiguousarray(a, dtype=np.float32)
        self.items.append((name, KIND_PLAIN, a.shape, a.tobytes()))

    def raw(self, name, b: bytes):
        self.items.append((name, KIND_BYTES, (len(b),), bytes(b)))

    def save(self, path: Path):
        n = len(self.items)
        head = 16 + n * REC.size
        off = (head + 63) // 64 * 64
        recs, blobs = [], []
        for name, kind, shape, data in self.items:
            assert len(name.encode()) < 80, name
            dims = list(shape) + [1] * (4 - len(shape))
            recs.append(REC.pack(name.encode(), kind, len(shape), *dims, off, len(data), 0))
            blobs.append((off, data))
            off = (off + len(data) + 63) // 64 * 64
        buf = bytearray(off)
        buf[:16] = b"KTW1" + struct.pack("<III", 1, n, 0)
        for i, r in enumerate(recs):
            buf[16 + i * REC.size: 16 + (i + 1) * REC.size] = r
        for o, d in blobs:
            buf[o:o + len(d)] = d
        path.write_bytes(bytes(buf))
        return off


def str_table(d: dict[bytes, bytes]) -> bytes:
    keys = sorted(d)
    kb, vb = bytearray(), bytearray()
    koff, voff = [0], [0]
    for k in keys:
        kb += k
        koff.append(len(kb))
        vb += d[k]
        voff.append(len(vb))
    assert len(kb) < 2 ** 32 and len(vb) < 2 ** 32
    n = len(keys)
    return (b"STB1" + struct.pack("<I", n) + struct.pack(f"<{n + 1}I", *koff)
            + struct.pack(f"<{n + 1}I", *voff) + bytes(kb) + bytes(vb))


CTRL = {"\x1d", "\x1e", "\x1f"}


def enc_lex_value(v) -> bytes:
    if isinstance(v, str):
        assert not (set(v) & CTRL)
        return b"\x00" + v.encode()
    parts = []
    for tag, ps in v.items():
        assert not (set(tag) & CTRL) and (ps is None or not (set(ps) & CTRL))
        parts.append(tag.encode() + b"\x1f" + (b"\x1e" if ps is None else ps.encode()))
    return b"\x01" + b"\x1d".join(parts)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    ap.add_argument("--model-dir", default=str(root / "weights/nano"))
    ap.add_argument("--out", default=str(root.parent / "models/en_frontend.ktf"))
    a = ap.parse_args()
    model = Path(a.model_dir)
    P = Pack()

    # ---- misaki lexicon (grown exactly as misaki.en.Lexicon does) ----
    from misaki import en
    lx = en.Lexicon(False)
    for name, d in (("lex.gold", lx.golds), ("lex.silver", lx.silvers)):
        P.raw(name, str_table({k.encode(): enc_lex_value(v) for k, v in d.items()}))
    cmu = json.loads((model / "g2p" / "cmu_misaki_us.json").read_text(encoding="utf-8"))
    P.raw("lex.cmu", str_table({k.encode(): v.encode() for k, v in cmu.items()}))

    # ---- spaCy: tokenizer, lexeme norms, symbols, tok2vec + tagger ----
    import spacy
    from spacy.attrs import ORTH, NORM
    from spacy.symbols import IDS
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    assert nlp.pipe_names == ["tok2vec", "tagger"], nlp.pipe_names
    tok = nlp.tokenizer
    assert tok.token_match is None and tok.faster_heuristics
    rules = {}
    for s, subs in tok.rules.items():
        toks = []
        for spec in subs:
            assert set(spec) <= {ORTH, NORM}, spec
            toks.append(spec[ORTH].encode() + b"\x1f" + spec.get(NORM, "").encode())
        rules[s.encode()] = b"\x1d".join(toks)
    P.raw("spacy.rules", str_table(rules))
    for name in ("prefix_search", "suffix_search", "infix_finditer", "url_match"):
        P.raw(f"spacy.{name}", getattr(tok, name).__self__.pattern.encode())
    table = nlp.vocab.lookups.get_table("lexeme_norm")
    keys = sorted(int(k) for k in table.keys())
    vals = {int(k): v for k, v in table.items()}
    P.raw("spacy.norm", str_table({struct.pack(">Q", k): vals[k].encode() for k in keys}))
    # NORM getter = add_lookups(add_lookups(lower, BASE_NORMS), lexeme_norm): table, then BASE_NORMS, then lower
    from spacy.lang.norm_exceptions import BASE_NORMS
    P.raw("spacy.base_norms", str_table({k.encode(): v.encode() for k, v in BASE_NORMS.items()}))
    P.raw("spacy.symbols", str_table({s.encode(): struct.pack("<Q", i) for s, i in IDS.items() if s}))

    t2v = nlp.get_pipe("tok2vec").model
    embeds = [m for m in t2v.walk() if m.name == "hashembed"]
    assert [m.attrs["seed"] for m in embeds] == [8, 9, 10, 11, 12, 13]
    seeds = []
    for i, m in enumerate(embeds):
        P.f32(f"t2v.embed{i}", m.get_param("E"))
        seeds.append(m.attrs["seed"])
    maxouts = [m for m in t2v.walk() if m.name == "maxout"]
    lns = [m for m in t2v.walk() if m.name == "layernorm"]
    assert len(maxouts) == 5 and len(lns) == 5
    for i, (mx, ln) in enumerate(zip(maxouts, lns)):
        P.f32(f"t2v.mx{i}.W", mx.get_param("W"))       # [nO, nP, nI]
        P.f32(f"t2v.mx{i}.b", mx.get_param("b"))       # [nO, nP]
        P.f32(f"t2v.ln{i}.G", ln.get_param("G"))
        P.f32(f"t2v.ln{i}.b", ln.get_param("b"))
    tagger = nlp.get_pipe("tagger")
    sm = [m for m in tagger.model.walk() if m.name == "softmax"][0]
    assert sm.attrs["softmax_normalize"] is False
    P.f32("tagger.W", sm.get_param("W"))
    P.f32("tagger.b", sm.get_param("b"))
    P.raw("tagger.labels", "\n".join(tagger.labels).encode())
    P.raw("t2v.seeds", struct.pack("<6I", *seeds))

    # ---- BART G2P ----
    from safetensors.numpy import load_file
    bdir = model / "g2p" / "g2p_bart_en_us"
    cfg = json.loads((bdir / "config.json").read_text())
    assert (cfg["d_model"], cfg["encoder_layers"], cfg["decoder_layers"], cfg["encoder_attention_heads"],
            cfg["decoder_attention_heads"], cfg["activation_function"], cfg["scale_embedding"]) == \
        (128, 1, 1, 1, 1, "gelu", False)
    for k, v in load_file(str(bdir / "model.safetensors")).items():
        k = k.replace("model.", "", 1).replace("layers.0.", "")
        P.f32(f"bart.{k}", v)
    P.raw("bart.graphemes", cfg["grapheme_chars"].encode())
    P.raw("bart.phonemes", cfg["phoneme_chars"].encode())
    P.raw("bart.max_len", struct.pack("<I", cfg["max_position_embeddings"]))

    # ---- the model's phoneme vocab ----
    vocab = json.loads((model / "vocab.json").read_text(encoding="utf-8"))
    P.raw("vocab", str_table({k.encode(): struct.pack("<I", v) for k, v in vocab.items()}))

    out = Path(a.out)
    size = P.save(out)
    print(f"wrote {out}: {size / 1e6:.1f} MB, {len(P.items)} records")


if __name__ == "__main__":
    main()
