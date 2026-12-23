"""Generate the fp32 golden files a native port is tested against.

    python scripts/make_goldens.py                       # all families, all cases, front-end corpus
    python scripts/make_goldens.py --families nano --cases hello numbers

Writes
  goldens/<family>/<case>.npz      per chunk i: c<i>.<stage> for every stage in reference.STAGES (full cases)
                                   or the I/O subset, c<i>.noise.*, c<i>.ort_int8.{wav,durations},
                                   c<i>.ort_int4.{wav,durations}; plus `audio` (the final concatenated output)
  goldens/<family>/manifest.json   case metadata, phonemes, shapes, model revision, library versions
  goldens/frontend_<v>.jsonl       text -> normalised text -> phoneme chunks -> token ids, per phonemizer
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kitten_ref.reference import ALL_FAMILIES, MODELS, Reference, open_reference  # noqa: E402

GOLDENS = ROOT / "goldens"
IO_STAGES = ("tokens", "style", "dur_raw", "durations", "F0", "N", "wav", "audio")


def ort_session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_run(sess, tokens, style, speed):
    wav, dur = sess.run(None, {"input_ids": np.asarray([tokens], np.int64), "style": style.astype(np.float32),
                               "speed": np.asarray([speed], np.float32)})
    return wav.reshape(-1).astype(np.float32), dur.reshape(-1).astype(np.int64)


def versions() -> dict:
    import onnxruntime
    import torch
    import transformers
    import misaki
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "misaki": getattr(misaki, "__version__", "?"), "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__, "machine": platform.machine(), "system": platform.system(),
            "upstream": "KittenML/KittenTTS@7dbd28f"}


def make_family(family: str, cases: list[dict]) -> None:
    ref = open_reference(family)
    out_dir = GOLDENS / family
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = ref.config["languages"]["en"]
    files = entry["model_files"] if "model_files" in entry else {"int8": entry["model_file"]}
    sessions = {w: ort_session(ref.dir / f) for w, f in files.items()}
    revisions = json.loads((MODELS / "revisions.json").read_text())
    manifest = {"family": family, "model": revisions.get(family), "versions": versions(),
                "stages": {}, "cases": {}}
    from kitten_ref.reference import STAGES
    manifest["stages"] = STAGES

    for case in cases:
        t0 = time.perf_counter()
        voice = ref.case_voice(case.get("voice"), case.get("seed", 0))
        chunks, audio, g2p = ref.synthesize(case["text"], voice, case.get("speed", 1.0),
                                            case.get("seed", 0), full=case.get("full", False))
        arrays, meta_chunks = {"audio": audio}, []
        for i, ch in enumerate(chunks):
            t = ch.tensors
            keep = t if case.get("full") else {k: v for k, v in t.items()
                                                if k in IO_STAGES or k.startswith("noise.")}
            for k, v in keep.items():
                arrays[f"c{i}.{k}"] = v
            for w, sess in sessions.items():
                wav, dur = ort_run(sess, t["tokens"].tolist(), t["style"], case.get("speed", 1.0))
                arrays[f"c{i}.ort_{w}.wav"], arrays[f"c{i}.ort_{w}.durations"] = wav, dur
            meta_chunks.append({"phonemes": ch.phonemes, "n_tokens": int(len(t["tokens"])),
                                "frames": int(t["durations"].sum()), "samples": int(len(t["wav"])),
                                "style_row": int(min(len(t["tokens"]) - 1,
                                                     ref.voice_rows(voice).shape[0] - 1))})
        np.savez(out_dir / f"{case['id']}.npz", **arrays)
        manifest["cases"][case["id"]] = {
            **{k: case[k] for k in ("text", "voice", "speed", "seed", "full") if k in case},
            "voice_key": voice, "normalised": g2p.text,
            "fallback": [list(x) for x in g2p.fallback], "skipped": g2p.skipped, "dropped": g2p.dropped,
            "chunks": meta_chunks, "audio_samples": int(len(audio)),
            "keys": {k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()}}
        print(f"  {family}/{case['id']}: {len(chunks)} chunk(s), {len(audio) / 24000:.2f} s audio, "
              f"{time.perf_counter() - t0:.1f} s")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")


def make_frontend(lines: list[str]) -> None:
    """One file per phonemizer version (v1: pico, nano; v2: mini)."""
    for version, family in (("v1", "nano"), ("v2", "mini")):
        ref = Reference.__new__(Reference)          # front end only: skip loading the network
        ref.family, ref.dir = family, MODELS / family
        ref.config = json.loads((ref.dir / "config.json").read_text())
        ref.vocab = json.loads((ref.dir / ref.config.get("vocab", "vocab.json")).read_text())
        ref._frontend = None
        assert ref.config.get("phonemizer", "v1") == version, (family, version)
        with open(GOLDENS / f"frontend_{version}.jsonl", "w", encoding="utf-8") as f:
            for text in lines:
                chunks, g2p = ref.phonemize(text)
                f.write(json.dumps({"text": text, "normalised": g2p.text, "chunks": chunks,
                                    "tokens": [ref.tokens(c) for c in chunks],
                                    "fallback": [list(x) for x in g2p.fallback],
                                    "skipped": g2p.skipped, "dropped": g2p.dropped},
                                   ensure_ascii=False) + "\n")
        print(f"  frontend_{version}.jsonl: {len(lines)} lines")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=list(ALL_FAMILIES))
    ap.add_argument("--cases", nargs="*", help="case ids (default: all)")
    ap.add_argument("--skip-frontend", action="store_true")
    args = ap.parse_args()
    GOLDENS.mkdir(exist_ok=True)
    cases = json.loads((ROOT / "cases" / "en_cases.json").read_text())["cases"]
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases]
    if not args.skip_frontend:
        lines = [ln.strip() for ln in (ROOT / "cases" / "frontend_corpus.txt").read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")]
        make_frontend(lines)
    for fam in args.families:
        print(fam)
        make_family(fam, cases)


if __name__ == "__main__":
    main()
