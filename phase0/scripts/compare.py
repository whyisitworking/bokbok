"""Grade a port's outputs against the goldens.

Synthesis:
    python scripts/compare.py synth --golden goldens/nano --candidate out/nano --tier exact
    python scripts/compare.py synth --golden goldens/nano --from-golden ort_int8 --tier reduced   # calibrate

  The candidate directory holds <case>.npz files using the golden key names for each chunk i
  (c<i>.durations and c<i>.wav required; any other c<i>.<stage> present is checked too). Cases missing from
  the candidate are reported as failures. `--from-golden ort_int8|ort_int4` grades the official ONNX
  outputs stored in the goldens instead, which is how the `reduced` tier floor is calibrated.

Front end:
    python scripts/compare.py frontend --golden goldens/frontend_v1.jsonl --candidate out/frontend_v1.jsonl

  Same JSONL schema; `normalised`, `chunks` and `tokens` must match exactly.

Exit status 0 when everything passes, 1 otherwise. --json writes the full report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kitten_ref.metrics import compare_chunk  # noqa: E402


def split_chunks(z) -> dict[int, dict]:
    chunks: dict[int, dict] = {}
    for k in z.files:
        if k.startswith("c") and "." in k:
            idx, name = k.split(".", 1)
            if idx[1:].isdigit() and idx[1:] == str(int(idx[1:])):      # "c1", never "c01"
                chunks.setdefault(int(idx[1:]), {})[name] = z[k]
    return chunks


def synth(args) -> int:
    gold_dir = Path(args.golden)
    manifest = json.loads((gold_dir / "manifest.json").read_text())
    cases = args.cases or list(manifest["cases"])
    reports, failed = [], 0
    for case in cases:
        gold = split_chunks(np.load(gold_dir / f"{case}.npz"))
        if args.from_golden:
            p = args.from_golden + "."
            cand = {i: {k[len(p):]: v for k, v in ch.items() if k.startswith(p)} for i, ch in gold.items()}
        else:
            path = Path(args.candidate) / f"{case}.npz"
            if not path.exists():
                print(f"FAIL {case}: no candidate file {path}")
                failed += 1
                reports.append({"case": case, "ok": False, "error": "missing"})
                continue
            cand = split_chunks(np.load(path))
        extra = sorted(set(cand) - set(gold))
        if extra:
            print(f"FAIL {case}: candidate has chunks the golden does not: {extra}")
            failed += 1
            reports.append({"case": case, "ok": False, "error": f"extra chunks {extra}"})
        for i, g in gold.items():
            if i not in cand:
                print(f"FAIL {case}[{i}]: chunk missing from candidate")
                failed += 1
                reports.append({"case": case, "chunk": i, "ok": False, "error": "chunk missing"})
                continue
            try:
                r = compare_chunk(case, i, cand[i], g, args.tier, manifest["family"])
            except Exception as e:                       # one malformed file must not stop the suite
                print(f"FAIL {case}[{i}]: grader error {type(e).__name__}: {e}")
                failed += 1
                reports.append({"case": case, "chunk": i, "ok": False, "error": repr(e)})
                continue
            failed += not r.ok
            reports.append({"case": case, "chunk": i, "ok": r.ok, "stats": r.stats,
                            "checks": [c.__dict__ for c in r.checks]})
            s = r.stats
            head = f"{'PASS' if r.ok else 'FAIL'} {case}[{i}]"
            summary = (f"dur exact {s.get('dur_exact_frac', 0):.0%} max±{s.get('dur_max_abs', '?')}  "
                       f"log-mel corr {s.get('logmel_corr', float('nan')):.4f}"
                       + (f"  SNR {s['wav_snr_db']:.1f} dB" if "wav_snr_db" in s else ""))
            print(f"{head:<28} {summary}")
            for c in r.checks:
                if not c.ok or args.verbose:
                    print(f"    {'ok ' if c.ok else 'BAD'} {c.name}: {c.detail}")
    n = len(reports)
    print(f"\n{n - failed}/{n} chunks pass ({args.tier} tier, {manifest['family']})")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=1, default=float) + "\n")
    return int(failed > 0)


def frontend(args) -> int:
    gold = [json.loads(ln) for ln in Path(args.golden).read_text(encoding="utf-8").splitlines() if ln.strip()]
    cand = {}
    for ln in Path(args.candidate).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            cand[row["text"]] = row
    failed, rows = 0, []
    for g in gold:
        c = cand.get(g["text"])
        bad = ["missing"] if c is None else [f for f in ("normalised", "chunks", "tokens") if c.get(f) != g[f]]
        failed += bool(bad)
        rows.append({"text": g["text"], "ok": not bad, "fields": bad})
        if bad:
            print(f"FAIL {g['text']!r}: {', '.join(bad)}")
            for f in bad:
                if c is not None:
                    print(f"    golden    {f}: {g[f]}\n    candidate {f}: {c.get(f)}")
    print(f"\n{len(gold) - failed}/{len(gold)} front-end lines match")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    return int(failed > 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--golden", required=True)
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--candidate")
    src.add_argument("--from-golden", choices=["ort_int8", "ort_int4"])
    s.add_argument("--tier", choices=["exact", "reduced"], default="exact")
    s.add_argument("--cases", nargs="*")
    s.add_argument("--json")
    s.add_argument("-v", "--verbose", action="store_true")
    f = sub.add_parser("frontend")
    f.add_argument("--golden", required=True)
    f.add_argument("--candidate", required=True)
    f.add_argument("--json")
    args = ap.parse_args()
    return synth(args) if args.cmd == "synth" else frontend(args)


if __name__ == "__main__":
    sys.exit(main())
