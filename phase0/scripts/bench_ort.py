"""Baseline: the official ONNX graphs under ONNX Runtime, on the golden inputs. The number a port has to beat.

Needs only numpy + onnxruntime (no torch), so it runs as-is on a Raspberry Pi or any laptop:

    pip install numpy onnxruntime
    python scripts/bench_ort.py --families pico nano --threads 1 4 --out baselines/$(hostname).json

For each family, weight format (int8, int4) and thread count it runs every golden case's chunks (same tokens,
style, speed as the goldens), and reports per case: model load time, first-call latency, median of --repeats
warm calls, real-time factor (synthesis time / audio duration), and process peak RSS.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
SR = 24000


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024     # bytes on macOS, KiB on Linux


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        for ln in open("/proc/cpuinfo"):
            if ln.lower().startswith(("model name", "hardware", "cpu part")):
                return ln.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "?"


def bench(family: str, weights: str, threads: int, repeats: int, cases: list[str] | None) -> dict:
    gold = ROOT / "goldens" / family
    manifest = json.loads((gold / "manifest.json").read_text())
    cfg = json.loads((ROOT / "models" / family / "config.json").read_text())["languages"]["en"]
    path = ROOT / "models" / family / (cfg.get("model_files") or {"int8": cfg["model_file"]})[weights]
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0
    rows = []
    for case in cases or list(manifest["cases"]):
        z = np.load(gold / f"{case}.npz")
        speed = float(manifest["cases"][case].get("speed", 1.0))
        chunks = sorted({int(k[1:k.index(".")]) for k in z.files if k.startswith("c") and k.endswith(".tokens")})
        feeds = [{"input_ids": z[f"c{i}.tokens"][None].astype(np.int64), "style": z[f"c{i}.style"].astype(np.float32),
                  "speed": np.asarray([speed], np.float32)} for i in chunks]
        t = time.perf_counter()
        out = [sess.run(None, f) for f in feeds]
        first = time.perf_counter() - t
        audio_s = sum(o[0].size for o in out) / SR
        warm = []
        for _ in range(repeats):
            t = time.perf_counter()
            for f in feeds:
                sess.run(None, f)
            warm.append(time.perf_counter() - t)
        med = statistics.median(warm)
        rows.append({"case": case, "chunks": len(chunks), "audio_s": round(audio_s, 3),
                     "first_call_s": round(first, 4), "median_s": round(med, 4), "rtf": round(med / audio_s, 4),
                     "x_realtime": round(audio_s / med, 1)})
    total_audio = sum(r["audio_s"] for r in rows)
    total_time = sum(r["median_s"] for r in rows)
    return {"family": family, "weights": weights, "threads": threads, "load_s": round(load_s, 3),
            "model_mb": round(path.stat().st_size / 2 ** 20, 1), "rtf_overall": round(total_time / total_audio, 4),
            "process_peak_rss_mb_so_far": round(peak_rss_mb(), 1), "cases": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["pico", "nano", "mini"])
    ap.add_argument("--weights", nargs="+", default=["int8", "int4"])
    ap.add_argument("--threads", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--out")
    args = ap.parse_args()
    result = {"machine": {"cpu": cpu_name(), "arch": platform.machine(), "system": platform.platform(),
                          "cores": os.cpu_count(), "onnxruntime": ort.__version__,
                          "python": platform.python_version()},
              "date": time.strftime("%Y-%m-%d"), "runs": []}
    print(f"{result['machine']['cpu']} ({result['machine']['arch']}, {result['machine']['cores']} cores), "
          f"onnxruntime {ort.__version__}")
    for fam in args.families:
        for w in args.weights:
            for th in args.threads:
                r = bench(fam, w, th, args.repeats, args.cases)
                result["runs"].append(r)
                worst = max(r["cases"], key=lambda c: c["rtf"])
                print(f"  {fam:<5} {w:<5} {th} thr  RTF {r['rtf_overall']:.4f} ({1 / r['rtf_overall']:.1f}x realtime)"
                      f"  first call on '{r['cases'][0]['case']}' {r['cases'][0]['first_call_s'] * 1000:.0f} ms"
                      f"  worst case {worst['case']} RTF {worst['rtf']:.4f}  load {r['load_s'] * 1000:.0f} ms")
    print(f"  peak RSS {peak_rss_mb():.0f} MB (whole process, all runs; run one family/format per process "
          f"for a per-model figure)")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
