"""Write a candidate directory from the reference itself, perturbed the way another implementation would be. Used to check that
the acceptance tiers separate what they should, and as a worked example of the candidate file format.

    python perturb.py --family nano --mode threads4 --out out/nano_threads4
    python compare.py synth --golden goldens/nano --candidate out/nano_threads4 --tier exact

Modes (all replay the golden noise tape, as the library does in these tests):
  threads4      fp32, 4 intra-op threads. (PyTorch CPU kernels turn out to be thread-count invariant here, so
                this is bit-exact; kept as a sanity check.)
  ulp_jitter    fp32 with every weight perturbed by ~4 ULP: the rounding differences another engine's
                summation order and fused kernels produce. Must pass exact.
  fp16_decoder  decoder weights and layer outputs rounded to fp16 (fp32 accumulation), sine source and STFT
                kept fp32, duration path fp32, like the library's half precision. Expected to fail exact and pass reduced.
  fp16_all      everything in fp16, including the duration path. Shows why the duration path stays fp32.
  wrong_voice   another voice's style vector. Must fail both tiers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare import split_chunks
from metrics import POST_DURATION, PRE_DURATION
from original.kitten import NOISE_KEYS, NoiseTape, Reference, TapeShapeError

ROOT = Path(__file__).resolve().parent
MODES = ("threads4", "ulp_jitter", "fp16_decoder", "fp16_all", "wrong_voice")


def _fp16_storage(module: torch.nn.Module, skip=()) -> None:
    """Emulate fp16 storage with fp32 accumulation: weights rounded to fp16, and every leaf layer's output
    rounded to fp16 before the next layer reads it. Submodules whose name contains a `skip` entry stay fp32."""
    rnd = lambda t: t.half().float() if torch.is_tensor(t) and t.is_floating_point() else t
    with torch.no_grad():
        for name, p in module.named_parameters():
            if not any(k in name for k in skip):
                p.copy_(rnd(p))
    for name, sub in module.named_modules():
        if len(list(sub.children())) == 0 and not any(k in name for k in skip):
            sub.register_forward_hook(
                lambda _m, _i, o: rnd(o) if torch.is_tensor(o) else type(o)(rnd(x) for x in o))


def build(family: str, mode: str) -> Reference:
    ref = Reference(family, threads=4 if mode == "threads4" else 1)
    net = ref.model.net
    if mode == "ulp_jitter":
        g = torch.Generator().manual_seed(1234)
        with torch.no_grad():
            for p in net.parameters():
                p.mul_(1 + 4 * 2.0 ** -23 * torch.randn(p.shape, generator=g))
    if mode in ("fp16_decoder", "fp16_all"):
        # the harmonic source and the STFT keep fp32: phase accumulation is the one place fp16 cannot work
        _fp16_storage(net["decoder"], skip=("m_source", "stft"))
    if mode == "fp16_all":
        for k in ("text_encoder", "bert", "bert_encoder", "predictor"):
            _fp16_storage(net[k])
    return ref


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="*")
    args = ap.parse_args()
    gold_dir = ROOT / "goldens" / args.family
    manifest = json.loads((gold_dir / "manifest.json").read_text())
    ref = build(args.family, args.mode)
    voices = list(ref.voices)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for case in args.cases or list(manifest["cases"]):
        meta = manifest["cases"][case]
        gold = split_chunks(np.load(gold_dir / f"{case}.npz"))
        arrays = {}
        for i, g in gold.items():
            style = g["style"]
            if args.mode == "wrong_voice":
                other = voices[(voices.index(meta["voice_key"]) + 1) % len(voices)]
                style = ref.style(other, len(g["tokens"]))
            tape = NoiseTape("replay", tape={k: g[k] for k in NOISE_KEYS})
            try:
                t = ref.forward(g["tokens"].tolist(), style, meta.get("speed", 1.0), tape, full=bool(meta.get("full")))
            except TapeShapeError:
                # durations changed, so the frame count and the tape's shapes no longer match: fall back
                # to fresh noise of the right shape, as the library does outside of tests
                t = ref.forward(g["tokens"].tolist(), style, meta.get("speed", 1.0), NoiseTape("record", seed=0),
                                full=bool(meta.get("full")))
            for k, v in t.items():
                if k in PRE_DURATION or k in POST_DURATION or k == "durations":
                    arrays[f"c{i}.{k}"] = v
            arrays[f"c{i}.tokens"] = g["tokens"]
        np.savez(out / f"{case}.npz", **arrays)
        print(f"  {case}")


if __name__ == "__main__":
    main()
