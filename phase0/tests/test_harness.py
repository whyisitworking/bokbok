"""Tests of the Phase 0 harness itself: the reference is faithful, the goldens reproduce, and the acceptance
tiers accept what they should and reject what they should. Run: .venv/bin/python -m pytest -q tests
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kitten_ref.metrics import compare_chunk, logmel_corr  # noqa: E402
from kitten_ref.reference import NOISE_KEYS, NoiseTape, Reference  # noqa: E402
from compare import split_chunks  # noqa: E402

FAMILY = "pico"                      # smallest model keeps the suite fast; the scripts cover all three
CASES = ("hello", "names")


@pytest.fixture(scope="module")
def ref():
    return Reference(FAMILY)


def golden(case):
    return split_chunks(np.load(ROOT / "goldens" / FAMILY / f"{case}.npz"))


def tape_of(g):
    return NoiseTape("replay", tape={k: g[k] for k in NOISE_KEYS})


def test_noise_tape_contract(ref):
    g = golden("hello")[0]
    S = len(g["wav"])
    assert g["noise.rand_ini"].shape == (1, 9)
    assert g["noise.sine"].shape == (1, S, 9)
    assert g["noise.source"].shape == (1, S, 1)
    assert S == 600 * int(g["durations"].sum())


@pytest.mark.parametrize("case", CASES)
def test_reference_is_upstream_decoder(ref, case):
    """With the same noise, the instrumented forward equals the unmodified upstream decoder bit for bit."""
    g = golden(case)[0]
    mine = ref.forward(g["tokens"].tolist(), g["style"], 1.0, tape_of(g), full=False)
    cap = {}
    h = ref.model.net.decoder.register_forward_hook(lambda m, i, o: cap.update(inp=[x.detach() for x in i]))
    torch.manual_seed(0)
    _, dur = ref.model(g["tokens"].tolist(), g["style"], 1.0)        # upstream TorchModel, own noise
    h.remove()
    assert np.array_equal(dur, mine["durations"])
    with torch.no_grad(), tape_of(g).active():
        wav = ref.model.net.decoder(*cap["inp"]).reshape(-1).numpy()
    assert np.array_equal(wav, mine["wav"])


@pytest.mark.parametrize("case", CASES)
def test_goldens_reproduce(ref, case):
    """Regenerating a golden on this machine gives the stored tensors (passes the exact tier)."""
    for i, g in golden(case).items():
        t = ref.forward(g["tokens"].tolist(), g["style"], 1.0, tape_of(g), full=True)
        t["tokens"] = g["tokens"]                       # the exact tier requires the port to echo its input
        r = compare_chunk(case, i, t, g, "exact")
        assert r.ok, [c.detail for c in r.checks if not c.ok]
        assert np.array_equal(t["wav"], g["wav"])


def test_official_int8_passes_reduced():
    for case in CASES:
        for i, g in golden(case).items():
            cand = {k[len("ort_int8."):]: v for k, v in g.items() if k.startswith("ort_int8.")}
            assert compare_chunk(case, i, cand, g, "reduced").ok
            assert not compare_chunk(case, i, cand, g, "exact").ok


def test_wrong_voice_fails_both(ref):
    g = golden("names")[0]
    voices = list(ref.voices)
    meta = json.loads((ROOT / "goldens" / FAMILY / "manifest.json").read_text())["cases"]["names"]
    other = voices[(voices.index(meta["voice_key"]) + 1) % len(voices)]
    t = ref.forward(g["tokens"].tolist(), ref.style(other, len(g["tokens"])), 1.0, NoiseTape("record", 0), full=False)
    for tier in ("exact", "reduced"):
        assert not compare_chunk("names", 0, t, g, tier).ok


def test_missing_outputs_fail():
    g = golden("hello")[0]
    assert not compare_chunk("hello", 0, {"durations": g["durations"]}, g, "reduced").ok


def test_aligned_logmel_ignores_a_one_frame_shift():
    """Moving one token's frame to its neighbour shifts the audio by 25 ms; the aligned metric should not care
    much, the unaligned one does."""
    g = golden("names")[0]
    d = g["durations"].copy()
    j = int(np.argmax(d[1:-1] > 2)) + 1
    w = g["wav"]
    cut = int(d[:j].sum()) * 600
    shifted = np.concatenate([w[:cut], np.zeros(600, np.float32), w[cut:]])  # token j-1 one frame longer
    d2 = d.copy()
    d2[j - 1] += 1
    aligned = logmel_corr(shifted, w, d2, d)
    plain = logmel_corr(shifted, w)
    assert aligned > 0.98 > plain or aligned > plain + 0.01


def test_frontend_goldens(ref):
    rows = [json.loads(ln) for ln in (ROOT / "goldens" / "frontend_v1.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows[:15]:
        chunks, g2p = ref.phonemize(row["text"])
        assert g2p.text == row["normalised"]
        assert chunks == row["chunks"]
        assert [ref.tokens(c) for c in chunks] == row["tokens"]


# ---- regressions from the code review -----------------------------------------------------------------------
def _ort_candidate(g):
    return {k[len("ort_int8."):]: v for k, v in g.items() if k.startswith("ort_int8.")}


def test_appended_garbage_fails_every_tier():
    g = golden("names")[0]
    cand = _ort_candidate(g)
    cand["wav"] = np.concatenate([cand["wav"], np.random.default_rng(0).normal(size=24000 * 5).astype(np.float32)])
    for tier in ("exact", "reduced"):
        r = compare_chunk("names", 0, dict(cand, tokens=g["tokens"]), g, tier)
        assert not r.ok and any(c.name == "wav.length" and not c.ok for c in r.checks)


def test_batched_outputs_fail_cleanly():
    g = golden("names")[0]
    cand = _ort_candidate(g)
    cand["wav"] = cand["wav"][None]                       # [1, S], the ONNX graph's own output shape
    r = compare_chunk("names", 0, cand, g, "reduced")     # must not raise
    assert not r.ok and any("1-D" in c.detail for c in r.checks)


def test_io_goldens_carry_prosody():
    """F0 and N are in every golden, so the prosody path is checked at speed != 1 and on long text too."""
    for case in ("fast", "slow", "long_chunked"):
        for g in golden(case).values():
            assert g["F0"].shape == (1, 2 * int(g["durations"].sum()))
            assert g["N"].shape == g["F0"].shape


def test_tape_replays_twice(ref):
    g = golden("hello")[0]
    tape = tape_of(g)
    a = ref.forward(g["tokens"].tolist(), g["style"], 1.0, tape, full=False)
    b = ref.forward(g["tokens"].tolist(), g["style"], 1.0, tape, full=False)
    assert np.array_equal(a["wav"], b["wav"])
