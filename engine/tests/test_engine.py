"""Engine-level tests against the Phase 0 goldens. Run from phase0/ with its venv, after building the engine
(engine/build/mac) and converting the weights (engine/models/{nano,pico,mini,kokoro}.ktw):

    .venv/bin/python -m pytest -q ../engine/tests/test_engine.py

and for the Rust library, built with `--features probes`, the same with
KT_LIB=../rust/target/release/libkitten_oxide.dylib.
"""
from __future__ import annotations

import ctypes as C
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
PHASE0 = ROOT / "phase0"
sys.path.insert(0, str(ROOT / "engine" / "tools"))
sys.path.insert(0, str(PHASE0))
from run_engine import Engine, golden_chunks, manifest  # noqa: E402

# The C++ engine has only the small decoder. KT_LIB names another library: the Rust one.
SUPPORTED = ("nano", "pico", "mini", "kokoro") if os.environ.get("KT_LIB") else ("nano", "pico")
FAMILIES = [f for f in SUPPORTED if (ROOT / "engine" / "models" / f"{f}.ktw").exists()]

# With Apple's Accelerate, every precision runs as fp32.
ACCELERATE = sys.platform == "darwin" and os.environ.get("KT_ACCELERATE") != "0"


def _compare(family, cand_dir, tier):
    r = subprocess.run([sys.executable, str(PHASE0 / "scripts" / "compare.py"), "synth", "--golden",
                        str(PHASE0 / "goldens" / family), "--candidate", str(cand_dir), "--tier", tier],
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def _write_candidates(eng, family, out, own_noise=False, dumps=True):
    man = manifest(family)
    out.mkdir(parents=True, exist_ok=True)
    for case in man["cases"]:
        res = {}
        for i, ch in sorted(golden_chunks(family, case).items()):
            r = eng.run(ch["tokens"], ch["style"], man["cases"][case]["speed"],
                        None if own_noise else ch["noise.sine"], dumps=dumps)
            res.update({f"c{i}.{k}": v for k, v in r.items()})
        np.savez(out / f"{case}.npz", **res)


@pytest.mark.parametrize("family", FAMILIES)
def test_exact_tier_with_stage_dumps(family, tmp_path):
    _write_candidates(Engine(family, 4), family, tmp_path)
    code, out = _compare(family, tmp_path, "exact")
    assert code == 0, out


def test_own_noise_passes_reduced_tier(tmp_path):
    _write_candidates(Engine("nano", 4), "nano", tmp_path, own_noise=True, dumps=False)
    code, out = _compare("nano", tmp_path, "reduced")
    assert code == 0, out


def test_thread_count_does_not_change_output():
    e1, e4 = Engine("nano", 1), Engine("nano", 4)
    for case in ("names", "long_chunked"):
        ch = golden_chunks("nano", case)[0]
        a = e1.run(ch["tokens"], ch["style"], 1.0, ch["noise.sine"], dumps=False)
        b = e4.run(ch["tokens"], ch["style"], 1.0, ch["noise.sine"], dumps=False)
        assert np.array_equal(a["durations"], b["durations"])
        assert np.array_equal(a["wav"], b["wav"]), case


def test_errors_are_reported_and_context_recovers():
    eng = Engine("nano", 2)
    ch = golden_chunks("nano", "hello")[0]
    tok, st = ch["tokens"], ch["style"]
    with pytest.raises(RuntimeError, match="token id out of range"):
        eng.run(np.array([0, 999, 10, 0]), st, 1.0, dumps=False)
    with pytest.raises(RuntimeError, match="speed"):
        eng.run(tok, st, 0.0, dumps=False)
    with pytest.raises(RuntimeError, match="token count"):
        eng.run(np.zeros(600, np.int64), st, 1.0, dumps=False)
    # wrong-length test noise fails that call only; the next call uses the engine's own noise
    with pytest.raises(RuntimeError, match="noise length"):
        eng.run(tok, st, 1.0, np.zeros(9 * 10, np.float32), dumps=False)
    ok = eng.run(tok, st, 1.0, dumps=False)
    assert ok["wav"].size == 600 * ok["durations"].sum()


def _lib():
    return Engine("nano", 1).L


def test_postprocess_matches_python():
    from kitten_ref.reference import Reference
    L = _lib()
    L.kt_postprocess.restype = C.c_int64
    L.kt_postprocess.argtypes = [C.POINTER(C.c_float), C.c_int64, C.POINTER(C.c_int32), C.c_int, C.c_int,
                                 C.POINTER(C.c_float)]
    for case in ("hello", "one_word", "long_chunked"):
        for i, ch in golden_chunks("nano", case).items():
            for keep in (0, 1):
                wav = np.ascontiguousarray(ch["wav"], np.float32)
                dur = np.ascontiguousarray(ch["durations"], np.int32)
                out = np.zeros_like(wav)
                n = L.kt_postprocess(wav.ctypes.data_as(C.POINTER(C.c_float)), wav.size,
                                     dur.ctypes.data_as(C.POINTER(C.c_int32)), dur.size, keep,
                                     out.ctypes.data_as(C.POINTER(C.c_float)))
                ref = Reference.postprocess(wav, ch["durations"], keep_start=bool(keep))
                assert n == ref.size, (case, i, keep)
                np.testing.assert_allclose(out[:n], ref, rtol=0, atol=1e-7)


def test_voices_file_matches_voice_packs():
    L = _lib()
    L.kt_voices_load.restype = C.c_void_p
    L.kt_voices_load.argtypes = [C.c_char_p]
    L.kt_voices_style.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.POINTER(C.c_float)]
    L.kt_voices_free.argtypes = [C.c_void_p]
    v = L.kt_voices_load(str(ROOT / "engine" / "models" / "nano_en.ktv").encode())
    assert v
    packs = np.load(PHASE0 / "models" / "nano" / "voices_en.npz")
    out = np.zeros(256, np.float32)
    for name in packs.files:
        for n_tok in (1, 14, 600):
            assert L.kt_voices_style(v, name.encode(), n_tok, out.ctypes.data_as(C.POINTER(C.c_float))) == 0
            row = packs[name].reshape(-1, 256)[min(max(n_tok - 1, 0), packs[name].reshape(-1, 256).shape[0] - 1)]
            assert np.array_equal(out, row)
    assert L.kt_voices_style(v, b"nobody", 10, out.ctypes.data_as(C.POINTER(C.c_float))) == -1
    L.kt_voices_free(v)


def test_review_regressions(tmp_path):
    """Code-review findings: corrupt voices files, bad indices, absurd thread counts, stale results."""
    import struct
    eng = Engine("nano", 2)
    L = eng.L
    L.kt_voices_load.restype = C.c_void_p
    L.kt_voices_load.argtypes = [C.c_char_p]
    L.kt_voices_name.restype = C.c_char_p
    L.kt_voices_name.argtypes = [C.c_void_p, C.c_int]
    L.kt_voices_free.argtypes = [C.c_void_p]
    # offset that wraps around when rows*1024 is added
    bad = b"KTV1" + struct.pack("<III", 1, 256, 0) + struct.pack("<32sIIQ", b"x", 1, 0, 2**64 - 256)
    (tmp_path / "bad.ktv").write_bytes(bad + bytes(2048))
    assert not L.kt_voices_load(str(tmp_path / "bad.ktv").encode())
    assert b"corrupt" in L.kt_last_error()
    v = L.kt_voices_load(str(ROOT / "engine" / "models" / "nano_en.ktv").encode())
    assert L.kt_voices_name(v, 0) == b"eleanor"
    assert L.kt_voices_name(v, 99) is None and L.kt_voices_name(v, -1) is None
    L.kt_voices_free(v)
    # absurd thread count fails cleanly instead of aborting
    assert not L.kt_ctx_new(eng.model, 100000)
    # a failed call leaves no stale durations behind
    ch = golden_chunks("nano", "hello")[0]
    eng.run(ch["tokens"], ch["style"], 1.0, dumps=False)
    with pytest.raises(RuntimeError):
        eng.run(ch["tokens"], ch["style"], 0.0, dumps=False)
    n = C.c_int()
    L.kt_durations(eng.ctx, C.byref(n))
    assert n.value == 0
    # null handles are tolerated
    L.kt_peak_scratch_bytes.argtypes = [C.c_void_p]
    assert L.kt_peak_scratch_bytes(None) == 0
    assert L.kt_synthesize(None, None, 0, None, 1.0) == -1


@pytest.mark.parametrize("family", FAMILIES)
def test_fp16_vocoder(family, tmp_path):
    """Phase 3: fp16 resblock convs must pass the reduced tier with durations untouched (fp16 runs only after
    them) and log-mel correlation >= 0.999 on every chunk. Measured: nano 0.9999+, pico 0.9991+ (pico narrowly
    misses the exact tier's 0.9995 floor because of fp16 input/weight rounding, as Phase 0 predicted)."""
    eng = Engine(family, 4)
    L = eng.L
    L.kt_fp16_supported.restype = C.c_int
    if not L.kt_fp16_supported():
        pytest.skip("CPU lacks fp16 arithmetic")
    L.kt_ctx_set_precision.argtypes = [C.c_void_p, C.c_int]
    assert L.kt_ctx_set_precision(eng.ctx, 7) == -1
    assert L.kt_ctx_set_precision(eng.ctx, 1) == (0 if ACCELERATE else 1)
    _write_candidates(eng, family, tmp_path, dumps=False)
    code, out = _compare(family, tmp_path, "reduced")
    assert code == 0, out
    import re
    corr = [float(x) for x in re.findall(r"log-mel corr ([0-9.]+)", out)]
    durs = re.findall(r"dur exact (\d+)% max±(\d+)", out)
    assert corr and min(corr) >= 0.999, out
    assert all(d == ("100", "0") for d in durs), out


@pytest.mark.parametrize("family", FAMILIES)
def test_fast_mode(family, tmp_path):
    """KT_PRECISION_FAST (fp16 vocoder + int8 ALBERT): reduced tier, as KittenML's own int8 release passes it.
    Durations may change by +-1 frame on some tokens; then the golden noise no longer fits and the driver falls
    back to the engine's own noise."""
    eng = Engine(family, 4)
    L = eng.L
    L.kt_i8mm_supported.restype = C.c_int
    if not L.kt_i8mm_supported():
        pytest.skip("CPU lacks I8MM")
    L.kt_ctx_set_precision.argtypes = [C.c_void_p, C.c_int]
    assert L.kt_ctx_set_precision(eng.ctx, 2) == (0 if ACCELERATE else 2)
    man = manifest(family)
    for case in man["cases"]:
        res = {}
        for i, ch in sorted(golden_chunks(family, case).items()):
            try:
                r = eng.run(ch["tokens"], ch["style"], man["cases"][case]["speed"], ch["noise.sine"], dumps=False)
            except RuntimeError:
                r = eng.run(ch["tokens"], ch["style"], man["cases"][case]["speed"], None, dumps=False)
            res.update({f"c{i}.{k}": v for k, v in r.items()})
        np.savez(tmp_path / f"{case}.npz", **res)
    code, out = _compare(family, tmp_path, "reduced")
    assert code == 0, out


@pytest.mark.parametrize("pipeline", ["0", "1"])
def test_batch_equals_sequential(pipeline, monkeypatch):
    """kt_synthesize_batch (pipelined or not) gives the same audio as kt_synthesize chunk by chunk."""
    monkeypatch.setenv("KT_PIPELINE", pipeline)
    eng = Engine("nano", 4)
    L = eng.L
    chunks = [golden_chunks("nano", c)[0] for c in ("hello", "names", "question", "one_word")]
    toks = [np.ascontiguousarray(ch["tokens"], np.int32) for ch in chunks]
    styles = [np.ascontiguousarray(ch["style"], np.float32).reshape(-1) for ch in chunks]
    L.kt_set_seed.argtypes = [C.c_void_p, C.c_uint64]
    L.kt_set_seed(eng.ctx, 5)
    seq = [eng.run(t, s, 1.0, dumps=False)["wav"] for t, s in zip(toks, styles)]
    CB = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_int)
    got = {}

    def on_audio(_u, i):
        n = C.c_int64()
        got[i] = np.ctypeslib.as_array(L.kt_wav(eng.ctx, C.byref(n)), shape=(n.value,)).copy()
        return 1

    cb = CB(on_audio)
    PI, PF = C.POINTER(C.c_int32), C.POINTER(C.c_float)
    tarr = (PI * len(toks))(*[t.ctypes.data_as(PI) for t in toks])
    sarr = (PF * len(styles))(*[s.ctypes.data_as(PF) for s in styles])
    narr = (C.c_int * len(toks))(*[t.size for t in toks])
    L.kt_synthesize_batch.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_float, CB, C.c_void_p]
    L.kt_synthesize_batch(eng.ctx, len(toks), tarr, narr, sarr, 1.0, cb, None)  # seed continues: re-run
    L.kt_set_seed(eng.ctx, 5)
    got.clear()
    assert L.kt_synthesize_batch(eng.ctx, len(toks), tarr, narr, sarr, 1.0, cb, None) == len(toks)
    for i in range(len(toks)):
        assert np.array_equal(got[i], seq[i]), i
