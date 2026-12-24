"""Run the library on the inputs of the goldens, through its C API.

    cargo build --release --features probes     # the hooks that take the noise and give the stages
    python library.py candidates --family nano --out out/nano [--no-dumps]
    python compare.py synth --golden goldens/nano --candidate out/nano --tier exact

    # input bundle for bokbok-bench (e.g. to run on a phone), and turning its outputs back into candidates
    python library.py make-inputs --family nano --out cases.ktin [--no-noise]
    python library.py read-outputs --family nano --ktin cases.ktin --ktout out.ktout --out DIR

BB_LIB names another library than target/release/libbokbok. Needs numpy only (no torch).
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "reference" / "goldens"
MODELS = ROOT / "models"


def lib_path() -> Path:
    default = ROOT / "target/release" / ("libbokbok.dylib" if sys.platform == "darwin" else "libbokbok.so")
    path = Path(os.environ.get("BB_LIB", default))
    if not path.exists():
        raise SystemExit(f"{path} is missing: run cargo build --release --features probes")
    return path


DUMP_FN = C.CFUNCTYPE(None, C.c_void_p, C.c_char_p, C.POINTER(C.c_float), C.c_int, C.POINTER(C.c_int64))


class Library:
    def __init__(self, family: str, threads: int = 4):
        L = C.CDLL(str(lib_path()))
        if not hasattr(L, "bb_set_noise"):
            raise SystemExit(f"{lib_path()} has no test hooks: run cargo build --release --features probes")
        L.bb_last_error.restype = C.c_char_p
        L.bb_model_load.restype = C.c_void_p
        L.bb_model_load.argtypes = [C.c_char_p]
        L.bb_ctx_new.restype = C.c_void_p
        L.bb_ctx_new.argtypes = [C.c_void_p, C.c_int]
        L.bb_synthesize.restype = C.c_int64
        L.bb_synthesize.argtypes = [C.c_void_p, C.POINTER(C.c_int32), C.c_int, C.POINTER(C.c_float), C.c_float]
        L.bb_wav.restype = C.POINTER(C.c_float)
        L.bb_wav.argtypes = [C.c_void_p, C.POINTER(C.c_int64)]
        L.bb_durations.restype = C.POINTER(C.c_int32)
        L.bb_durations.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
        L.bb_set_noise.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int64]
        L.bb_set_dump.argtypes = [C.c_void_p, DUMP_FN, C.c_void_p]
        L.bb_peak_scratch_bytes.restype = C.c_size_t
        L.bb_peak_scratch_bytes.argtypes = [C.c_void_p]
        L.bb_ctx_free.argtypes = [C.c_void_p]
        L.bb_model_free.argtypes = [C.c_void_p]
        self.L = L
        self.model = L.bb_model_load(str(MODELS / f"{family}.ktw").encode())
        if not self.model:
            raise RuntimeError(L.bb_last_error().decode())
        self.ctx = L.bb_ctx_new(self.model, threads)
        self.dumps: dict[str, np.ndarray] = {}

        def on_dump(_user, name, data, nd, shape):
            shp = tuple(shape[i] for i in range(nd))
            n = int(np.prod(shp))
            self.dumps[name.decode()] = np.ctypeslib.as_array(data, shape=(n,)).copy().reshape(shp)

        self._cb = DUMP_FN(on_dump)

    def run(self, tokens, style, speed, noise=None, dumps=True):
        L = self.L
        self.dumps = {}
        L.bb_set_dump(self.ctx, self._cb if dumps else DUMP_FN(), None)
        if noise is not None:
            nz = np.ascontiguousarray(noise, np.float32).reshape(-1)
            L.bb_set_noise(self.ctx, nz.ctypes.data_as(C.POINTER(C.c_float)), nz.size)
        tok = np.ascontiguousarray(tokens, np.int32)
        st = np.ascontiguousarray(style, np.float32).reshape(-1)
        n = L.bb_synthesize(self.ctx, tok.ctypes.data_as(C.POINTER(C.c_int32)), tok.size,
                            st.ctypes.data_as(C.POINTER(C.c_float)), float(speed))
        if n < 0:
            raise RuntimeError(L.bb_last_error().decode())
        ns, nd = C.c_int64(), C.c_int()
        wav = np.ctypeslib.as_array(L.bb_wav(self.ctx, C.byref(ns)), shape=(ns.value,)).copy()
        dur = np.ctypeslib.as_array(L.bb_durations(self.ctx, C.byref(nd)), shape=(nd.value,)).astype(np.int64)
        out = dict(self.dumps)
        out["wav"], out["durations"] = wav, dur
        out["tokens"] = np.asarray(tokens, np.int64)
        return out

    def peak_mb(self):
        return self.L.bb_peak_scratch_bytes(self.ctx) / 2**20


def golden_chunks(family, case):
    z = np.load(GOLD / family / f"{case}.npz")
    chunks = {}
    for k in z.files:
        idx, name = k.split(".", 1) if "." in k else (None, None)
        if idx and idx[0] == "c" and idx[1:].isdigit():
            chunks.setdefault(int(idx[1:]), {})[name] = z[k]
    return chunks


def manifest(family):
    return json.loads((GOLD / family / "manifest.json").read_text())


def cmd_candidates(a):
    lib = Library(a.family, a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = manifest(a.family)
    fallback = []
    for case in a.cases or man["cases"]:
        speed = man["cases"][case]["speed"]
        res = {}
        for i, ch in sorted(golden_chunks(a.family, case).items()):
            try:
                r = lib.run(ch["tokens"], ch["style"], speed, None if a.own_noise else ch["noise.sine"],
                            dumps=not a.no_dumps)
            except RuntimeError as e:  # durations changed (reduced-precision modes): the tape no longer fits
                if "noise length" not in str(e):
                    raise
                r = lib.run(ch["tokens"], ch["style"], speed, None, dumps=not a.no_dumps)
                fallback.append(f"{case}[{i}]")
            res.update({f"c{i}.{k}": v for k, v in r.items()})
        np.savez(out / f"{case}.npz", **res)
        print(f"{case}: {len([k for k in res if k.endswith('.wav')])} chunk(s), peak scratch {lib.peak_mb():.1f} MB")
    if fallback:
        print(f"durations changed, golden noise did not fit, used the library's own noise: {fallback}")


def cmd_make_inputs(a):
    man = manifest(a.family)
    buf = bytearray(b"KTIN")
    items = []
    for case in a.cases or man["cases"]:
        for i, ch in sorted(golden_chunks(a.family, case).items()):
            items.append((f"{case}.c{i}", ch, man["cases"][case]["speed"]))
    buf += struct.pack("<I", len(items))
    for name, ch, speed in items:
        nm = name.encode()
        tok = np.asarray(ch["tokens"], np.int32)
        nz = np.zeros(0, np.float32) if a.no_noise else np.asarray(ch["noise.sine"], np.float32).reshape(-1)
        buf += struct.pack("<I", len(nm)) + nm + struct.pack("<I", tok.size) + tok.tobytes()
        buf += np.asarray(ch["style"], np.float32).reshape(-1).tobytes() + struct.pack("<f", speed)
        buf += struct.pack("<Q", nz.size) + nz.tobytes()
    Path(a.out).write_bytes(bytes(buf))
    print(f"{len(items)} chunks -> {a.out} ({len(buf) / 1e6:.1f} MB)")


def cmd_read_outputs(a):
    # names come from the .ktin (same order)
    ib = Path(a.ktin).read_bytes()
    n = struct.unpack_from("<I", ib, 4)[0]
    p, names, toks = 8, [], []
    for _ in range(n):
        nl = struct.unpack_from("<I", ib, p)[0]; p += 4
        names.append(ib[p:p + nl].decode()); p += nl
        nt = struct.unpack_from("<I", ib, p)[0]; p += 4
        toks.append(np.frombuffer(ib, np.int32, nt, p).astype(np.int64)); p += 4 * nt + 1024 + 4
        nn = struct.unpack_from("<Q", ib, p)[0]; p += 8 + 4 * nn
    ob = Path(a.ktout).read_bytes()
    assert ob[:4] == b"KTOU" and struct.unpack_from("<I", ob, 4)[0] == n
    q, per_case = 8, {}
    for i in range(n):
        nt = struct.unpack_from("<I", ob, q)[0]; q += 4
        dur = np.frombuffer(ob, np.int32, nt, q).astype(np.int64); q += 4 * nt
        ns = struct.unpack_from("<Q", ob, q)[0]; q += 8
        wav = np.frombuffer(ob, np.float32, ns, q).copy(); q += 4 * ns
        case, c = names[i].rsplit(".", 1)
        per_case.setdefault(case, {}).update({f"{c}.durations": dur, f"{c}.wav": wav, f"{c}.tokens": toks[i]})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for case, d in per_case.items():
        np.savez(out / f"{case}.npz", **d)
    print(f"{n} chunks, {len(per_case)} cases -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--family", default="nano")
    c.add_argument("--out", required=True)
    c.add_argument("--cases", nargs="*")
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--no-dumps", action="store_true")
    c.add_argument("--own-noise", action="store_true", help="use the library's PRNG instead of the golden tape")
    m = sub.add_parser("make-inputs")
    m.add_argument("--family", default="nano")
    m.add_argument("--out", required=True)
    m.add_argument("--cases", nargs="*")
    m.add_argument("--no-noise", action="store_true")
    r = sub.add_parser("read-outputs")
    r.add_argument("--family", default="nano")
    r.add_argument("--ktin", required=True)
    r.add_argument("--ktout", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"candidates": cmd_candidates, "make-inputs": cmd_make_inputs, "read-outputs": cmd_read_outputs}[a.cmd](a)


if __name__ == "__main__":
    main()
