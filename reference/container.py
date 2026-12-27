"""The library's file format, KTW1.

File layout (little endian):
    "KTW1" u32 version=1 u32 n_tensors u32 reserved
    n_tensors records of 128 bytes: name[80] (NUL padded) u32 kind u32 ndim u32 shape[4] u64 offset u64 nbytes u64 reserved
    data, every tensor 64-byte aligned.
kind: 0 = plain f32 (row major, logical shape), 1 = f32 packed for the micro-kernel (logical [Cout, Cin, K]),
      2 = i32, 3 = bytes, 4 = half-precision numbers in the order of 1, 5 = half-precision numbers (row major),
      6 = int8 matrix (logical [Cout, Cin]), see `pack_int8`.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

MR = 8
KIND_F32, KIND_PACKED, KIND_I32, KIND_BYTES, KIND_PACKED_HALVES, KIND_HALVES, KIND_INT8 = range(7)
TYPES = {KIND_F32: np.float32, KIND_PACKED: np.float32, KIND_I32: np.int32, KIND_BYTES: np.uint8,
         KIND_PACKED_HALVES: np.float16, KIND_HALVES: np.float16, KIND_INT8: np.uint8}
REC = struct.Struct("<80sII4IQQQ")
assert REC.size == 128


def pack_conv(w: np.ndarray) -> np.ndarray:
    """[Cout, Cin, K] -> [ceil(Cout/8)][K][Cin][8], zero padded."""
    w = np.asarray(w, np.float32)
    if w.ndim == 2:
        w = w[:, :, None]
    co, ci, k = w.shape
    nb = -(-co // MR)
    p = np.zeros((nb * MR, ci, k), np.float32)
    p[:co] = w
    return np.ascontiguousarray(p.reshape(nb, MR, ci, k).transpose(0, 3, 2, 1))


def pack_int8(w: np.ndarray) -> np.ndarray:
    """[Cout, Cin] -> the bytes of int8 [Cout/8][Cin/8][8 outputs][8 inputs], then those of f32 scales [Cout/8][Cin/64][8],
    zero padded to whole blocks of 8 outputs and 64 inputs. Each scale makes the largest of its weights 127."""
    outputs, inputs = -(-w.shape[0] // 8) * 8, -(-w.shape[1] // 64) * 64
    p = np.zeros((outputs, inputs), np.float32)
    p[:w.shape[0], :w.shape[1]] = w
    p = p.reshape(outputs, inputs // 64, 64)
    scales = np.abs(p).max(2) / np.float32(127)
    whole = np.rint(p / np.where(scales > 0, scales, 1)[:, :, None]).astype(np.int8)
    packed = whole.reshape(outputs // 8, 8, inputs // 8, 8).transpose(0, 2, 1, 3)
    scales = scales.reshape(outputs // 8, 8, inputs // 64).transpose(0, 2, 1)
    return np.frombuffer(packed.tobytes() + np.ascontiguousarray(scales, np.float32).tobytes(), np.uint8)


class Writer:
    def __init__(self):
        self.items = []          # (name, kind, logical shape, bytes)
        self.names = set()

    def add(self, name, arr, kind=KIND_F32, shape=None):
        if name in self.names:
            raise ValueError(f"duplicate tensor {name}")
        if len(name.encode()) >= 80:
            raise ValueError(f"name too long: {name}")
        self.names.add(name)
        arr = np.ascontiguousarray(arr, TYPES[kind])
        shape = tuple(shape if shape is not None else arr.shape)
        if len(shape) > 4:
            raise ValueError(name)
        self.items.append((name, kind, shape, arr.tobytes()))

    def conv(self, name, w, b=None):
        w = np.asarray(w, np.float32)
        if w.ndim == 2:
            w = w[:, :, None]
        self.add(name + ".w", pack_conv(w), KIND_PACKED, w.shape)
        if b is not None:
            self.add(name + ".b", np.asarray(b, np.float32))

    def save(self, path: Path):
        n = len(self.items)
        head = 16 + n * REC.size
        off = (head + 63) // 64 * 64
        recs, blobs = [], []
        for name, kind, shape, data in self.items:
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
