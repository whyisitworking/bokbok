"""Writes one vocoder residual block (`AdaINResBlock1`) with its real weights, an input and PyTorch's answer, for
vk_block_bench:  python block_bundle.py nano gen.nres1 17760 out.bin

  i32 channels, taps, length; f32 x[C][L]; then for each of six convolutions: i32 dilation, f32 w[C][C][K], b[C],
  alpha[C], gain[C], offset[C]; f32 y[C][L].  Norm: gain * (x - mean) / std + offset."""
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ENGINE = Path(__file__).resolve().parents[1]
RECORD = struct.Struct("<80sII4IQQQ")


def load(family):
    data = (ENGINE / f"models/{family}.ktw").read_bytes()
    out = {}
    for i in range(struct.unpack_from("<I", data, 8)[0]):
        name, kind, rank, *dims, offset, size, _ = RECORD.unpack_from(data, 16 + i * RECORD.size)
        a = np.frombuffer(data, np.int32 if kind == 2 else np.float32, size // 4, offset)
        shape = dims[:rank]
        if kind == 1:
            co, ci, k = shape
            a = a.reshape(-1, k, ci, 8).transpose(0, 3, 2, 1).reshape(-1, ci, k)[:co]
        out[name.rstrip(b"\0").decode()] = a.reshape(shape)
    return out


def style():
    # The style of the first golden input, whose first half steers the vocoder.
    data = (ENGINE / "out/nano_nonoise.ktin").read_bytes()
    n = struct.unpack_from("<I", data, 8)[0]
    tokens = struct.unpack_from("<I", data, 12 + n)[0]
    return np.frombuffer(data, np.float32, 256, 16 + n + 4 * tokens)[:128]


def main():
    family, block, length, path = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    w, s = load(family), style()
    channels, _, taps = w[f"{block}.convs1.0.w"].shape
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(channels, length)), 1)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True) + 0.5 * rng.normal(size=x.shape)
    x = x.astype(np.float32)
    parts = [struct.pack("<3i", channels, taps, length), x.tobytes()]
    y = torch.from_numpy(x).double()[None]
    for j, dilation in enumerate((1, 3, 5)):
        residual = y
        for half, d in ((1, dilation), (2, 1)):
            ada = f"{block}.adain{half}.{j}"
            gamma, beta = np.split(w[f"{ada}.fc.w"].reshape(-1, 128) @ s + w[f"{ada}.fc.b"], 2)
            gain = (1 + gamma) * w[f"{ada}.nw"]
            offset = (1 + gamma) * w[f"{ada}.nb"] + beta
            alpha = w[f"{block}.alpha{half}.{j}"]
            weight, bias = w[f"{block}.convs{half}.{j}.w"], w[f"{block}.convs{half}.{j}.b"]
            parts.append(struct.pack("<i", d))
            parts += [np.ascontiguousarray(a, np.float32).tobytes() for a in (weight, bias, alpha, gain, offset)]
            g, o, a = (torch.from_numpy(np.array(v)).double()[None, :, None] for v in (gain, offset, alpha))
            y = F.instance_norm(y, eps=1e-5) * g + o
            y = y + torch.sin(a * y) ** 2 / a
            y = F.conv1d(y, torch.from_numpy(np.array(weight)).double(), torch.from_numpy(np.array(bias)).double(),
                         dilation=d, padding=(taps - 1) * d // 2)
        y = y + residual
    parts.append(y[0].float().numpy().tobytes())
    Path(path).write_bytes(b"".join(parts))
    print(block, channels, taps, length)


main()
