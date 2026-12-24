"""Convert a KittenTTS 2 pico/nano/mini or Kokoro checkpoint, with its English voices, into the library's .ktw file.

    python convert_weights.py nano     # writes models/nano.ktw and the voices, or into --out FOLDER

What the converter does, so that the library can mmap the file and use every tensor in place:

* bakes weight norm (g * v / ||v||) with PyTorch's own code, so the effective weights are bit-identical;
* packs every conv / linear / LSTM-input weight for the library's GEMM micro-kernel:
  logical [Cout, Cin, K] -> [ceil(Cout/8)][K][Cin][8] (Cout zero-padded to a multiple of 8);
* fuses ALBERT's Q, K, V into one [2304, 768] projection and each LSTM's two directions into one
  [8H, In] input projection, with b_ih + b_hh pre-summed;
* transposes LSTM recurrent weights to [H][4H] so the per-step mat-vec streams rows;
* writes the voice packs (float32 [n_rows, 256] per voice) into a separate .ktv file.

File layout (little endian):
    "KTW1" u32 version=1 u32 n_tensors u32 reserved
    n_tensors records of 128 bytes: name[80] (NUL padded) u32 kind u32 ndim u32 shape[4] u64 offset u64 nbytes u64 reserved
    data, every tensor 64-byte aligned.
kind: 0 = plain f32 (row major, logical shape), 1 = f32 packed for the micro-kernel (logical [Cout, Cin, K]),
      2 = i32.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from original.kitten import ALL_FAMILIES, open_reference

MR = 8
KIND_F32, KIND_PACKED, KIND_I32 = 0, 1, 2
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


# How the decoder types differ, besides their sizes: channels of the decoder in front of the generator (None: as many
# as the generator takes), the function that makes magnitudes (0: exp, 1: softplus), the spelling of "divide by the
# square root of two" (0: multiply by its inverse, 1: divide), and the residual blocks' kernels.
VOCODERS = {
    "istftnet_mini_2": dict(front=None, magnitude=0, division=0, kernels=[3, 3]),    # pico, nano
    "istftnet": dict(front=1024, magnitude=1, division=1, kernels=[3, 7, 11]),       # mini
    "kokoro": dict(front=1024, magnitude=0, division=0, kernels=[3, 7, 11]),
}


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
        arr = np.ascontiguousarray(arr, np.int32 if kind == KIND_I32 else np.float32)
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


def baked_state(model) -> dict[str, np.ndarray]:
    """Effective weights: remove weight norm (computes g * v / ||v|| once) and read the state dict."""
    for mod in model.modules():
        if hasattr(mod, "weight_g") and hasattr(mod, "weight_v"):
            torch.nn.utils.remove_weight_norm(mod)
        elif torch.nn.utils.parametrize.is_parametrized(mod, "weight"):          # weight norm in Kokoro's spelling
            torch.nn.utils.parametrize.remove_parametrizations(mod, "weight")
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


def convert(family: str, out_dir: Path):
    ref = open_reference(family)
    arch = ref.config["models"][ref.entry["model"]]["architecture"]
    dec = arch["decoder"]
    if dec["type"] not in VOCODERS:
        raise SystemExit(f"{family}: unknown decoder {dec['type']}")
    vocoder = VOCODERS[dec["type"]]
    sd = baked_state(ref.model.net)
    W = Writer()
    H, S, C = arch["hidden_dim"], arch["style_dim"], dec["upsample_initial_channel"]
    alb = arch["albert"]
    cfg = dict(hidden=H, style=S, n_token=arch["n_token"], max_dur=arch["max_dur"], n_layer=arch["n_layer"],
               te_kernel=arch["text_encoder_kernel_size"], dec_ch=C,
               alb_emb=alb["embedding_size"], alb_hidden=alb["hidden_size"], alb_layers=alb["num_hidden_layers"],
               alb_heads=alb["num_attention_heads"], alb_ffn=alb["intermediate_size"],
               alb_maxpos=alb["max_position_embeddings"],
               n_fft=dec["gen_istft_n_fft"], hop=dec["gen_istft_hop_size"])
    assert dec["upsample_rates"] == [10, 6] and dec["upsample_kernel_sizes"] == [20, 12]
    kernels = vocoder["kernels"]
    assert dec["resblock_kernel_sizes"] == kernels and dec["resblock_dilation_sizes"] == [[1, 3, 5]] * len(kernels)
    assert alb["num_hidden_groups"] == 1 and alb["inner_group_num"] == 1 and alb["hidden_act"] == "gelu_new"
    # the library hard-codes these
    assert alb["layer_norm_eps"] == 1e-12 and alb["position_embedding_type"] == "absolute"
    assert alb["hidden_size"] % alb["num_attention_heads"] == 0 and alb["intermediate_size"] % 64 == 0
    assert alb["type_vocab_size"] == 2 and arch["style_dim"] == 128
    keys = list(cfg)
    W.add("config", np.array([cfg[k] for k in keys], np.int32), KIND_I32)
    if dec["type"] != "istftnet_mini_2":            # the default, for files from before there was a choice
        W.add("vocoder", np.array([vocoder["front"], vocoder["magnitude"], vocoder["division"], *kernels], np.int32), KIND_I32)
    if tuple(ref.END_TOKENS) != (10, 0):            # likewise
        W.add("end_tokens", np.array(ref.END_TOKENS, np.int32), KIND_I32)
    used = set()

    def g(k):
        used.add(k)
        return sd[k]

    # ---- text encoder ----
    W.add("te.emb", g("text_encoder.embedding.weight"))                       # [n_token, H]
    for i in range(arch["n_layer"]):
        W.conv(f"te.cnn{i}", g(f"text_encoder.cnn.{i}.0.weight"), g(f"text_encoder.cnn.{i}.0.bias"))
        W.add(f"te.ln{i}.g", g(f"text_encoder.cnn.{i}.1.gamma"))
        W.add(f"te.ln{i}.b", g(f"text_encoder.cnn.{i}.1.beta"))

    def lstm(dst, src):
        wi = np.concatenate([g(f"{src}.weight_ih_l0"), g(f"{src}.weight_ih_l0_reverse")])
        bi = np.concatenate([g(f"{src}.bias_ih_l0") + g(f"{src}.bias_hh_l0"),
                             g(f"{src}.bias_ih_l0_reverse") + g(f"{src}.bias_hh_l0_reverse")])
        W.conv(f"{dst}.ih", wi, bi)                                              # [8H, In] packed
        W.add(f"{dst}.hhT", np.stack([g(f"{src}.weight_hh_l0").T, g(f"{src}.weight_hh_l0_reverse").T]))  # [2, h, 4h]

    lstm("te.lstm", "text_encoder.lstm")

    # ---- ALBERT ----
    p = "bert.encoder.albert_layer_groups.0.albert_layers.0"
    W.add("bert.word", g("bert.embeddings.word_embeddings.weight"))
    W.add("bert.pos", g("bert.embeddings.position_embeddings.weight"))
    W.add("bert.type", g("bert.embeddings.token_type_embeddings.weight"))
    W.add("bert.emb_ln.g", g("bert.embeddings.LayerNorm.weight"))
    W.add("bert.emb_ln.b", g("bert.embeddings.LayerNorm.bias"))
    W.conv("bert.map", g("bert.encoder.embedding_hidden_mapping_in.weight"), g("bert.encoder.embedding_hidden_mapping_in.bias"))
    W.conv("bert.qkv", np.concatenate([g(f"{p}.attention.{n}.weight") for n in ("query", "key", "value")]),
           np.concatenate([g(f"{p}.attention.{n}.bias") for n in ("query", "key", "value")]))
    W.conv("bert.dense", g(f"{p}.attention.dense.weight"), g(f"{p}.attention.dense.bias"))
    W.add("bert.attn_ln.g", g(f"{p}.attention.LayerNorm.weight"))
    W.add("bert.attn_ln.b", g(f"{p}.attention.LayerNorm.bias"))
    W.conv("bert.ffn", g(f"{p}.ffn.weight"), g(f"{p}.ffn.bias"))
    W.conv("bert.ffn_out", g(f"{p}.ffn_output.weight"), g(f"{p}.ffn_output.bias"))
    W.add("bert.ffn_ln.g", g(f"{p}.full_layer_layer_norm.weight"))
    W.add("bert.ffn_ln.b", g(f"{p}.full_layer_layer_norm.bias"))
    used.update({"bert.pooler.weight", "bert.pooler.bias"})                    # unused by PL-BERT
    used.update(k for k in sd if k.endswith("position_ids") or k.endswith("token_type_ids"))
    W.conv("bert_enc", g("bert_encoder.weight"), g("bert_encoder.bias"))

    # ---- prosody predictor ----
    for i in range(arch["n_layer"]):
        lstm(f"dur.lstm{i}", f"predictor.text_encoder.lstms.{2 * i}")
        W.add(f"dur.aln{i}.fc.w", g(f"predictor.text_encoder.lstms.{2 * i + 1}.fc.weight"))
        W.add(f"dur.aln{i}.fc.b", g(f"predictor.text_encoder.lstms.{2 * i + 1}.fc.bias"))
    lstm("dur.lstm", "predictor.lstm")
    W.conv("dur.proj", g("predictor.duration_proj.linear_layer.weight"), g("predictor.duration_proj.linear_layer.bias"))
    lstm("shared", "predictor.shared")

    def adain(dst, src):
        """AdaIN1d: fc, and the InstanceNorm's own gains and biases if it has any that do something."""
        W.add(f"{dst}.fc.w", g(f"{src}.fc.weight"))
        W.add(f"{dst}.fc.b", g(f"{src}.fc.bias"))
        if f"{src}.norm.weight" in sd:
            gain, bias = g(f"{src}.norm.weight"), g(f"{src}.norm.bias")
            if (gain != 1).any() or (bias != 0).any():       # Kokoro's are not in its checkpoint, so never trained
                W.add(f"{dst}.nw", gain)
                W.add(f"{dst}.nb", bias)

    def adain_res(dst, src):
        """AdainResBlk1d: norm1/norm2, conv1, conv2, [conv1x1], [pool]."""
        for n in ("norm1", "norm2"):
            adain(f"{dst}.{n}", f"{src}.{n}")
        W.conv(f"{dst}.conv1", g(f"{src}.conv1.weight"), g(f"{src}.conv1.bias"))
        W.conv(f"{dst}.conv2", g(f"{src}.conv2.weight"), g(f"{src}.conv2.bias"))
        if f"{src}.conv1x1.weight" in sd:
            W.conv(f"{dst}.sc", g(f"{src}.conv1x1.weight"))
        if f"{src}.pool.weight" in sd:
            W.add(f"{dst}.pool.w", g(f"{src}.pool.weight").reshape(-1, 3))     # depthwise ConvTranspose [C, 3]
            W.add(f"{dst}.pool.b", g(f"{src}.pool.bias"))

    for br in ("F0", "N"):
        for i in range(3):
            adain_res(f"{br}{i}", f"predictor.{br}.{i}")
        W.conv(f"{br}.proj", g(f"predictor.{br}_proj.weight"), g(f"predictor.{br}_proj.bias"))

    # ---- decoder ----
    for n in ("F0_conv", "N_conv"):
        W.add(f"dec.{n}.w", g(f"decoder.{n}.weight").reshape(3))
        W.add(f"dec.{n}.b", g(f"decoder.{n}.bias"))
    W.conv("dec.asr_res", g("decoder.asr_res.0.weight"), g("decoder.asr_res.0.bias"))
    adain_res("dec.encode", "decoder.encode")
    for i in range(4):
        adain_res(f"dec.decode{i}", f"decoder.decode.{i}")

    gp = "decoder.generator"
    W.add("gen.src.w", g(f"{gp}.m_source.l_linear.weight").reshape(9))
    W.add("gen.src.b", g(f"{gp}.m_source.l_linear.bias"))
    for i in range(2):
        # ConvTranspose1d weight [Cin, Cout, K] -> polyphase: for phase r, tap m: W[ci, co, r + s*m]
        wt = g(f"{gp}.ups.{i}.weight")
        s = dec["upsample_rates"][i]
        k = wt.shape[2]
        assert k == 2 * s, "the library assumes kernel = 2 * stride"
        for r in range(s):
            # phase r of the output uses taps r and r + s; as a K=2 conv over the input (see src/model/generator.rs)
            ph = np.stack([wt[:, :, r + s], wt[:, :, r]], axis=-1).transpose(1, 0, 2)   # [Cout, Cin, 2]
            W.conv(f"gen.ups{i}.ph{r}", ph)
        W.add(f"gen.ups{i}.b", g(f"{gp}.ups.{i}.bias"))
        nw, nb = g(f"{gp}.noise_convs.{i}.weight"), g(f"{gp}.noise_convs.{i}.bias")
        if i == 0:
            # Conv1d(22, C, k=2*st, stride=st, pad=(st+1)//2) as a stride-1 K=2 conv over a polyphase input
            # x'[ci*st + r][u] = har[ci][st*u + r - pad]:  W'[co, ci*st + r, m] = W[co, ci, st*m + r]
            st = dec["upsample_rates"][1]
            co, ci, k = nw.shape
            assert k == 2 * st
            nw = nw.reshape(co, ci, 2, st).transpose(0, 1, 3, 2).reshape(co, ci * st, 2)
        W.conv(f"gen.nconv{i}", nw, nb)

    def res1(dst, src):
        for a in ("adain1", "adain2"):
            for j in range(3):
                adain(f"{dst}.{a}.{j}", f"{src}.{a}.{j}")
        for a in ("alpha1", "alpha2"):
            for j in range(3):
                W.add(f"{dst}.{a}.{j}", g(f"{src}.{a}.{j}").reshape(-1))
        for c in ("convs1", "convs2"):
            for j in range(3):
                W.conv(f"{dst}.{c}.{j}", g(f"{src}.{c}.{j}.weight"), g(f"{src}.{c}.{j}.bias"))

    for i in range(2):
        res1(f"gen.nres{i}", f"{gp}.noise_res.{i}")
    for i in range(2 * len(kernels)):
        res1(f"gen.rb{i}", f"{gp}.resblocks.{i}")
    W.conv("gen.post", g(f"{gp}.conv_post.weight"), g(f"{gp}.conv_post.bias"))

    missing = sorted(set(sd) - used)
    if missing:
        raise SystemExit(f"unconverted tensors: {missing}")

    out_dir.mkdir(parents=True, exist_ok=True)
    size = W.save(out_dir / f"{family}.ktw")

    # voices: "KTV1" u32 n_voices u32 dim u32 reserved; per voice: name[32] u32 rows u32 reserved u64 offset
    names = [v["key"] for v in ref.config["voices"]["en"] if v["key"] in ref.voices]
    vbuf = bytearray(b"KTV1" + struct.pack("<III", len(names), 256, 0))
    off = 16 + 48 * len(names)
    blobs = []
    for nm in names:
        arr = np.ascontiguousarray(ref.voice_rows(nm), np.float32)
        vbuf += struct.pack("<32sIIQ", nm.encode(), arr.shape[0], 0, off)
        blobs.append(arr.tobytes())
        off += len(blobs[-1])
    for b in blobs:
        vbuf += b
    (out_dir / f"{family}_en.ktv").write_bytes(bytes(vbuf))
    (out_dir / f"{family}.json").write_text(json.dumps(
        {"config": cfg, "voices": names, "source": str(ref.dir / ref.entry["weights_file"]), "bytes": size}, indent=1))
    print(f"{family}: {len(W.items)} tensors, {size / 1e6:.1f} MB -> {out_dir / (family + '.ktw')}; voices {names}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="+", choices=ALL_FAMILIES)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    args = ap.parse_args()
    for family in args.families:
        convert(family, args.out)
