#!/usr/bin/env python
"""Convert Chatterbox Nano and its own voice into the library's files.

    python convert.py [--precision mixed|fp32] [--out ../../models]

`mixed`, what apps use, has the language model's matrices in int8 and the sound part's weights in half precision.
`fp32` has everything in single precision, to compare with PyTorch.

Tensors keep their PyTorch names, after `t3.` (text to speech tokens), `flow.` (tokens to spectrogram), `voc.`
(spectrogram to sound) and `perth.` (the watermark). What differs from the original's state dict:

* weight norm is removed by PyTorch's own code, and GPT-2's `Conv1D` is transposed to [out, in];
* queries, keys and values are one matrix, `...qkv`;
* a transposed convolution is one ordinary convolution for each output phase, `voc.ups.{i}.phase.{r}`;
* the convolutions of the excitation with a stride are matrices whose inputs are [channel][tap];
* what the decoder's step embedding adds in every residual block is there as numbers, `time.{step}.{kind}.{i}`: step 0
  and 1 are the two of the original, step 2 is the single one from 0 to 1.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from container import (KIND_BYTES, KIND_HALVES, KIND_I32, KIND_INT8, KIND_PACKED, KIND_PACKED_HALVES, Writer, pack_conv,
                       pack_int8)
from source import check, folder, load, tokenizer_files

# Attention heads (layer, head) whose attention follows the text.
TIMING_HEADS = [(7, 10), (5, 5), (6, 4), (3, 7)]
# Small layers whose errors would be heard: they stay in single precision.
SINGLE = ("flow.spk_embed_affine_layer", "voc.conv_pre", "voc.ups.0.", "voc.f0_predictor.classifier", "voc.source_downs",
          "voc.conv_post", "t3.cond_enc")
# In the state dict, but not needed: networks for the step embedding, whose results are saved, and constants.
UNUSED = ("t3.text_head", "flow.decoder.estimator.time_", ".mlp.1.", "voc.stft_window")


def fused(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Queries, keys and values of every attention of the sound part as one matrix."""
    out = {}
    for name, value in tensors.items():
        for names in (("linear_q", "linear_k", "linear_v"), ("to_q", "to_k", "to_v")):
            if f".{names[0]}." in name:
                parts = [tensors[name.replace(names[0], other)] for other in names]
                out[name.replace(names[0], "qkv")] = np.concatenate(parts)
                break
            if any(f".{other}." in name for other in names[1:]):
                break
        else:
            out[name] = value
    return out


def step_embeddings(estimator) -> dict[str, np.ndarray]:
    out = {}
    for step, times in enumerate(((0.0, 0.5), (0.5, 1.0), (0.0, 1.0))):
        begin, end = (estimator.time_mlp(estimator.time_embeddings(torch.tensor([t]))) for t in times)
        embedded = estimator.time_embed_mixer(torch.cat([begin, end], 1))
        for kind in ("down", "mid", "up"):
            for i, block in enumerate(getattr(estimator, f"{kind}_blocks")):
                out[f"time.{step}.{kind}.{i}"] = block[0].mlp(embedded)[0].numpy()
    return out


def tensors(model) -> dict[str, np.ndarray]:
    """Everything that is written, in single precision."""
    vocoder = model.s3gen.mel2wav
    for module in vocoder.modules():
        if torch.nn.utils.parametrize.is_parametrized(module, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(module, "weight")
    parts = {"t3": model.t3, "flow": model.s3gen.flow, "voc": vocoder}
    all_ = {f"{part}.{name}": value.detach().numpy() for part, module in parts.items()
            for name, value in module.state_dict().items()}
    all_ = {name: value for name, value in all_.items() if not any(unused in name for unused in UNUSED)}
    for name, value in all_.items():
        if any(part in name for part in (".c_attn.weight", ".c_proj.weight", ".c_fc.weight")):
            all_[name] = value.T
    for i, rate in enumerate(vocoder.upsample_rates if hasattr(vocoder, "upsample_rates") else (8, 5, 3)):
        assert vocoder.ups[i].stride == (rate,)
        weight = all_.pop(f"voc.ups.{i}.weight")                         # [in, out, taps]
        for phase in range(rate):
            all_[f"voc.ups.{i}.phase.{phase}.weight"] = weight[:, :, phase::rate][:, :, ::-1].transpose(1, 0, 2)
        down = all_[f"voc.source_downs.{i}.weight"]
        all_[f"voc.source_downs.{i}.weight"] = down.reshape(len(down), -1)
    for i, layer in enumerate(model.watermarker.perth_net.encoder.layers):
        all_[f"perth.{i}.weight"], all_[f"perth.{i}.bias"] = (x.detach().numpy() for x in (layer.conv.weight, layer.conv.bias))
    return {**fused(all_), **step_embeddings(model.s3gen.flow.decoder.estimator)}


def is_product(name: str, value: np.ndarray) -> bool:
    return name.endswith(".weight") and value.ndim > 1 and not any(table in name for table in ("_emb.", "embedding", "embed_affine", ".wpe", "l_linear"))


def write(out: Writer, name: str, value: np.ndarray, precision: str) -> None:
    if name == "t3.text_emb.weight" and precision == "mixed":
        out.add(name, value, KIND_HALVES)
    elif not is_product(name, value):
        out.add(name, value)
    elif precision == "fp32" or name.startswith(SINGLE):
        out.add(name, pack_conv(value), KIND_PACKED, (*value.shape, 1)[:3])
    elif name.startswith("t3."):
        out.add(name, pack_int8(value), KIND_INT8, value.shape)
    else:
        out.add(name, pack_conv(value), KIND_PACKED_HALVES, (*value.shape, 1)[:3])


def byte_letters() -> list[str]:
    """The letter that GPT-2's vocabulary writes for each byte."""
    printed = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    others = [byte for byte in range(256) if byte not in printed]
    return [chr(byte) if byte in printed else chr(256 + others.index(byte)) for byte in range(256)]


def write_tokenizer(out: Writer, files: Path) -> None:
    """`bytes`: the token of each byte. `merges`: left, right and merged token, the most important first. `added`: lines
    of a token and its text."""
    vocabulary, merges, added = tokenizer_files(files)
    out.add("tokenizer.bytes", [vocabulary[letter] for letter in byte_letters()], KIND_I32)
    out.add("tokenizer.merges", [(vocabulary[a], vocabulary[b], vocabulary[a + b]) for a, b in merges], KIND_I32)
    lines = "\n".join(f"{token} {text}" for text, token in added.items())
    out.add("tokenizer.added", np.frombuffer(lines.encode(), np.uint8), KIND_BYTES)


def write_voice(out: Writer, name: str, conditions, origin: str, licence: str) -> None:
    language, sound = conditions.t3, conditions.gen
    out.add(f"{name}.speaker", language.speaker_emb.reshape(-1).numpy())
    out.add(f"{name}.prompt", language.cond_prompt_speech_tokens.reshape(-1).numpy(), KIND_I32)
    out.add(f"{name}.clip", sound["prompt_token"].reshape(-1).numpy(), KIND_I32)
    out.add(f"{name}.clip_mel", sound["prompt_feat"][0].T.numpy())
    out.add(f"{name}.clip_speaker", sound["embedding"].reshape(-1).numpy())
    notes = f"origin={origin}\nlicence={licence}"
    out.add(f"{name}.notes", np.frombuffer(notes.encode(), np.uint8), KIND_BYTES)


def write_identity(out: Writer) -> None:
    """`identity`: the SHA-256 of all other records. What the library keeps on disk of a voice belongs to one model."""
    digest = hashlib.sha256()
    for name, kind, shape, data in out.items:
        digest.update(f"{name} {kind} {shape} {len(data)}\n".encode())
        digest.update(data)
    out.add("identity", np.frombuffer(digest.digest(), np.uint8), KIND_BYTES)


def convert(files: Path, out: Path, precision: str) -> list[Path]:
    model = load(files)
    weights = Writer()
    for name, value in tensors(model).items():
        write(weights, name, value, precision)
    write_tokenizer(weights, files)
    weights.add("timing.heads", TIMING_HEADS, KIND_I32)
    write_identity(weights)
    voices = Writer()
    voices.add("format", [1], KIND_I32)
    write_voice(voices, "original", model.conds, "Part of Chatterbox Nano by Resemble AI", "MIT")
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / ("chatterbox_nano.ktw" if precision == "mixed" else "chatterbox_nano_fp32.ktw"),
             out / "chatterbox_nano.cbv"]
    for writer, path in zip((weights, voices), paths):
        print(f"{path}: {len(writer.items)} tensors, {writer.save(path) / 1e6:.2f} MB")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--precision", choices=("mixed", "fp32"), default="mixed")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "models")
    parser.add_argument("--files", type=Path, default=folder(), help="the original's files")
    arguments = parser.parse_args()
    convert(arguments.files, arguments.out, arguments.precision)
