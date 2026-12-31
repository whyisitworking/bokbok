"""The original Chatterbox Nano, from the files that the library's own were made from."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

REPOSITORY = "ResembleAI/chatterbox-nano"
REVISION = "71ccd1d0081b430592cea481f4307e764e07bc64"
FILES = {
    "t3_nano_v1.safetensors": "72b110185087d945dbdf54dee4e333848e1811bdd5fd6cb16ceb8da50006f0c9",
    "s3gen_meanflow.safetensors": "d65cb687a2ed581ee6cc297e919ffefa63386944f42364ae13b78a594945514f",
    "ve.safetensors": "f0921cab452fa278bc25cd23ffd59d36f816d7dc5181dd1bef9751a7fb61f63c",
    "conds.pt": "b1852099306fd6a7814eb9d0bd10186caba7249596cc23868f78a0eefbfa5033",
    "vocab.json": "f6bd25a65e4e63ca31360e9fb11c7e4f9a391a78385d640acd814092dd6eee4f",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "added_tokens.json": "72e4ab6acb0d9309ac3df4b526ae5fd80a2da5bc5ab7bb02d85096a374f69193",
    "special_tokens_map.json": "92ba8063bf40aa163eadebbfe0de07c2aebe44cf0d4a9e8726580b0781fd2640",
    "tokenizer_config.json": "bca16a2ac1ddbd78b8d6228f0031884cc74b6ea54b967d6f6d2ebae9ccde23e6",
}


def folder() -> Path:
    """Where `hf download` keeps this revision."""
    cache = Path.home() / ".cache/huggingface/hub" / f"models--{REPOSITORY.replace('/', '--')}"
    return cache / "snapshots" / REVISION


def check(files: Path) -> None:
    for name, expected in FILES.items():
        path = files / name
        if not path.exists():
            raise SystemExit(f"{path} is missing. Download it: hf download {REPOSITORY} --revision {REVISION}")
        with open(path, "rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"{path} is not the file this was written for: SHA-256 {actual}, not {expected}")


def load(files: Path | None = None) -> ChatterboxTurboTTS:
    """The model with its own voice, for the CPU. Only for inference: gradients are switched off for good."""
    files = files or folder()
    check(files)
    torch.set_grad_enabled(False)
    return ChatterboxTurboTTS.from_local(files, "cpu", nano=True)


def tokenizer_files(files: Path) -> tuple[dict[str, int], list[tuple[str, str]], dict[str, int]]:
    """Vocabulary, merges in their order, and added tokens."""
    vocabulary = json.loads((files / "vocab.json").read_text())
    lines = (files / "merges.txt").read_text().splitlines()[1:]
    added = json.loads((files / "added_tokens.json").read_text())
    return vocabulary, [tuple(line.split(" ")) for line in lines if line], {"<|endoftext|>": 50256, **added}
