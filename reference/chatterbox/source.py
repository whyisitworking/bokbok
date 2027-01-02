"""The original Chatterbox Nano or Turbo, from the files that the library's own were made from. The two differ only in
the language part."""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

ROOT = Path(__file__).resolve().parents[2]
REPOSITORIES = {"nano": ("ResembleAI/chatterbox-nano", "71ccd1d0081b430592cea481f4307e764e07bc64"),
                "turbo": ("ResembleAI/chatterbox-turbo", "749d1c1a46eb10492095d68fbcf55691ccf137cd")}
# In both repositories, with the same contents.
SHARED = {
    "s3gen_meanflow.safetensors": "d65cb687a2ed581ee6cc297e919ffefa63386944f42364ae13b78a594945514f",
    "ve.safetensors": "f0921cab452fa278bc25cd23ffd59d36f816d7dc5181dd1bef9751a7fb61f63c",
    "conds.pt": "b1852099306fd6a7814eb9d0bd10186caba7249596cc23868f78a0eefbfa5033",
    "vocab.json": "f6bd25a65e4e63ca31360e9fb11c7e4f9a391a78385d640acd814092dd6eee4f",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "added_tokens.json": "72e4ab6acb0d9309ac3df4b526ae5fd80a2da5bc5ab7bb02d85096a374f69193",
    "special_tokens_map.json": "92ba8063bf40aa163eadebbfe0de07c2aebe44cf0d4a9e8726580b0781fd2640",
    "tokenizer_config.json": "bca16a2ac1ddbd78b8d6228f0031884cc74b6ea54b967d6f6d2ebae9ccde23e6",
}
FILES = {"nano": {"t3_nano_v1.safetensors": "72b110185087d945dbdf54dee4e333848e1811bdd5fd6cb16ceb8da50006f0c9", **SHARED},
         "turbo": {"t3_turbo_v1.safetensors": "fcf1f8c1d651bb7e3acd69ee5be269b4ac10c02980b7708213d598bc9f7cdf87", **SHARED}}


def folder(model: str = "nano") -> Path:
    """Where `hf download` keeps this revision. Of Turbo, its language part alone is enough: the other files are Nano's,
    and models/chatterbox_turbo_files has links to all of them."""
    repository, revision = REPOSITORIES[model]
    cache = Path.home() / ".cache/huggingface/hub" / f"models--{repository.replace('/', '--')}"
    files = cache / "snapshots" / revision
    if model == "nano" or all((files / name).exists() for name in FILES[model]):
        return files
    links = ROOT / "models/chatterbox_turbo_files"
    links.mkdir(parents=True, exist_ok=True)
    for name in FILES[model]:
        found = next((path for path in (files / name, folder() / name) if path.exists()), None)
        if found and not (links / name).exists():
            (links / name).unlink(missing_ok=True)
            with contextlib.suppress(FileExistsError):              # another run made it just now
                (links / name).symlink_to(found.resolve())
    return links


def check(files: Path, model: str = "nano") -> None:
    repository, revision = REPOSITORIES[model]
    for name, expected in FILES[model].items():
        path = files / name
        if not path.exists():
            raise SystemExit(f"{path} is missing. Download it: hf download {repository} --revision {revision}")
        with open(path, "rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"{path} is not the file this was written for: SHA-256 {actual}, not {expected}")


def load(files: Path | None = None, model: str = "nano") -> ChatterboxTurboTTS:
    """The model with its own voice, for the CPU. Only for inference: gradients are switched off for good."""
    files = files or folder(model)
    check(files, model)
    torch.set_grad_enabled(False)
    return ChatterboxTurboTTS.from_local(files, "cpu", nano=model == "nano")


def tokenizer_files(files: Path) -> tuple[dict[str, int], list[tuple[str, str]], dict[str, int]]:
    """Vocabulary, merges in their order, and added tokens."""
    vocabulary = json.loads((files / "vocab.json").read_text())
    lines = (files / "merges.txt").read_text().splitlines()[1:]
    added = json.loads((files / "added_tokens.json").read_text())
    return vocabulary, [tuple(line.split(" ")) for line in lines if line], {"<|endoftext|>": 50256, **added}
