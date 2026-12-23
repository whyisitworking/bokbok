"""Download the English-only files of the KittenTTS 2 pico / nano / mini repositories, and of Kokoro-82M.

Fetches, per family: config.json, vocab.json, the English voice pack, the English fp32 safetensors, both ONNX
graphs (int8, int4), and the g2p/ folder (CMUdict lexicon + BART G2P). Records the exact Hub revision of each
repository in models/revisions.json so goldens can always be traced to the weights that produced them.

Of Kokoro: config.json, the PyTorch weights and the American and British voices.

    python scripts/fetch_models.py [--families pico nano mini kokoro]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def english_files(config: dict) -> list[str]:
    en = config["languages"]["en"]
    files = {config.get("vocab", "vocab.json"), en["voices"], en["weights_file"]}
    files |= set((en.get("model_files") or {"int8": en["model_file"]}).values())
    return sorted(files)


def fetch(family: str) -> dict:
    repo = f"KittenML/kitten-tts-2-{family}"
    sha = HfApi().model_info(repo).sha
    dest = MODELS / family
    dest.mkdir(parents=True, exist_ok=True)
    cfg_path = hf_hub_download(repo, "config.json", revision=sha, local_dir=dest)
    config = json.loads(Path(cfg_path).read_text())
    g2p = config.get("g2p_dir", "g2p")
    snapshot_download(repo, revision=sha, local_dir=dest,
                      allow_patterns=english_files(config) + [f"{g2p}/*", f"{g2p}/**"])
    return {"repo": repo, "revision": sha, "files": english_files(config)}


def fetch_kokoro() -> dict:
    repo = "hexgrad/Kokoro-82M"
    info = HfApi().model_info(repo)
    voices = [f.rfilename for f in info.siblings if f.rfilename.startswith(("voices/a", "voices/b"))]
    files = ["kokoro-v1_0.pth", *sorted(v for v in voices if v.endswith(".pt"))]
    snapshot_download(repo, revision=info.sha, local_dir=MODELS / "kokoro", allow_patterns=["config.json", *files])
    return {"repo": repo, "revision": info.sha, "files": files}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["pico", "nano", "mini", "kokoro"])
    args = ap.parse_args()
    rev_path = MODELS / "revisions.json"
    revs = json.loads(rev_path.read_text()) if rev_path.exists() else {}
    for fam in args.families:
        revs[fam] = fetch_kokoro() if fam == "kokoro" else fetch(fam)
        print(f"{fam}: {revs[fam]['revision']}  {revs[fam]['files']}")
    rev_path.write_text(json.dumps(revs, indent=2) + "\n")


if __name__ == "__main__":
    main()
