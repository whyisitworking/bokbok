#!/usr/bin/env python
"""Make a voice file from a recording, with the original's own code, to hear it and to compare the library with it.

    python clone.py RECORDING NAME OUT.cbv

RECORDING is longer than 5 seconds: one person, no music, no echo. 15 seconds are enough. Only clone your own voice, or
one whose speaker agreed. The recording and the voice file are personal data: keep both out of git.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from container import KIND_I32, Writer
from convert import write_voice
from source import load


def clone(recording: Path, name: str, out: Path) -> None:
    model = load()
    model.prepare_conditionals(str(recording))
    # For some recordings under 10 seconds the original has a frame more than its tokens need. The library refuses those.
    clip = model.conds.gen
    clip["prompt_feat"] = clip["prompt_feat"][:, :2 * clip["prompt_token"].shape[1]]
    voices = Writer()
    voices.add("format", [1], KIND_I32)
    write_voice(voices, name, model.conds, "A recording of the speaker", "Personal: not to be shared")
    print(f"{out}: {voices.save(out) / 1e3:.0f} kB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    arguments = parser.parse_args()
    clone(arguments.recording, arguments.name, arguments.out)
