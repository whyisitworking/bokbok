#!/usr/bin/env python
"""Save what the original's four steps make of other settings: models/chatterbox_nano_settings_golden.ktw.

    python settings_goldens.py   # a few seconds, after goldens.py
"""
from __future__ import annotations

import numpy as np
import torch
from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

from goldens import ROOT, START, Writer, add
from test_convert import read

# Temperature, top-p, top-k, repetition penalty.
SETTINGS = [(0.5, 0.9, 50, 1.1), (1.5, 1.0, 6563, 2.0), (1.0, 0.3, 1000, 1.0), (0.3, 0.99, 5, 0.8)]


def main() -> None:
    golden = read(ROOT / "models/chatterbox_nano_golden.ktw")
    logits, tokens, rows = (torch.from_numpy(np.frombuffer(golden[f"medium.{name}"][2], kind).copy())
                            for name, kind in (("logits", np.float32), ("tokens", np.int32), ("rows", np.int32)))
    logits = logits.reshape(golden["medium.logits"][1])
    out = Writer()
    add(out, "settings", np.array(SETTINGS, np.float32).ravel())
    for i, (temperature, top_p, top_k, penalty) in enumerate(SETTINGS):
        steps = LogitsProcessorList([TemperatureLogitsWarper(temperature), TopKLogitsWarper(top_k),
                                     TopPLogitsWarper(top_p), RepetitionPenaltyLogitsProcessor(penalty)])
        made = [torch.softmax(steps(torch.tensor([tokens[:row].tolist() or [START]]), logits[row][None]), -1)[0]
                for row in rows.tolist()]
        add(out, f"probabilities.{i}", torch.stack(made).flatten())
    path = ROOT / "models/chatterbox_nano_settings_golden.ktw"
    print(f"{path}: {out.save(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
