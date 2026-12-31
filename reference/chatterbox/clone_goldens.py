#!/usr/bin/env python
"""Save how the original makes a voice, step by step, for the tests in `src/chatterbox/cloning`:
models/chatterbox_nano_clone_golden.ktw.

    python clone_goldens.py

The recordings are the model's own voice, so nothing in the file is personal: `long`, over 15 seconds, and `short`, 6
seconds, for which the original's spectrogram has a frame too many.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import librosa
import numpy as np
import pyloudnorm
import soundfile
import torch
import torchaudio.compliance.kaldi as kaldi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference"))
import chatterbox.models.voice_encoder.voice_encoder as voice_encoder
from container import Writer
from goldens import MEDIUM, add, hooked
from source import load

TEXT = (MEDIUM + " After the bridge, stay in the middle lane for two kilometres, then follow the signs for the airport. "
        "Your destination is on the right, just past the petrol station, and the entrance is behind the building.")
RATE = 44100


def steps(model, recording: np.ndarray, path: Path) -> dict[str, np.ndarray]:
    """Everything on the way from a recording to a voice, in the original's order."""
    out: dict = {"recording": recording}
    soundfile.write(path, recording, RATE, subtype="FLOAT")
    kept, encoder, speaker = {}, model.s3gen.tokenizer.encoder, model.s3gen.speaker_encoder
    calls: dict[str, list] = {"tokenizer": [], "fbank": [], "melspectrogram": [], "trimmed": []}

    def recorded(name, function):
        def call(*arguments, **named):
            result = function(*arguments, **named)
            calls[name].append((arguments, result))
            return result
        return call

    tokenizer = model.s3gen.tokenizer
    stages = {f"s3.block.{i}": block for i, block in enumerate(encoder.blocks)}
    stages.update({f"campplus.{name}": module for name, module in
                   {"head": speaker.head, **{n: m for n, m in speaker.xvector.named_children()
                                            if n in ("tdnn", "transit1", "transit2", "transit3")}}.items()})
    with (mock.patch.object(tokenizer, "log_mel_spectrogram", recorded("tokenizer", tokenizer.log_mel_spectrogram)),
          mock.patch.object(kaldi, "fbank", recorded("fbank", kaldi.fbank)),
          mock.patch.object(voice_encoder, "melspectrogram", recorded("melspectrogram", voice_encoder.melspectrogram)),
          hooked(kept, **stages)):
        # The clip comes first, so its stages are overwritten by those of the prompt.
        model.prepare_conditionals(str(path))
    loaded, _ = librosa.load(path, sr=24000)
    loudness = pyloudnorm.Meter(24000).integrated_loudness(loaded)
    out.update(loaded=loaded, loudness=np.array([loudness], np.float32), normal=model.norm_loudness(loaded, 24000))
    for name, (arguments, mel) in zip(("clip", "prompt"), calls["tokenizer"]):
        out[f"{name}.wave"] = np.asarray(arguments[0]).reshape(-1)
        out[f"{name}.mel"] = mel.reshape(128, -1)
    out["all.wave"] = librosa.resample(out["normal"], orig_sr=24000, target_sr=16000)
    out["campplus.mel"] = calls["fbank"][0][1]
    (trimmed, _), mel = calls["melspectrogram"][0]
    out.update({"ve.wave": trimmed, "ve.mel": mel})
    for name, value in kept.items():
        out[name] = value.T if name.startswith("s3.") else value
    voice, sound = model.conds.t3, model.conds.gen
    clip = sound["prompt_token"].reshape(-1)
    out.update({"voice.speaker": voice.speaker_emb.reshape(-1), "voice.clip": clip,
                "voice.prompt": voice.cond_prompt_speech_tokens.reshape(-1),
                "voice.clip_mel": sound["prompt_feat"][0, :2 * len(clip)].T,
                "voice.clip_speaker": sound["embedding"].reshape(-1)})
    print(path.stem, {name: tuple(value.shape) for name, value in out.items()}, "frames:", sound["prompt_feat"].shape[1])
    return out


def main() -> None:
    model, out = load(), Writer()
    torch.manual_seed(2)
    speech = model.generate(TEXT)[0].numpy()
    recording = librosa.resample(speech, orig_sr=24000, target_sr=RATE)
    assert len(recording) > 15.5 * RATE, len(recording) / RATE
    folder = ROOT / "models"
    for name, samples in {"long": recording, "short": recording[RATE:RATE + int(6.03 * RATE)]}.items():
        path = folder / f"clone_{name}.wav"
        for key, value in steps(model, samples, path).items():
            add(out, f"{name}.{key}", value)
    path = folder / "chatterbox_nano_clone_golden.ktw"
    print(f"{path}: {out.save(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
