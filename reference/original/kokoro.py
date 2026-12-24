"""The fp32 PyTorch reference for Kokoro-82M (English), in the shape of the KittenTTS references.

The network is hexgrad's own KModel, unchanged (fetch_sources.py downloads it), so the goldens do not rest on anyone's reading of
how Kokoro differs from KittenTTS mini, which has the same layers. The text goes through KittenTTS' front end: it
speaks the same phoneme alphabet with the same ids, since both descend from misaki.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types

import numpy as np
import torch

from .kitten import ROOT, WEIGHTS, Reference

UPSTREAM = ROOT / "sources" / "kokoro"
DEFAULT_VOICE = "af_heart"

# transformers' defaults for what Kokoro's config leaves open. The converter checks them.
ALBERT_DEFAULTS = dict(embedding_size=128, hidden_act="gelu_new", layer_norm_eps=1e-12, num_hidden_groups=1,
                       inner_group_num=1, type_vocab_size=2, position_embedding_type="absolute")


def load_network():
    """KModel, from local files only."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    # Imported, but used for debug messages at most, so not worth installing.
    silent = types.SimpleNamespace(debug=lambda *a: None, warning=lambda *a: None)
    for name, stand_in in (("loguru", dict(logger=silent)), ("attr", dict(attr=None))):
        if importlib.util.find_spec(name) is None:
            sys.modules[name] = types.SimpleNamespace(**stand_in, __spec__=None)
    from kokoro.model import KModel
    folder = WEIGHTS / "kokoro"
    return KModel("hexgrad/Kokoro-82M", str(folder / "config.json"), str(folder / "kokoro-v1_0.pth")).eval()


class KokoroReference(Reference):
    END_TOKENS = (0,)

    def __init__(self, threads: int = 1):
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        self.family, self.dir = "kokoro", WEIGHTS / "kokoro"
        upstream = json.loads((self.dir / "config.json").read_text())
        net = load_network()
        albert = {**ALBERT_DEFAULTS, **upstream["plbert"]}
        for key, value in ALBERT_DEFAULTS.items():
            assert getattr(net.bert.config, key, value) == value, key
        architecture = {**{k: upstream[k] for k in ("hidden_dim", "n_layer", "n_token", "n_mels", "style_dim", "max_dur",
                                                    "text_encoder_kernel_size")},
                        "decoder": {"type": "kokoro", **upstream["istftnet"]}, "albert": albert}
        self.voices = {f.stem: torch.load(f, weights_only=True).reshape(-1, 256).numpy()
                       for f in sorted((self.dir / "voices").glob("*.pt"))}
        keys = sorted(self.voices, key=lambda name: (name != DEFAULT_VOICE, name))
        self.config = {"models": {"kokoro": {"architecture": architecture}},
                       "languages": {"en": {"model": "kokoro", "model_files": {}, "weights_file": "kokoro-v1_0.pth"}},
                       "voices": {"en": [{"key": key, "name": key} for key in keys]}}
        self.entry = self.config["languages"]["en"]
        self.vocab = upstream["vocab"]
        self.model = types.SimpleNamespace(net=net)
        self.voice_names = {key.casefold(): key for key in keys}
        self._frontend = None

    @property
    def frontend(self):
        if self._frontend is None:
            from kittenml.kittentts2_tiny.frontend import Frontend
            self._frontend = Frontend("v1", self.vocab, str(WEIGHTS / "mini" / "g2p"))
        return self._frontend

    def tokens(self, phonemes: str) -> list[int]:
        """= KModel.forward."""
        return [0] + [self.vocab[c] for c in phonemes if c in self.vocab] + [0]

    def style(self, voice_key: str, n_tokens: int) -> np.ndarray:
        """= KPipeline.infer: by the number of phonemes, without the start and end tokens."""
        return self.voice_rows(voice_key)[n_tokens - 1][None]

    def voice_rows(self, voice_key: str) -> np.ndarray:
        """The voice pack by the number of tokens minus one, as KittenTTS has them: two rows further on."""
        pack = self.voices[voice_key]
        return np.concatenate([pack[:1], pack[:1], pack])
