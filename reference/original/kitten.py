"""The fp32 PyTorch reference for KittenTTS 2 pico / nano / mini (English), instrumented for golden dumps.

It runs the upstream modules unchanged (fetch_sources.py downloads them) with:

* the same forward pass as kittentts2_tiny.torch_model.TorchModel.__call__, written out so that every stage
  boundary can be captured (see STAGES below);
* the decoder's random draws routed through NoiseTape, which records them (or replays recorded ones), so a
  the library can be fed bit-identical noise and compared sample by sample;
* the same host-side post-processing as kittentts2_tiny.model.KittenTTS2Tiny (trim, fades, gaps).

Nothing here changes numerics: given the same noise tensors, the output equals the upstream decoder's bit for
bit (tests/test_original.py::test_reference_is_upstream_decoder). The noise *stream* differs from upstream's:
the tape draws with rand/randn on its own generator, upstream uses randn_like on the global one.
"""
from __future__ import annotations

import contextlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "sources" / "KittenTTS"
if not UPSTREAM.exists():
    raise SystemExit("KittenTTS' code is missing: run reference/fetch_sources.py")
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))

from kittenml.kittentts2_tiny.model import END_TOKEN, GAP_S, SAMPLE_RATE  # noqa: E402
from kittenml.kittentts2_tiny.torch_model import TorchModel, _length_to_mask  # noqa: E402

WEIGHTS = ROOT / "weights"
FAMILIES = ("pico", "nano", "mini")
ALL_FAMILIES = (*FAMILIES, "kokoro")

# Stage tensors every golden carries, in pipeline order. Layouts are PyTorch's (batch 1 kept).
#   T = tokens, F = duration frames (sum of durations), S = samples = 600 * F
STAGES = {
    "tokens":        "int64 [T]            [0] + vocab ids + [10, 0]",
    "style":         "f32   [1,256]        voice pack row min(T-1, 509); [:, :128] decoder, [:, 128:] prosody",
    "t_en":          "f32   [1,H,T]        text_encoder (CNN + BiLSTM)",
    "bert":          "f32   [1,T,Hb]       ALBERT last hidden state",
    "d_en":          "f32   [1,H,T]        bert_encoder(bert), transposed",
    "d":             "f32   [1,T,H+128]    predictor.text_encoder (DurationEncoder, style concatenated)",
    "dur_lstm":      "f32   [1,T,H]        predictor.lstm output",
    "dur_logits":    "f32   [1,T,50]       predictor.duration_proj",
    "dur_raw":       "f32   [T]            sum(sigmoid(dur_logits)) / speed, before rounding",
    "durations":     "int64 [T]            max(1, round(dur_raw))",
    "en":            "f32   [1,H+128,F]    d^T @ alignment",
    "asr":           "f32   [1,H,F]        t_en @ alignment",
    "shared_lstm":   "f32   [1,F,H]        predictor.shared output",
    "F0":            "f32   [1,2F]         predicted F0 (Hz), 80 Hz frames",
    "N":             "f32   [1,2F]         predicted energy",
    "dec_encode":    "f32   [1,C,F]        decoder.encode",
    "dec_decode":    "f32   [1,C,2F]       output of the last decoder.decode block (upsampled)",
    "har_source":    "f32   [1,S,1]        m_source sine_merge (tanh(Linear(9 harmonics)))",
    "har":           "f32   [1,22,S/5+1]   STFT magnitude(11) + phase(11) of har_source",
    "gen_up0":       "f32   [1,C/2,20F]    generator stage 0 output (after resblock average)",
    "gen_up1":       "f32   [1,C/4,120F+1] generator stage 1 output",
    "conv_post":     "f32   [1,22,120F+1]  conv_post output (11 log-magnitude + 11 phase pre-sin)",
    "wav":           "f32   [S]            raw model waveform (what the ONNX graph returns)",
    "audio":         "f32   [n]            after host post-processing of this chunk (clip, trim, 5 ms fades)",
}
NOISE_KEYS = ("noise.rand_ini", "noise.sine", "noise.source")
_REAL_RAND, _REAL_RANDN = torch.rand, torch.randn       # the tape patches torch.rand while active


# ---------------------------------------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------------------------------------
class TapeShapeError(ValueError):
    """A replayed tape does not fit the draw (usually: durations changed, so the sample count did)."""


class NoiseTape:
    """Routes the decoder's random draws (torch.rand, torch.randn_like) through a tape.

    The decoder draws exactly three tensors, in this order (both istftnet and istftnet_mini_2):
        noise.rand_ini  U[0,1)  [1, 9]      SineGen initial phase; column 0 is zeroed after the draw
        noise.sine      N(0,1)  [1, S, 9]   SineGen additive noise
        noise.source    N(0,1)  [1, S, 1]   SourceModuleHnNSF noise branch -- returned but NEVER USED
    mode="record": draw from a seeded generator and keep copies. mode="replay": return the given tensors.
    """

    def __init__(self, mode="record", seed=0, tape=None):
        self.mode, self.gen = mode, torch.Generator().manual_seed(seed)
        self.tape = dict(tape or {})
        self.i = 0

    def _next(self, shape, kind):
        key = NOISE_KEYS[self.i]
        self.i += 1
        if self.mode == "replay":
            t = torch.as_tensor(np.asarray(self.tape[key], np.float32))
            if tuple(t.shape) != tuple(shape):
                raise TapeShapeError(f"{key}: tape shape {tuple(t.shape)} != requested {tuple(shape)}")
            return t.clone()
        t = (_REAL_RAND if kind == "rand" else _REAL_RANDN)(shape, generator=self.gen)
        self.tape[key] = t.clone().numpy()
        return t

    @contextlib.contextmanager
    def active(self):
        self.i = 0                                  # a tape can be replayed any number of times
        real_rand, real_randn_like = torch.rand, torch.randn_like

        def rand(*size, device=None, **kw):
            shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
            return self._next(tuple(shape), "rand")

        def randn_like(x, **kw):
            return self._next(tuple(x.shape), "randn")

        torch.rand, torch.randn_like = rand, randn_like
        try:
            yield self
        finally:
            torch.rand, torch.randn_like = real_rand, real_randn_like
        if self.i != len(NOISE_KEYS):
            raise RuntimeError(f"decoder drew {self.i} random tensors, expected {len(NOISE_KEYS)}")


# ---------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------
@dataclass
class ChunkResult:
    phonemes: str
    tensors: dict = field(default_factory=dict)


def open_reference(family: str, threads: int = 1) -> "Reference":
    """The reference for any of ALL_FAMILIES."""
    if family == "kokoro":
        from .kokoro import KokoroReference
        return KokoroReference(threads)
    return Reference(family, threads)


class Reference:
    """One English model (pico / nano / mini): front end + fp32 network + post-processing."""

    END_TOKENS = (END_TOKEN, 0)

    def __init__(self, family: str, threads: int = 1):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        self.family, self.dir = family, WEIGHTS / family
        self.config = json.loads((self.dir / "config.json").read_text())
        self.entry = self.config["languages"]["en"]
        arch = self.config["models"][self.entry["model"]]["architecture"]
        self.vocab = json.loads((self.dir / self.config.get("vocab", "vocab.json")).read_text())
        self.model = TorchModel(arch, str(self.dir / self.entry["weights_file"]), device="cpu")
        with np.load(self.dir / self.entry["voices"]) as z:
            self.voices = {k: z[k].astype(np.float32) for k in z.files}
        self.voice_names = {v["name"].casefold(): v["key"] for v in self.config["voices"]["en"]}
        self._frontend = None

    # ---- front end ---------------------------------------------------------------------------------------
    @property
    def frontend(self):
        if self._frontend is None:
            from kittenml.kittentts2_tiny.frontend import Frontend
            self._frontend = Frontend(self.config.get("phonemizer", "v1"), self.vocab,
                                      str(self.dir / self.config.get("g2p_dir", "g2p")))
        return self._frontend

    def phonemize(self, text: str):
        """text -> (phoneme chunks, G2PResult)."""
        return self.frontend(text, "en")

    def tokens(self, phonemes: str) -> list[int]:
        """= KittenTTS2Tiny._tokens."""
        ids = []
        for ch in phonemes:
            if ch in self.vocab:
                ids.append(self.vocab[ch])
            elif ch in "()":
                ids.append(self.vocab[","])
        return [0] + ids + [END_TOKEN, 0]

    def voice_key(self, voice: str | None) -> str:
        if voice is None:
            return self.config["voices"]["en"][0]["key"]
        key = self.voice_names.get(voice.casefold(), voice)
        if key not in self.voices:
            raise KeyError(f"{self.family} has no voice {voice!r}; voices: {list(self.voices)}")
        return key

    def case_voice(self, voice: str | None, seed: int) -> str:
        """A case's voice, or (if this family lacks it) a fixed substitute: voice list[seed % n]."""
        try:
            return self.voice_key(voice)
        except KeyError:
            keys = [v["key"] for v in self.config["voices"]["en"]]
            return keys[seed % len(keys)]

    def style(self, voice_key: str, n_tokens: int) -> np.ndarray:
        pack = self.voices[voice_key]
        return pack[min(n_tokens - 1, pack.shape[0] - 1)][None]

    def voice_rows(self, voice_key: str) -> np.ndarray:
        """A voice pack by the number of tokens minus one."""
        return self.voices[voice_key].reshape(-1, 256)

    # ---- network -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, tokens, style, speed=1.0, noise: NoiseTape | None = None, full=True) -> dict:
        """tokens -> dict of stage tensors (numpy). Mirrors TorchModel.__call__ line for line."""
        m = self.model.net
        out = {}
        put = (lambda k, v: out.__setitem__(k, v.detach().cpu().numpy().copy())) if full else \
              (lambda k, v: None)

        tok = torch.as_tensor([tokens], dtype=torch.long)
        st = torch.as_tensor(np.asarray(style, np.float32).reshape(1, -1))
        sa, sp = st[:, :128], st[:, 128:]
        n_tok = tok.shape[-1]
        il = torch.as_tensor([n_tok], dtype=torch.long)
        tm = _length_to_mask(il)

        t_en = m.text_encoder(tok, il, tm); put("t_en", t_en)
        bd = m.bert(tok, attention_mask=(~tm).int()); put("bert", bd)
        d_en = m.bert_encoder(bd).transpose(-1, -2); put("d_en", d_en)
        d = m.predictor.text_encoder(d_en, sp, il, tm); put("d", d)
        x, _ = m.predictor.lstm(d); put("dur_lstm", x)
        logits = m.predictor.duration_proj(x); put("dur_logits", logits)
        dur = torch.sigmoid(logits).sum(-1) / float(speed)
        out["dur_raw"] = dur.reshape(-1).numpy().copy()
        pr = torch.round(dur.reshape(-1)).clamp(min=1).long()
        out["durations"] = pr.numpy().copy()

        aln = torch.repeat_interleave(torch.eye(n_tok), pr, dim=1)
        en = d.transpose(-1, -2) @ aln.unsqueeze(0); put("en", en)

        hooks = []
        if full:
            def grab(name, pick=None):
                def hook(_mod, _inp, o):
                    put(name, o if pick is None else pick(o))
                return hook
            gen = m.decoder.generator
            hooks += [m.predictor.shared.register_forward_hook(grab("shared_lstm", lambda o: o[0])),
                      m.decoder.encode.register_forward_hook(grab("dec_encode")),
                      m.decoder.decode[-1].register_forward_hook(grab("dec_decode")),
                      gen.m_source.register_forward_hook(grab("har_source", lambda o: o[0])),
                      gen.conv_post.register_forward_hook(grab("conv_post"))]
            # har = cat(stft(har_source)) is the input of every noise_conv
            hooks.append(gen.noise_convs[0].register_forward_hook(
                lambda _m, inp, _o: put("har", inp[0])))
            # stage outputs: the input of the next stage's leaky_relu is not hookable, so take the
            # average of the resblocks from the last resblock of each stage via its parent's math
            nk = gen.num_kernels
            for i in range(gen.num_upsamples):
                hooks.append(_stage_hook(gen, i, nk, put))

        tape = noise or NoiseTape("record", seed=0)
        try:
            F0, N = m.predictor.F0Ntrain(en, sp)
            F0 = F0.unsqueeze(0) if F0.dim() == 1 else F0
            N = N.unsqueeze(0) if N.dim() == 1 else N
            out["F0"], out["N"] = F0.numpy().copy(), N.numpy().copy()     # small: kept in I/O goldens too
            asr = t_en @ aln.unsqueeze(0); put("asr", asr)
            with tape.active():
                wav = m.decoder(asr, F0, N, sa)
        finally:
            for h in hooks:
                h.remove()
        out["wav"] = wav.reshape(-1).float().numpy().copy()
        out.update({k: v for k, v in tape.tape.items()})
        return out

    # ---- full synthesis ----------------------------------------------------------------------------------
    @staticmethod
    def postprocess(wav: np.ndarray, durations: np.ndarray, keep_start: bool) -> np.ndarray:
        """= KittenTTS2Tiny._chunk after the network: clip, trim the pad frames, 5 ms fades."""
        w = np.clip(wav.astype(np.float32), -1, 1)
        total = int(durations.sum())
        spf = max(1, round(len(w) / max(total, 1)))
        lead = 0 if keep_start else max(0, int(durations[0]) - 1) * spf
        trail = max(0, int(durations[-1]) - 1) * spf
        if lead + trail + spf < len(w):
            w = w[lead: len(w) - trail] if trail else w[lead:]
        w = np.ascontiguousarray(w)
        f = min(120, len(w) // 8)
        if f:
            w[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            w[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        return w

    def synthesize(self, text, voice=None, speed=1.0, seed=0, full=True):
        """text -> (list[ChunkResult], final audio, G2PResult). Chunk i uses noise seed `seed + i`."""
        chunks, g2p = self.phonemize(text)
        key = self.voice_key(voice)
        results, pieces = [], []
        gap = np.zeros(int(GAP_S * SAMPLE_RATE), np.float32)
        for i, ps in enumerate(chunks):
            tok = self.tokens(ps)
            style = self.style(key, len(tok))
            t = self.forward(tok, style, speed, NoiseTape("record", seed=seed + i), full=full)
            t["tokens"] = np.asarray(tok, np.int64)
            t["style"] = style.astype(np.float32)
            t["audio"] = self.postprocess(t["wav"], t["durations"], keep_start=(i == 0))
            results.append(ChunkResult(ps, t))
            pieces += [t["audio"], gap]
        audio = np.concatenate(pieces[:-1]) if pieces else np.zeros(0, np.float32)
        return results, audio, g2p


def _stage_hook(gen, i, nk, put):
    """Capture generator stage i's output = mean of its nk resblocks (= x after `x = xs / num_kernels`)."""
    acc = {}
    blocks = [gen.resblocks[i * nk + j] for j in range(nk)]

    def hook_for(j):
        def hook(_m, _inp, o):
            acc[j] = o.detach().clone()
            if len(acc) == nk:
                put(f"gen_up{i}", sum(acc[k] for k in range(nk)) / nk)
                acc.clear()
        return hook

    handles = [b.register_forward_hook(hook_for(j)) for j, b in enumerate(blocks)]

    class _Multi:
        def remove(self):
            for h in handles:
                h.remove()
    return _Multi()
