"""Comparison metrics and acceptance tiers for a port against the fp32 goldens. numpy only.

Tiers (see README "Acceptance"):
  exact    fp32 port fed the golden noise tape: same tokens, same durations, stage tensors within the
           EXACT_LIMITS, waveform SNR >= 25 dB (20 dB for Kokoro), log-mel correlation >= 0.9995.
Every tier also requires 1-D outputs and len(wav) == 600 * sum(durations).
  reduced  fp16 / quantized / different-kernel port, own noise: durations within +-1 frame per token and
           total within max(2 frames, 2%), duration-aligned log-mel correlation >= 0.99.

Calibration (goldens of 2026-12-22, 12 chunks x 3 families, Apple M5): fp32 re-seeded vs golden 0.9986-0.9999
(the noise floor); official int8 ONNX 0.9943-0.9997 with 95-100% of durations identical; official int4 ONNX
0.9837-0.9990 with 88-100% identical. The 0.99 floor therefore asks a port to be at least as faithful as the
shipped int8 build.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 24000

# Stages before duration rounding: pure fp32 arithmetic on [T]-sized tensors; tight.
PRE_DURATION = ("t_en", "bert", "d_en", "d", "dur_lstm", "dur_logits", "dur_raw")
# Stages after it: long convolution chains at audio rate; looser.
POST_DURATION = ("en", "asr", "shared_lstm", "F0", "N", "dec_encode", "dec_decode", "har_source", "har",
                 "gen_up0", "gen_up1", "conv_post", "wav")

# Per-stage relative-L2 limits for the exact tier, calibrated with scripts/emulate_candidate.py --mode ulp_jitter
# (every weight perturbed ~4 ULP, golden noise replayed; worst case over 36 chunks in brackets). Two stages are
# ill-conditioned by the model's own math, not by porting: har_source accumulates phase with a cumsum over every
# sample (tiny F0 differences become phase drift), and har's phase half is atan2 of bins that can be ~0, so har
# is compared as the complex spectrum mag * e^(i phase). Everything after them inherits that drift, which is why
# the waveform SNR floor sits at 25 dB while log-mel stays at 1.0000.
EXACT_LIMITS = {
    "t_en": 1e-4, "bert": 1e-4, "d_en": 1e-4, "d": 1e-4, "dur_lstm": 1e-4, "dur_logits": 1e-4,   # [<5e-6]
    "dur_raw": 1e-4, "en": 1e-4, "asr": 1e-4, "shared_lstm": 1e-4, "F0": 1e-4, "N": 1e-4,         # [<2e-6]
    "dec_encode": 1e-4, "dec_decode": 1e-4,                                                       # [<3e-6]
    "har_source": 2e-2,                                                                           # [3.5e-3]
    "har": 2e-2,                                                                                  # complex
    "gen_up0": 2e-2, "gen_up1": 2e-2, "conv_post": 2e-2,                                          # [4.2e-3]
}

TIERS = {
    "exact": dict(stage_limits=EXACT_LIMITS, wav_snr_db=25.0, logmel_corr=0.9995,
                  dur_max_abs=0, dur_total_rel=0.0, dur_total_abs=0),
    "reduced": dict(stage_limits={}, wav_snr_db=None, logmel_corr=0.99,
                    dur_max_abs=1, dur_total_rel=0.02, dur_total_abs=2),
}


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    den = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / den) if den > 0 else float(np.linalg.norm(a - b))


def har_rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """har = [magnitude (n/2+1 bins), phase (n/2+1 bins)] along dim 1: compare as complex spectra."""
    h = a.shape[1] // 2
    za = a[:, :h].astype(np.float64) * np.exp(1j * a[:, h:].astype(np.float64))
    zb = b[:, :h].astype(np.float64) * np.exp(1j * b[:, h:].astype(np.float64))
    return float(np.linalg.norm(za - zb) / max(np.linalg.norm(zb), 1e-30))


def snr_db(test: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(test), len(ref))
    t, r = np.asarray(test[:n], np.float64), np.asarray(ref[:n], np.float64)
    err = np.sum((t - r) ** 2)
    return float("inf") if err == 0 else float(10 * np.log10(np.sum(r ** 2) / err))


def _mel_filterbank(sr=SR, n_fft=1024, n_mels=80, fmin=0.0, fmax=8000.0) -> np.ndarray:
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb


_FB = _mel_filterbank()


def logmel(x: np.ndarray, n_fft=1024, hop=256) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    win = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * win
    mag = np.abs(np.fft.rfft(frames, axis=-1))
    return np.log(np.clip(mag @ _FB.T, 1e-5, None))


SAMPLES_PER_FRAME = 600       # one duration frame = 25 ms at 24 kHz
MEL_HOP = 300
N_FFT = 1024


def aligned_logmels(cand: np.ndarray, gold: np.ndarray, cand_dur=None, gold_dur=None):
    """Log-mels of both waveforms on the golden's time axis.

    A +-1 frame duration change shifts every later sample by 25 ms, so a plain frame-by-frame comparison
    measures the shift rather than the sound. With both duration vectors given, the candidate is warped
    piecewise-linearly so each token's span lands on the golden token's span; otherwise the common prefix
    is used."""
    mc, mg = logmel(cand, n_fft=N_FFT, hop=MEL_HOP), logmel(gold, n_fft=N_FFT, hop=MEL_HOP)
    if cand_dur is None or gold_dur is None or len(cand_dur) != len(gold_dur):
        n = min(len(mc), len(mg))
        return mc[:n], mg[:n]
    gb = np.concatenate([[0], np.cumsum(gold_dur)]) * SAMPLES_PER_FRAME     # token boundaries, samples
    cb = np.concatenate([[0], np.cumsum(cand_dur)]) * SAMPLES_PER_FRAME
    half = N_FFT // 2                                                        # warp window centres, not starts
    t_gold = np.arange(len(mg)) * MEL_HOP + half
    t_cand = (np.interp(t_gold, gb, cb) - half) / MEL_HOP                    # -> fractional candidate frame
    i0 = np.clip(np.floor(t_cand).astype(int), 0, len(mc) - 1)
    i1 = np.clip(i0 + 1, 0, len(mc) - 1)
    w = (t_cand - np.floor(t_cand))[:, None]
    return mc[i0] * (1 - w) + mc[i1] * w, mg


def logmel_corr(a, b, a_dur=None, b_dur=None) -> float:
    """Pearson correlation of duration-aligned log-mel spectrograms (a: candidate, b: golden)."""
    ma, mb = aligned_logmels(a, b, a_dur, b_dur)
    return float(np.corrcoef(ma.ravel(), mb.ravel())[0, 1])


def logmel_l1(a, b, a_dur=None, b_dur=None) -> float:
    ma, mb = aligned_logmels(a, b, a_dur, b_dur)
    return float(np.mean(np.abs(ma - mb)))


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class ChunkReport:
    case: str
    chunk: int
    checks: list[Check] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


# Kokoro's waveform is more sensitive to rounding: PyTorch's own fp32 output is only 22 to 42 dB from its float64 output,
# against 31 to 44 dB for mini.
WAV_SNR_FLOORS = {"kokoro": 20.0}


def compare_chunk(case: str, chunk: int, cand: dict, gold: dict, tier: str = "exact",
                  family: str | None = None) -> ChunkReport:
    """cand / gold: {stage name: array} for one chunk. Missing candidate stages are skipped, except the
    required outputs `durations` and `wav`."""
    tol = TIERS[tier]
    rep = ChunkReport(case, chunk)
    add = lambda n, ok, d: rep.checks.append(Check(n, bool(ok), d))

    required = ("durations", "wav") + (("tokens",) if tier == "exact" else ())
    for req in required:
        if req not in cand:
            add(req, False, "missing (required)")
    for req in ("durations", "wav", "tokens"):
        if req in cand and np.ndim(cand[req]) != 1:
            add(req, False, f"must be 1-D, got shape {np.shape(cand[req])}")
    if any(not c.ok for c in rep.checks):
        return rep
    if "tokens" in cand:
        same = np.array_equal(np.asarray(cand["tokens"]), gold["tokens"])
        add("tokens", same, "identical" if same else f"differ: {len(cand['tokens'])} vs {len(gold['tokens'])}")
    cd, gd = np.asarray(cand["durations"], np.int64), gold["durations"]
    if cd.shape != gd.shape:
        add("durations", False, f"token count {cd.shape} vs {gd.shape}")
        return rep
    diff = np.abs(cd - gd)
    tot_abs = abs(int(cd.sum()) - int(gd.sum()))
    tot_ok = tot_abs <= max(tol["dur_total_abs"], tol["dur_total_rel"] * int(gd.sum()))
    rep.stats.update(dur_exact_frac=float(np.mean(diff == 0)), dur_max_abs=int(diff.max()),
                     frames=(int(cd.sum()), int(gd.sum())))
    add("durations", diff.max() <= tol["dur_max_abs"] and tot_ok,
        f"{np.mean(diff == 0):.1%} exact, max |diff| {diff.max()}, total {cd.sum()} vs {gd.sum()}")
    same_frames = bool(np.array_equal(cd, gd))

    # stage tensors: only meaningful where shapes agree (i.e. durations identical after that point)
    for name in PRE_DURATION + POST_DURATION:
        if name not in cand or name not in gold or name == "wav":
            continue
        c, g = np.asarray(cand[name], np.float32), gold[name]
        if c.shape != g.shape:
            if name in PRE_DURATION or same_frames:
                add(name, False, f"shape {c.shape} vs {g.shape}")
            continue
        e = har_rel_l2(c, g) if name == "har" else rel_l2(c, g)
        rep.stats[f"rel_l2.{name}"] = e
        lim = tol["stage_limits"].get(name)
        if lim is not None:
            add(name, e <= lim, f"rel L2 {e:.2e} (limit {lim:.0e})")

    cw, gw = np.asarray(cand["wav"], np.float32), gold["wav"]
    want = SAMPLES_PER_FRAME * int(cd.sum())
    if len(cw) != want:
        add("wav.length", False, f"{len(cw)} samples, expected 600 x {int(cd.sum())} frames = {want}")
        return rep
    corr, l1 = logmel_corr(cw, gw, cd, gd), logmel_l1(cw, gw, cd, gd)
    rep.stats.update(logmel_corr=corr, logmel_l1=l1, samples=(len(cw), len(gw)))
    add("wav.logmel", corr >= tol["logmel_corr"], f"log-mel corr {corr:.4f} (floor {tol['logmel_corr']})")
    if tol["wav_snr_db"] is not None:
        if len(cw) != len(gw):
            add("wav.snr", False, f"length {len(cw)} vs {len(gw)}")
        else:
            s = snr_db(cw, gw)
            rep.stats["wav_snr_db"] = s
            floor = WAV_SNR_FLOORS.get(family, tol["wav_snr_db"])
            add("wav.snr", s >= floor, f"SNR {s:.1f} dB (floor {floor})")
    return rep
