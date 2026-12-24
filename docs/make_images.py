#!/usr/bin/env python3
"""Draws the README's myna and speed charts, each for light and dark pages. The sound wave is Eleanor's clip in
docs/audio, and the charts show the raw phone measurements. Needs ffmpeg to read the clip, and no Python packages.

    python3 docs/make_images.py
"""
import array
import json
import math
import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parent
IMAGES = DOCS / "images"
RUNS = DOCS.parent / "engine/baselines/snapdragon-8-elite_2026-12-24.jsonl"
SPEECH_S = 10
THREADS = 2
BARS = (  # name, then runtime, mode, device and whether pieces overlap
    ("ONNX Runtime, int8 model", ("onnxruntime-1.32.0", "int8 model", "cpu", False)),
    ("Bokbok, standard", ("bokbok", "fp32", "cpu", False)),
    ("Bokbok, fast", ("bokbok", "fast", "cpu", False)),
    ("Bokbok, fast on the GPU", ("bokbok", "fast", "gpu", False)),
    ("The same, overlapping", ("bokbok", "fast", "gpu", True)),
)

KOKORO = (
    ("CPU, standard", ("bokbok", "fp32", "cpu", False)),
    ("CPU, fast", ("bokbok", "fast", "cpu", False)),
    ("GPU, fast", ("bokbok", "fast", "gpu", False)),
    ("The same, overlapping", ("bokbok", "fast", "gpu", True)),
)

THEMES = {  # orange, ink, quiet text, the other runtime's bars
    "light": ("#b8431a", "#1f2328", "#59636e", "#c4bcb6"),
    "dark": ("#ec7544", "#f0f6fc", "#9198a1", "#4f4a48"),
}
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def svg(name, width, height, label, body, style=""):
    style = f"<style>{style}</style>" if style else ""
    IMAGES.mkdir(exist_ok=True)
    (IMAGES / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{label}" font-family="{SANS}">{style}{body}</svg>\n')


def text(x, y, size, words, fill, weight=400, **more):
    more = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in more.items())
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}"{more}>{words}</text>'


def loudness(clip, bars):
    """The clip's length in seconds, and its loudness from 0 to 1 in equal slices of time."""
    command = ["ffmpeg", "-v", "error", "-i", str(DOCS / f"audio/{clip}.mp3"), "-ac", "1", "-ar", "24000", "-f", "s16le", "-"]
    samples = array.array("h", subprocess.run(command, check=True, capture_output=True).stdout)
    step = len(samples) / bars
    slices = [samples[int(i * step):int((i + 1) * step)] for i in range(bars)]
    rms = [math.sqrt(sum(x * x for x in part) / len(part)) for part in slices]
    return len(samples) / 24000, [level / max(rms) for level in rms]


def myna(theme):
    """One line: from the corner of the beak around a myna, a bird known for imitating speech, and out as a sentence."""
    orange, ink, _, _ = THEMES[theme]
    middle, pitch = 90, 8.6
    beats = " ".join(f"{348 + i * pitch:.1f} {middle + (-1) ** i * level * 66:.1f}"
                     for i, level in enumerate(loudness("nano-eleanor", 104)[1]))
    line = ("M258 90L326 70C308 54 284 48 260 50C248 32 230 23 208 23C174 24 152 52 150 86C148 116 130 140 106 164"
            "L42 228C36 236 42 245 52 240L114 210C140 226 172 228 198 218C238 202 260 168 262 122L310 112L258 90"
            f"L340 {middle}L{beats}L1260 {middle}")
    style = (".eye{transform-box:fill-box;transform-origin:center;animation:blink 5.3s infinite}"
             "@keyframes blink{0%,95%,100%{transform:scaleY(1)}97.5%{transform:scaleY(.08)}}"
             "@media(prefers-reduced-motion:reduce){.eye{animation:none}}")
    body = (f'<path d="{line}" fill="none" stroke="{orange}" stroke-width="7" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<ellipse class="eye" cx="212" cy="74" rx="9" ry="13" fill="{ink}"/>')
    svg(f"myna-{theme}", 1280, 264, "A talking myna, with a sound wave coming out of its beak", body, style)


def means(model, bars, seconds):
    """[(name, ms of computing per `seconds` of speech)] on THREADS threads in a cool phone: the last such run of each kind."""
    rtf = {}
    for line in RUNS.read_text().splitlines():
        row = json.loads(line)
        if row["model"] == model and row["threads"] == THREADS and row["round"] != 2:
            rtf[row["runtime"], row["mode"], row["device"], row["overlapped"]] = row["total_rtf"]
    return [(name, rtf[key] * seconds * 1000) for name, key in bars]


def chart(file, bars, theme, title, unit):
    """`unit` writes a number of milliseconds. The bars of the other runtime are grey."""
    orange, ink, quiet, other = THEMES[theme]
    left, width, y = 420, 690, 16
    scale = width / max(ms for _, ms in bars)
    out = []
    for name, ms in bars:
        ours, w = "ONNX" not in name, ms * scale
        out.append(text(0, y + 34, 28, name, ink, 600 if ours else 400))
        out.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="48" rx="4" fill="{orange if ours else other}"/>')
        out.append(text(f"{left + w + 16:.1f}", y + 34, 28, unit(ms), ink if ours else quiet, 700 if ours else 400))
        y += 66
    label = "; ".join(f"{name}: {unit(ms)}" for name, ms in bars)
    svg(f"{file}-{theme}", 1280, y, f"{title}. {label}", "".join(out))


if __name__ == "__main__":
    for theme in THEMES:
        myna(theme)
        chart("speed", means("nano", BARS, SPEECH_S), theme, f"Time to make {SPEECH_S} seconds of speech",
              lambda ms: f"{ms:,.0f} ms")
        chart("kokoro", means("kokoro", KOKORO, 60), theme, "Time to make a minute of speech with Kokoro",
              lambda ms: f"{ms / 1000:.1f} s")
