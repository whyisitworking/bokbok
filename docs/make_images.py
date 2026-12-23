#!/usr/bin/env python3
"""Draws the README's kitten and the speed chart, each for light and dark pages. The sound wave is Eleanor's clip in
docs/audio, and the chart shows the raw phone measurements. Needs ffmpeg to read the clip, and no Python packages.

    python3 docs/make_images.py
"""
import array
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

DOCS = Path(__file__).resolve().parent
IMAGES = DOCS / "images"
RUNS = DOCS.parent / "engine/baselines/snapdragon-8-elite-current.jsonl"
SPEECH_S = 10
THREADS = 2
BARS = (  # name, then runtime, mode, device and whether pieces overlap
    ("ONNX Runtime, int8 model", ("onnxruntime-1.32.0", "int8 model", "cpu", False)),
    ("kitten-oxide, standard", ("kitten-oxide", "fp32", "cpu", False)),
    ("kitten-oxide, fast", ("kitten-oxide", "fast", "cpu", False)),
    ("kitten-oxide, fast on the GPU", ("kitten-oxide", "fast", "gpu", False)),
)

THEMES = {  # rust orange, ink, quiet text, the other runtime's bars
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


def kitten(theme):
    """One line: a spoken sentence, with a kitten where the speaker takes a breath."""
    rust, ink, _, _ = THEMES[theme]
    levels = loudness("nano-eleanor", 100)[1]
    middle, pitch = 196, 8.6

    def wave(part, x):
        return " ".join(f"{x + i * pitch:.1f} {middle + (-1) ** i * level * 62:.1f}" for i, level in enumerate(part))

    line = (f"M20 {middle}L{wave(levels[:50], 28)}L468 {middle}C474 134 482 88 498 48C504 34 516 34 524 44L574 100"
            f"C616 88 664 88 706 100L756 44C764 34 776 34 782 48C798 88 806 134 812 {middle}"
            f"L{wave(levels[50:], 831)}L1260 {middle}")
    style = (".eye{transform-box:fill-box;transform-origin:center;animation:blink 5.3s infinite}"
             "@keyframes blink{0%,95%,100%{transform:scaleY(1)}97.5%{transform:scaleY(.08)}}"
             "@media(prefers-reduced-motion:reduce){.eye{animation:none}}")
    body = (f'<path d="{line}" fill="none" stroke="{rust}" stroke-width="7" stroke-linejoin="round" stroke-linecap="round"/>'
            f'<g fill="{ink}"><ellipse class="eye" cx="574" cy="166" rx="11" ry="17"/>'
            f'<ellipse class="eye" cx="706" cy="166" rx="11" ry="17"/></g>'
            f'<path d="M622 190Q631 204 640 192Q649 204 658 190" fill="none" stroke="{ink}" stroke-width="7" '
            f'stroke-linecap="round" stroke-linejoin="round"/>')
    svg(f"kitten-{theme}", 1280, 264, "A sound wave that turns into a kitten", body, style)


def means():
    """[(name, ms of computing per SPEECH_S seconds of speech)] for nano on THREADS threads, averaged over the rounds."""
    rtf = defaultdict(list)
    for line in RUNS.read_text().splitlines():
        row = json.loads(line)
        if row["model"] == "nano" and row["threads"] == THREADS:
            rtf[row["runtime"], row["mode"], row["device"], row["overlapped"]].append(row["total_rtf"])
    return [(name, sum(rtf[key]) / len(rtf[key]) * SPEECH_S * 1000) for name, key in BARS]


def chart(bars, theme):
    rust, ink, quiet, other = THEMES[theme]
    left, width, y = 420, 690, 16
    scale = width / max(ms for _, ms in bars)
    out = []
    for i, (name, ms) in enumerate(bars):
        ours, w = i > 0, ms * scale
        out.append(text(0, y + 34, 28, name, ink, 600 if ours else 400))
        out.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="48" rx="4" fill="{rust if ours else other}"/>')
        out.append(text(f"{left + w + 16:.1f}", y + 34, 28, f"{ms:,.0f} ms", ink if ours else quiet, 700 if ours else 400))
        y += 66
    label = "; ".join(f"{name}: {ms:.0f} ms" for name, ms in bars)
    svg(f"speed-{theme}", 1280, y, f"Time to make {SPEECH_S} seconds of speech. {label}", "".join(out))


if __name__ == "__main__":
    for theme in THEMES:
        kitten(theme)
        chart(means(), theme)
