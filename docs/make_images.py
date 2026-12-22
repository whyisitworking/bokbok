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
RUNS = DOCS.parent / "engine/baselines/snapdragon-8-elite-ort-vs-engine.jsonl"
SPEECH_S = 10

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
    """{threads: {runtime: ms of computing per SPEECH_S seconds of speech}}, averaged over the rounds."""
    rtf = defaultdict(lambda: defaultdict(list))
    for line in RUNS.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rtf[row["run"]["threads"]][row["rt"]].append(row["run"]["total_rtf"])
    return {n: {rt: sum(v) / len(v) * SPEECH_S * 1000 for rt, v in by_rt.items()} for n, by_rt in sorted(rtf.items())}


def chart(data, theme):
    rust, ink, quiet, other = THEMES[theme]
    left, width, y = 190, 860, 24
    scale = width / max(ms for row in data.values() for ms in row.values())
    out = []
    for threads, row in data.items():
        out.append(text(0, y + 58, 30, f"{threads} thread{'s' if threads > 1 else ''}", ink, 600))
        for i, (runtime, fill) in enumerate((("engine", rust), ("ort", other))):
            w, at, ours = row[runtime] * scale, y + i * 48, runtime == "engine"
            out.append(f'<rect x="{left}" y="{at}" width="{w:.1f}" height="44" rx="4" fill="{fill}"/>')
            out.append(text(f"{left + w + 16:.1f}", at + 32, 28, f"{row[runtime]:,.0f} ms", ink if ours else quiet, 700 if ours else 400))
        y += 128
    for x, fill, name in ((left, rust, "kitten-oxide, fp32"), (left + 330, other, "ONNX Runtime 1.32.0, int8 model")):
        out.append(f'<rect x="{x}" y="{y + 1}" width="22" height="22" rx="4" fill="{fill}"/>' + text(x + 34, y + 21, 26, name, ink))
    label = "; ".join(f"{n} thread{'s' if n > 1 else ''}: kitten-oxide {r['engine']:.0f} ms, ONNX Runtime {r['ort']:.0f} ms"
                      for n, r in data.items())
    svg(f"speed-{theme}", 1280, y + 40, f"Time to make {SPEECH_S} seconds of speech. {label}", "".join(out))


if __name__ == "__main__":
    for theme in THEMES:
        kitten(theme)
        chart(means(), theme)
