#!/usr/bin/env python3
"""Draws the README's myna and the speed chart, each for light and dark pages. The sound wave is Eleanor's clip in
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
BARS = (  # name, then runtime, mode, device and whether pieces overlap. These runs still have the old name
    ("ONNX Runtime, int8 model", ("onnxruntime-1.32.0", "int8 model", "cpu", False)),
    ("Bokbok, standard", ("kitten-oxide", "fp32", "cpu", False)),
    ("Bokbok, fast", ("kitten-oxide", "fast", "cpu", False)),
    ("Bokbok, fast on the GPU", ("kitten-oxide", "fast", "gpu", False)),
)

THEMES = {  # orange, ink, quiet text, the other runtime's bars
    "light": ("#e8622a", "#22262b", "#59636e", "#c4bcb6"),
    "dark": ("#f47b43", "#f1ece3", "#9198a1", "#4f4a48"),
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
    """A myna, a bird known for imitating speech, with a spoken sentence coming out of its beak."""
    orange, body, _, _ = THEMES[theme]
    wing, page = {"light": ("#3b4149", "#ffffff"), "dark": ("#cfc7ba", "#0d1117")}[theme]
    fills = (  # beak, body, wing
        (orange, "M178 56C198 53 213 60 223 72C208 73 196 76 184 81ZM184 85C197 87 207 93 212 104C200 104 190 101 182 97Z"),
        (body, "M106 84C104 56 124 38 148 38C172 38 189 56 188 80C187 100 191 112 187 134C181 170 150 190 116 190"
               "C104 190 96 191 88 195L36 221C31 223 28 219 31 215L66 166C84 142 107 120 106 84Z"),
        (wing, "M116 112C148 116 164 140 154 162C134 178 106 170 74 184C92 162 104 140 116 112Z"),
    )
    legs = f'<path d="M120 182V216M144 178V216" stroke="{orange}" stroke-width="7"/>'
    bird = legs + "".join(f'<path d="{d}" fill="{fill}"/>' for fill, d in fills)
    bird += (f'<path d="M100 171C116 165 132 168 146 164" fill="none" stroke="{page}" stroke-width="7"/>'
             f'<path d="M162 84C152 95 133 94 121 80" fill="none" stroke="{orange}" stroke-width="10"/>'
             f'<circle cx="161" cy="65" r="7" fill="{page}"/>')
    bars, x, pitch, middle = 84, 272, 990 / 84, 112
    heights = [max(3, level * 84) for level in loudness("nano-eleanor", bars)[1]]
    wave = "".join(f"M{x + i * pitch:.1f} {middle - h:.1f}V{middle + h:.1f}" for i, h in enumerate(heights))
    body = (f'<g stroke-linecap="round"><g transform="translate(16 24)">{bird}</g>'
            f'<path d="{wave}" stroke="{orange}" stroke-width="6"/></g>')
    svg(f"myna-{theme}", 1280, 264, "A talking myna, with a sound wave coming out of its beak", body)


def means():
    """[(name, ms of computing per SPEECH_S seconds of speech)] for nano on THREADS threads, averaged over the rounds."""
    rtf = defaultdict(list)
    for line in RUNS.read_text().splitlines():
        row = json.loads(line)
        if row["model"] == "nano" and row["threads"] == THREADS:
            rtf[row["runtime"], row["mode"], row["device"], row["overlapped"]].append(row["total_rtf"])
    return [(name, sum(rtf[key]) / len(rtf[key]) * SPEECH_S * 1000) for name, key in BARS]


def chart(bars, theme):
    orange, ink, quiet, other = THEMES[theme]
    left, width, y = 420, 690, 16
    scale = width / max(ms for _, ms in bars)
    out = []
    for i, (name, ms) in enumerate(bars):
        ours, w = i > 0, ms * scale
        out.append(text(0, y + 34, 28, name, ink, 600 if ours else 400))
        out.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="48" rx="4" fill="{orange if ours else other}"/>')
        out.append(text(f"{left + w + 16:.1f}", y + 34, 28, f"{ms:,.0f} ms", ink if ours else quiet, 700 if ours else 400))
        y += 66
    label = "; ".join(f"{name}: {ms:.0f} ms" for name, ms in bars)
    svg(f"speed-{theme}", 1280, y, f"Time to make {SPEECH_S} seconds of speech. {label}", "".join(out))


if __name__ == "__main__":
    for theme in THEMES:
        myna(theme)
        chart(means(), theme)
