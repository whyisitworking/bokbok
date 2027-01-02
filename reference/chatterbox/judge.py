"""Does the engine speak as well, and with as much life, as the original? Both speak the same texts with several seeds,
and everything here compares averages, because no two seeds give the same speech. It is Nano, or Turbo with `--model turbo`
before or after any of these, with the same limits.

    judge.py original SET SEEDS [--shard I/N]                    clips of the original, for example for seeds 0-9
    judge.py engine SET SEEDS [--method fast|original] [--neon|--gpu|--noise]     clips of `target/release/chatterbox_probe`
    judge.py flattened SET SEEDS                                 the original's with 15% less movement in the pitch
    judge.py buzzing SET SEEDS [--of WHO]                        the original's, or others, with a faint buzz
    judge.py measure FOLDER... [--shard I/N]                     what follows is measured once per clip
    judge.py verdict BASE OTHER [--seeds SEEDS] [--against SEEDS] [--same-words]

SET is `short`, the 60 texts, or `long`. Clips are in `models/gate/SET-WHO`, Turbo's in `models/gate_turbo/SET-WHO`, each with what was measured beside it. The
flattened and the buzzing clips have to fail, and the original with other seeds has to pass: else the measures are wrong.
With --same-words, both are the engine's with the same seeds, for example on the CPU and on the GPU. Then only the sound
can differ, and the limits are much narrower. --noise shows what chance does: the CPU with other noise in the vocoder.
The engine's clips of `long` come before any measuring, as they say where the seams are."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile
import torch
from texts import LONG, TEXTS

ROOT = Path(__file__).resolve().parents[2]
MODEL, CLIPS = "nano", ROOT / "models/gate"                       # what `--model` changes
SETS = {"short": TEXTS, "long": LONG}
RATE = 24000
FLATTER = 0.85


def numbers(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def work(texts: list[str], seeds: list[int], folder: Path, shard: str):
    """The clips that are missing and belong to this shard."""
    folder.mkdir(parents=True, exist_ok=True)
    index, count = map(int, shard.split("/"))
    every = [(number, seed) for seed in seeds for number in range(len(texts))]
    for number, seed in every[index::count]:
        path = folder / f"{number:02}_{seed:02}.wav"
        if not path.exists():
            yield number, seed, path


def save(path: Path, samples: np.ndarray, **facts) -> None:
    path.with_suffix(".json").write_text(json.dumps(facts))
    partial = path.with_suffix(".partial")
    soundfile.write(partial, samples, RATE, format="WAV", subtype="PCM_16")
    partial.rename(path)


def sentences(text: str) -> list[str]:
    return re.findall(r"\S.*?[.!?]+[”\"]?(?=\s|$)", text)


# --- Making clips

def make_original(name: str, seeds: list[int], shard: str) -> None:
    from source import load
    torch.set_num_threads(2)
    model, said = load(model=MODEL), {}
    # The engine has none, and the comparison is about the speech.
    model.watermarker.apply_watermark = lambda wav, sample_rate: wav
    inference = model.t3.inference_turbo

    def keeping(**arguments):
        said["tokens"] = inference(**arguments)
        return said["tokens"]

    model.t3.inference_turbo = keeping

    def speak(text: str) -> tuple[np.ndarray, bool]:
        return model.generate(text).squeeze().numpy(), said["tokens"].shape[1] >= 1000

    for number, seed, path in work(SETS[name], seeds, CLIPS / f"{name}-original", shard):
        torch.manual_seed(1000 * seed + number)
        text = SETS[name][number]
        # It stops after 40 seconds: what is too long for it goes in sentence by sentence.
        parts = [text] if len(text) <= 500 else sentences(text)
        spoken = [speak(part) for part in parts]
        save(path, np.concatenate([wav for wav, _ in spoken]), text=text, endless=sum(e for _, e in spoken),
             parts=len(parts), ends=np.cumsum([len(wav) for wav, _ in spoken]).tolist())


def digest(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()[:16]


def make_engine(name: str, method: str, seeds: list[int], shard: str, program: Path, way: str) -> None:
    folder, neon = CLIPS / f"{name}-engine-{method}{way and '-' + way}", way == "neon"
    maker = {"program": digest(program), "model": digest(ROOT / f"models/chatterbox_{MODEL}.ktw"), "neon": neon}
    folder.mkdir(parents=True, exist_ok=True)
    made_by = folder / "made_by.json"
    if not made_by.exists():
        made_by.write_text(json.dumps(maker))
    if json.loads(made_by.read_text()) != maker:
        raise SystemExit(f"{folder} has clips of another program or model: move it away first")
    environment = os.environ | ({"BB_ACCELERATE": "0"} if neon else {})
    # Where Homebrew has Vulkan on a Mac. macOS takes this variable away from what a script starts.
    environment.setdefault("DYLD_FALLBACK_LIBRARY_PATH", "/usr/local/lib")
    # The program fails if the CPU has to do the GPU's work.
    options = {"gpu": ["--gpu"], "noise": ["--noise", "1"], "marked": ["--watermark"]}.get(way, [])
    for number, seed, path in work(SETS[name], seeds, folder, shard):
        text, dump, sound = SETS[name][number], path.with_suffix(".dump"), path.with_suffix(".part")
        subprocess.run([program, ROOT / f"models/chatterbox_{MODEL}", text, sound,
                        "--method", method, "--seed", str(1000 * seed + number), "--dump", dump, "--threads", "2", *options],
                       check=True, stdout=subprocess.DEVNULL, env=environment)
        pieces = json.loads(dump.read_text())
        assert all((piece["accelerator"] == "Gpu") == (way == "gpu") for piece in pieces), path
        samples, _ = soundfile.read(sound)
        save(path, samples, text=text, endless=sum(piece["endless"] for piece in pieces), parts=len(pieces),
             ends=[round((piece["start"] + piece["seconds"]) * RATE) for piece in pieces], pieces=pieces)
        dump.unlink()
        sound.unlink()


def make_flattened(name: str, seeds: list[int], shard: str) -> None:
    """Plays each moment faster or slower, so that its pitch moves towards the middle. That changes the length of the
    moments a little, which does not matter for the spread of the pitch."""
    for _, _, path in work(SETS[name], seeds, CLIPS / f"{name}-flattened", shard):
        source = CLIPS / f"{name}-original" / path.name
        samples, _ = soundfile.read(source)
        pitch = semitones(samples)
        voiced = np.flatnonzero(np.isfinite(pitch))
        middle = np.median(pitch[voiced])
        smooth = np.interp(np.arange(len(pitch)), voiced, pitch[voiced]) - middle
        speed = 2 ** (-(1 - FLATTER) * np.repeat(smooth, HOP)[:len(samples)] / 12)
        places = np.concatenate([[0], np.cumsum(speed)])
        flat = np.interp(places[places < len(samples) - 1], np.arange(len(samples)), samples)
        save(path, flat, **json.loads(source.with_suffix(".json").read_text()))


def make_buzzing(name: str, seeds: list[int], shard: str, of: str) -> None:
    """The loudness trembles 70 times a second: words, voice and melody stay, but it sounds rough."""
    folder = CLIPS / (f"{name}-buzzing" if of == "original" else f"{name}-{of}-buzzing")
    for _, _, path in work(SETS[name], seeds, folder, shard):
        source = CLIPS / f"{name}-{of}" / path.name
        samples, _ = soundfile.read(source)
        buzz = 1 + 0.25 * np.sin(2 * np.pi * 70 * np.arange(len(samples)) / RATE)
        save(path, samples * buzz, **json.loads(source.with_suffix(".json").read_text()))


# --- Measuring

HOP = 480


def semitones(samples: np.ndarray) -> np.ndarray:
    """The pitch every 20 ms, not a number where there is none."""
    pitch, _, _ = librosa.pyin(samples, fmin=65, fmax=500, sr=RATE, frame_length=1536, hop_length=HOP)
    if MODEL == "turbo":
        # The original hums at -93 dB in its pauses, which the tracker takes for a voice.
        pitch[librosa.feature.rms(y=samples, frame_length=1536, hop_length=HOP)[0] < 10 ** (-70 / 20)] = np.nan
    return 12 * np.log2(pitch / 100)


def spread_of_pitch(pitch: np.ndarray) -> float:
    pitch = pitch[np.isfinite(pitch)]
    if len(pitch) < 10:
        return float("nan")
    away = pitch - np.median(pitch)
    # The tracker is sometimes an octave off.
    return float(np.std(away[abs(away) < 9]))


def loudness(samples: np.ndarray) -> np.ndarray:
    """In dB, every 20 ms, over 40 ms."""
    windows = np.lib.stride_tricks.sliding_window_view(samples, 960)[::HOP]
    return 10 * np.log10((windows ** 2).mean(1) + 1e-10)


def speech(level: np.ndarray) -> np.ndarray:
    """What is at most 35 dB below the loud parts."""
    return level > np.percentile(level, 95) - 35


def clearness(samples: np.ndarray, pitch: np.ndarray) -> float:
    """How much stronger the tone of the voice is than the noise and roughness in it, in dB: how alike the sound is one
    period later, on average over the moments with a pitch."""
    found = []
    for i in np.flatnonzero(np.isfinite(pitch)):
        period = RATE / (100 * 2 ** (pitch[i] / 12))
        size = round(4 * period)
        start = i * HOP - size // 2
        lags = range(int(0.96 * period), int(1.04 * period) + 2)
        if start < 0 or start + size + lags[-1] > len(samples):
            continue
        a = samples[start:start + size]
        best = max(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-12)
                   for b in (samples[start + lag:start + lag + size] for lag in lags))
        best = min(max(best, 0.1), 0.9999)
        found.append(10 * np.log10(best / (1 - best)))
    return float(np.mean(found)) if found else float("nan")


def tone(samples: np.ndarray) -> list[float]:
    """The average energy of speech in 40 bands, in dB against their mean: a dull or tinny sound shows here."""
    bands = librosa.feature.melspectrogram(y=samples, sr=RATE, n_fft=960, hop_length=HOP, n_mels=40, center=False)
    level = loudness(samples)[:bands.shape[1]]
    bands = 10 * np.log10(bands[:, :len(level)][:, speech(level)].mean(1) + 1e-10)
    return (bands - bands.mean()).tolist()


def seams(places: list[tuple[float, float, bool]], cuts: list[int], pitch: np.ndarray, level: np.ndarray) -> list:
    """For each place where the engine cuts the text: how the pitch and the loudness of the second after it differ from
    the second before, and the silence between. `cuts` are the first words after the cuts."""
    found = []
    for word in cuts:
        end, begin = places[word - 1][1], places[word][0]
        if not (places[word - 1][2] and places[word][2]):
            continue
        before, after = (slice(max(0, round(t * RATE / HOP)), round((t + 1) * RATE / HOP)) for t in (end - 1, begin))
        if np.isfinite(pitch[before]).sum() < 5 or np.isfinite(pitch[after]).sum() < 5:
            continue
        loud = [np.percentile(level[part], 80) for part in (before, after)]
        found.append([float(np.nanmedian(pitch[after]) - np.nanmedian(pitch[before])), float(loud[1] - loud[0]),
                      begin - end])
    return found


def cuts_of(facts: dict) -> list[int]:
    """The words of a text that come right after a cut."""
    text = facts["text"].encode()
    return [len(text[:piece["words"][0][0]].split()) for piece in facts["pieces"][1:]]


def plain(text: str) -> list[str]:
    return re.sub(r"[^A-Z' ]", " ", text.upper().replace("’", "'").replace("-", " ")).split()


def distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


class Listener:
    """A speech recogniser, and the original's own measure of a voice."""

    def __init__(self):
        import torchaudio
        from chatterbox.models.voice_encoder import VoiceEncoder
        from safetensors.torch import load_file
        from source import folder
        torch.set_grad_enabled(False)
        torch.set_num_threads(2)
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.recogniser, self.labels = bundle.get_model().eval(), bundle.get_labels()
        self.encoder = VoiceEncoder()
        self.encoder.load_state_dict(load_file(folder(MODEL) / "ve.safetensors"))
        self.encoder.eval()
        conditions = torch.load(folder(MODEL) / "conds.pt", weights_only=True, map_location="cpu")
        self.voice = conditions["t3"]["speaker_emb"].numpy().ravel()

    def logits(self, samples: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
        wave = librosa.resample(samples, orig_sr=RATE, target_sr=16000).astype(np.float32)
        return wave, self.recogniser(torch.from_numpy(wave)[None])[0]

    def heard(self, logits: torch.Tensor) -> list[str]:
        best = torch.unique_consecutive(logits[0].argmax(-1))
        return "".join(self.labels[i] for i in best if i != 0).replace("|", " ").split()

    def likeness(self, wave: np.ndarray) -> float:
        found = self.encoder.embeds_from_wavs([wave], sample_rate=16000)[0]
        return float(found @ self.voice / np.linalg.norm(found) / np.linalg.norm(self.voice))

    def places(self, words: list[str], logits: torch.Tensor, seconds: float) -> list[tuple[float, float, bool]]:
        """Start and end of each word, and whether the free recognition agrees that it is there."""
        import difflib
        import torchaudio
        expected = ["".join(c for c in word.upper().replace("’", "'") if "A" <= c <= "Z" or c == "'").strip("'")
                    for word in words]
        if not all(expected):
            return []
        index = {label: i for i, label in enumerate(self.labels)}
        letters = torch.tensor([[index[c] for c in "|".join(expected)]])
        path, scores = torchaudio.functional.forced_align(torch.log_softmax(logits, -1), letters, blank=0)
        spans = torchaudio.functional.merge_tokens(path[0], scores[0].exp())
        agreed = [False] * len(words)
        for a, _, n in difflib.SequenceMatcher(None, expected, self.heard(logits), autojunk=False).get_matching_blocks():
            agreed[a:a + n] = [True] * n
        step, at, places = seconds / logits.shape[1], 0, []
        for word, good in zip(expected, agreed):
            places.append((spans[at].start * step, spans[at + len(word) - 1].end * step, good))
            at += len(word) + 1
        return places


def highlighted(starts: list[float], places: list[tuple[float, float, bool]]) -> list[float]:
    """Seconds in which the right word is the last whose start has come, and seconds in which words are heard."""
    right = whole = 0.0
    for i, (begin, end, trusted) in enumerate(places):
        if trusted:
            until = starts[i + 1] if i + 1 < len(starts) else np.inf
            right += max(0.0, min(end, until) - max(begin, starts[i]))
            whole += end - begin
    return [right, whole]


def of_words(listener: Listener, facts: dict, samples: np.ndarray) -> dict:
    """The engine's word times and the Python version's, against the recogniser's."""
    from source import folder
    from timing import SETTINGS, times, words
    from transformers import AutoTokenizer
    global _tokenizer
    _tokenizer = globals().get("_tokenizer") or AutoTokenizer.from_pretrained(folder(MODEL))
    if facts["parts"] != 1:
        return {}
    piece, text = facts["pieces"][0], facts["text"]
    ids, found = words(_tokenizer, text)
    _, logits = listener.logits(samples)
    places = listener.places([word.text for word in found], logits, len(samples) / RATE)
    if not places:
        return {}
    shares = np.array(piece["shares"], np.float32).reshape(len(piece["tokens"]), len(ids))
    python = times(shares, found, samples.astype(np.float32), SETTINGS)
    return {"engine": highlighted([start for _, _, start, _ in piece["words"]], places),
            "python": highlighted([start for start, _ in python], places)}


def folder_is_long(path: Path) -> bool:
    return path.parent.name.startswith("long-")


def measure(folders: list[Path], shard: str) -> None:
    listener, cuts = Listener(), {}
    for path in CLIPS.glob("long-engine-fast/*_00.json"):
        cuts[path.stem[:2]] = cuts_of(json.loads(path.read_text()))
    index, count = map(int, shard.split("/"))
    for path in [path for folder in folders for path in sorted(folder.glob("*.wav"))][index::count]:
        out = path.with_suffix(".measured")
        if out.exists() and out.stat().st_mtime > max(path.stat().st_mtime, Path(__file__).stat().st_mtime):
            continue
        facts, (samples, _) = json.loads(path.with_suffix(".json").read_text()), soundfile.read(path)
        wave, logits = listener.logits(samples)
        heard, expected = listener.heard(logits), plain(facts["text"])
        pitch, level = semitones(samples), loudness(samples)
        result = dict(words=len(expected), wrong=distance(expected, heard), heard=" ".join(heard),
                      likeness=listener.likeness(wave), seconds=len(samples) / RATE, endless=facts["endless"],
                      pitch=spread_of_pitch(pitch), loudness=float(np.std(level[speech(level)])),
                      height=float(np.nanmedian(pitch)), level=float(np.mean(level[speech(level)])),
                      clear=clearness(samples, pitch), tone=tone(samples), parts=facts["parts"])
        if folder_is_long(path) and not facts["endless"]:
            places = listener.places(facts["text"].split(), logits, len(samples) / RATE)
            result["seams"] = seams(places, cuts[path.stem[:2]], pitch, level)
        if "pieces" in facts and not facts["endless"]:
            result["timing"] = of_words(listener, facts, samples)
        out.write_text(json.dumps(result))


# --- Clip by clip

def bands(samples: np.ndarray) -> np.ndarray:
    """In dB, 40 bands every 20 ms, as `bands` in `vocoder.rs`."""
    size = 960
    places = np.arange(1, size // 2)
    band = (np.log(1 + places * 25 / 700) / np.log(1 + 12000 / 700) * 40).astype(int)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
    power = abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(samples, size)[::HOP] * window)[:, 1:-1]) ** 2
    return 10 * np.log10(np.stack([power[:, band == i].sum(1) for i in range(40)], 1) + 1e-9)


def worst_half_second(a: np.ndarray, b: np.ndarray) -> float:
    """How far apart the bands that can be heard are on average, in dB, in the half second where that is most."""
    a, b = bands(a), bands(b)
    counts = np.maximum(a, b) > a.max() - 60
    apart, count = (np.convolve(x.sum(1), np.ones(25), "valid") for x in (abs(a - b) * counts, counts))
    # Not where there is hardly anything to hear.
    return float((apart / np.maximum(count, 1))[count >= 100].max())


def pairs(base: Path, other: Path, seeds: list[int] | None) -> bool:
    """Compares each clip with the one of the same text and seed. An average hides a single clip that went wrong, and
    changes in both directions."""
    found = {}
    for path in sorted(other.glob("*.measured")):
        if seeds is not None and int(path.stem.split("_")[1]) not in seeds:
            continue
        clips = [folder / path.name for folder in (base, other)]
        said = [[piece["tokens"] for piece in json.loads(clip.with_suffix(".json").read_text())["pieces"]] for clip in clips]
        assert said[0] == said[1], f"{path.stem}: not the same words"
        theirs, ours = (json.loads(clip.read_text()) for clip in clips)
        for key, unit in MEASURES.items():
            away = 100 * (ours[key] / theirs[key] - 1) if unit == "%" else ours[key] - theirs[key]
            found.setdefault(key, []).append((abs(away), path.stem))
        tones = np.array(ours["tone"]) - theirs["tone"]
        found.setdefault("tone", []).append((float(np.sqrt(np.mean(tones ** 2))), path.stem))
        sounds = [soundfile.read(clip.with_suffix(".wav"))[0] for clip in clips]
        found.setdefault("moment", []).append((worst_half_second(*sounds), path.stem))
    good = True
    print("  clip by clip, how far apart:")
    for key, values in found.items():
        values = sorted(value for value in values if np.isfinite(value[0]))
        most, stem = values[-1]
        nearly = np.percentile([value for value, _ in values], 99)
        limits = PAIRS[key]
        fine = nearly <= limits[0] and most <= limits[1]
        good &= fine
        print(f"    {key:9} 99% within {nearly:.4f}, allowed {limits[0]}; most {most:.4f} in {stem}, allowed {limits[1]}  "
              f"{'ok' if fine else 'MISSED'}")
    return good


# --- Verdict

def verdict(base: str, other: str, seeds: list[int] | None, against: list[int] | None, same_words=False) -> bool:
    def read(folder: str, wanted: list[int] | None) -> dict[int, list[dict]]:
        clips = {}
        for path in sorted((CLIPS / folder).glob("*.measured")):
            number, seed = map(int, path.stem.split("_"))
            if wanted is None or seed in wanted:
                clips.setdefault(number, []).append(json.loads(path.read_text()))
        return clips

    ours, theirs = read(other, seeds), read(base, against)
    texts = sorted(ours.keys() & theirs.keys())

    def endless(clips: dict) -> tuple[int, int]:
        every = [clip for number in texts for clip in clips[number]]
        return sum(clip["endless"] > 0 for clip in every), len(every)

    def averages(clips: dict, chosen) -> np.ndarray:
        """Every text counts the same, whatever number of clips there is of it."""
        def mean(value):
            return np.mean([np.nanmean([value(clip) for clip in clips[number] if not clip["endless"]])
                            for number in chosen])
        wrong, words = mean(lambda clip: clip["wrong"]), mean(lambda clip: clip["words"])
        return np.array([100 * wrong / words, *(mean(lambda clip: clip[key]) for key in list(MEASURES)[1:])])

    draw = np.random.default_rng(0)
    we, they = averages(ours, texts), averages(theirs, texts)
    picks = [draw.choice(texts, len(texts)) for _ in range(1000)]
    drawn = np.array([[averages(ours, pick), averages(theirs, pick)] for pick in picks])

    def compared(ours, theirs):
        relative = np.array([unit == "%" for unit in MEASURES.values()])
        return np.where(relative, 100 * (ours / theirs - 1), ours - theirs)

    change = compared(we, they)
    low, high = np.percentile(compared(drawn[:, 0], drawn[:, 1]), [2.5, 97.5], axis=0)
    long = base.startswith("long-")
    limits, good = LIMITS["long" if long else "short"] | (SAME_WORDS if same_words else {}), {}
    print(f"{other} against {base}, {len(texts)} texts")
    for i, (key, unit) in enumerate(MEASURES.items()):
        least, most = limits[key]
        # Of the pitch, the measure of expression, the whole range has to be within the limits, not only the average.
        good[key] = least <= (low[i] if key == "pitch" and not same_words else change[i]) <= most
        print(f"  {key:9} {we[i]:8.3f} against {they[i]:8.3f}: {change[i]:+.3f} {unit:2} 95% range {low[i]:+.3f} to "
              f"{high[i]:+.3f}, allowed {least:+} to {most:+}  {'ok' if good[key] else 'MISSED'}")
    good["wrong"] = good["wrong"] and (low[0] <= 0 or same_words)
    if same_words:
        good["pairs"] = pairs(CLIPS / base, CLIPS / other, seeds)

    def tones(clips):
        return np.mean([np.mean([clip["tone"] for clip in clips[number] if not clip["endless"]], 0)
                        for number in texts], 0)

    apart = float(np.sqrt(np.mean((tones(ours) - tones(theirs)) ** 2)))
    good["tone"] = apart <= limits["tone"]
    print(f"  tone      {apart:.3f} dB apart, allowed {limits['tone']}  {'ok' if good['tone'] else 'MISSED'}")
    (ours_endless, ours_count), (their_endless, their_count) = endless(ours), endless(theirs)
    good["endless"] = ours_endless / ours_count - their_endless / their_count <= 3 / 600
    print(f"  endless   {ours_endless} of {ours_count} against {their_endless} of {their_count}  "
          f"{'ok' if good['endless'] else 'MISSED'}")
    if long:
        def jumps(clips):
            """Average size of the step in pitch and loudness, its average direction, and the silence."""
            every = np.array([seam for number in texts for clip in clips[number] if clip["parts"] > 1 or clip["whole"]
                              for seam in clip.get("seams", [])])
            return len(every), np.array([*abs(every[:, :2]).mean(0), *every.mean(0)])

        for clips, engine in ((ours, True), (theirs, "-engine-" in base)):
            for number in texts:
                for clip in clips[number]:
                    # What the original could not speak at once has seams of its own.
                    clip["whole"] = engine or clip["parts"] == 1
                    clip["seams"] = clip.get("seams", []) if clip["whole"] else []
        (count, we), (their, they) = jumps(ours), jumps(theirs)
        for i, key in enumerate(["pitch step", "level step", "pitch turn", "level turn", "silence"]):
            limit = limits["seams"][i]
            good[key] = abs(we[i] - they[i]) <= limit
            print(f"  seams: {key:10} {we[i]:+.3f} against {they[i]:+.3f}, allowed {limit} apart  "
                  f"{'ok' if good[key] else 'MISSED'}")
        print(f"  {count} and {their} seams")
    timed = [clip["timing"] for number in texts for clip in ours[number] if clip.get("timing")]
    if timed:
        shares = {who: 100 * np.divide(*np.sum([clip[who] for clip in timed], 0)) for who in ("engine", "python")}
        good["timing"] = shares["engine"] >= shares["python"] - 1
        print(f"  right word highlighted: engine {shares['engine']:.1f}%, Python {shares['python']:.1f}% of {len(timed)} "
              f"clips  {'ok' if good['timing'] else 'MISSED'}")
    return all(good.values())


# Wrong words in 100, likeness to the voice, length, how much pitch and loudness vary, how high and how loud the voice is,
# and how clear.
MEASURES = {"wrong": "", "likeness": "", "seconds": "%", "pitch": "%", "loudness": "%", "height": "st", "level": "dB",
            "clear": "dB"}
FAR = 1000
LIMITS = {
    "short": {"wrong": (-FAR, 0.6), "likeness": (-0.01, FAR), "seconds": (-2, 2), "pitch": (-10, FAR), "loudness": (-3, 3),
              "height": (-0.3, 0.3), "level": (-0.5, 0.5), "clear": (-0.3, FAR), "tone": 0.7},
}
# With 14 texts chance does more. For three measures the original with 5 seeds is further from itself with 8 others than the
# limits above in 1 of 20 cases, so these are where that happens in 1 of 20.
LIMITS["long"] = LIMITS["short"] | {"wrong": (-FAR, 0.9), "height": (-0.36, 0.36), "clear": (-0.33, FAR),
                                    "seams": (0.5, 0.7, 0.7, 0.7, 0.1)}

# If only the sound can differ.
SAME_WORDS = {"wrong": (-FAR, 0.2), "likeness": (-0.002, FAR), "seconds": (0, 0), "pitch": (-1, 1), "loudness": (-1, 1),
              "height": (-0.05, 0.05), "level": (-0.1, 0.1), "clear": (-0.1, FAR), "tone": 0.1}

# For each pair of clips: 99% of them, and all. Twice what other noise in the vocoder does to 670 clips, or what nobody
# hears if that is more. The tracker of the pitch sometimes jumps, which is why single clips may differ so much in it.
PAIRS = {"wrong": (2, 2), "likeness": (0.005, 0.005), "seconds": (0, 0), "pitch": (5.2, 16), "loudness": (1, 4),
         "height": (0.8, 1.3), "level": (0.3, 0.3), "clear": (1.7, 3.3), "tone": (0.3, 0.3), "moment": (0.6, 1.1)}


def marked(folders: list[Path]) -> bool:
    """Whether Resemble's own detector finds the mark in every clip of the folders that end with `-marked`, and in no other."""
    import perth
    detector, good = perth.PerthImplicitWatermarker(), True
    for folder in folders:
        has_mark, found = folder.name.endswith("-marked"), {}
        for path in sorted(folder.glob("*.wav")):
            samples, rate = soundfile.read(path, dtype="float32")
            found[path.stem] = float(np.mean(detector.get_watermark(samples, sample_rate=rate, round=False)))
        wrong = {name: value for name, value in found.items() if (value < 0.95 if has_mark else value > 0.1)}
        print(f"{folder.name}: {len(found)} clips, {min(found.values()):.3f} to {max(found.values()):.3f}, wrong: {wrong}")
        good &= bool(found) and not wrong
    return good


def main() -> None:
    global MODEL, CLIPS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["original", "engine", "flattened", "buzzing", "measure", "verdict", "watermark"])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--model", choices=["nano", "turbo"], default="nano")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--method", choices=["fast", "balanced", "original"], default="balanced")
    parser.add_argument("--program", type=Path, default=ROOT / "target/release/chatterbox_probe")
    way = parser.add_mutually_exclusive_group()
    way.add_argument("--neon", dest="way", action="store_const", const="neon", default="", help="speak as on Android")
    way.add_argument("--gpu", dest="way", action="store_const", const="gpu", help="the sound part on the GPU")
    way.add_argument("--noise", dest="way", action="store_const", const="noise", help="other noise in the vocoder")
    way.add_argument("--marked", dest="way", action="store_const", const="marked", help="with the watermark")
    parser.add_argument("--of", default="original")
    parser.add_argument("--same-words", action="store_true")
    parser.add_argument("--seeds")
    parser.add_argument("--against")
    options = parser.parse_args()
    MODEL = options.model
    if MODEL != "nano":
        CLIPS = ROOT / f"models/gate_{MODEL}"
    if options.what == "measure":
        return measure([CLIPS / name for name in options.names], options.shard)
    if options.what == "watermark":
        raise SystemExit(0 if marked([CLIPS / name for name in options.names]) else 1)
    if options.what == "verdict":
        chosen = [seeds and numbers(seeds) for seeds in (options.seeds, options.against)]
        raise SystemExit(0 if verdict(*options.names, *chosen, options.same_words) else 1)
    name, seeds = options.names
    if options.what == "original":
        make_original(name, numbers(seeds), options.shard)
    elif options.what == "engine":
        make_engine(name, options.method, numbers(seeds), options.shard, options.program, options.way)
    elif options.what == "flattened":
        make_flattened(name, numbers(seeds), options.shard)
    else:
        make_buzzing(name, numbers(seeds), options.shard, options.of)


if __name__ == "__main__":
    main()
