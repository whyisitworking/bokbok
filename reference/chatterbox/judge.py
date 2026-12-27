"""Does the engine speak as well, and with as much life, as the original? Both speak the same texts with several seeds,
and everything here compares averages, because no two seeds give the same speech.

    judge.py original SET SEEDS [--shard I/N]                    clips of the original, for example for seeds 0-9
    judge.py engine SET SEEDS --method fast|original             clips of `target/release/chatterbox_probe`
    judge.py flattened SET SEEDS                                 the original's with 15% less movement in the pitch
    judge.py measure FOLDER... [--shard I/N]                     what follows is measured once per clip
    judge.py verdict BASE OTHER [--seeds SEEDS] [--against SEEDS]

SET is `short`, the 60 texts, or `long`. Clips are in `models/gate/SET-WHO`, each with what was measured beside it."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile
import torch
from texts import LONG, TEXTS

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "models/gate"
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
    model, said = load(), {}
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


def make_engine(name: str, method: str, seeds: list[int], shard: str, program: Path) -> None:
    for number, seed, path in work(SETS[name], seeds, CLIPS / f"{name}-engine-{method}", shard):
        text, dump, sound = SETS[name][number], path.with_suffix(".dump"), path.with_suffix(".part")
        subprocess.run([program, ROOT / "models/chatterbox_nano", text, sound,
                        "--method", method, "--seed", str(1000 * seed + number), "--dump", dump, "--threads", "2"],
                       check=True, stdout=subprocess.DEVNULL)
        pieces = json.loads(dump.read_text())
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


# --- Measuring

HOP = 480


def semitones(samples: np.ndarray) -> np.ndarray:
    """The pitch every 20 ms, not a number where there is none."""
    pitch, _, _ = librosa.pyin(samples, fmin=65, fmax=500, sr=RATE, frame_length=1536, hop_length=HOP)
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


def spread_of_loudness(level: np.ndarray) -> float:
    """Of what is speech: at most 35 dB below the loud parts."""
    return float(np.std(level[level > np.percentile(level, 95) - 35]))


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
        self.encoder.load_state_dict(load_file(folder() / "ve.safetensors"))
        self.encoder.eval()
        conditions = torch.load(folder() / "conds.pt", weights_only=True, map_location="cpu")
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
    _tokenizer = globals().get("_tokenizer") or AutoTokenizer.from_pretrained(folder())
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


def measure(folders: list[Path], shard: str) -> None:
    listener = Listener()
    index, count = map(int, shard.split("/"))
    for path in [path for folder in folders for path in sorted(folder.glob("*.wav"))][index::count]:
        out = path.with_suffix(".measured")
        if out.exists():
            continue
        facts, (samples, _) = json.loads(path.with_suffix(".json").read_text()), soundfile.read(path)
        wave, logits = listener.logits(samples)
        heard, expected = listener.heard(logits), plain(facts["text"])
        pitch, level = semitones(samples), loudness(samples)
        result = dict(words=len(expected), wrong=distance(expected, heard), heard=" ".join(heard),
                      likeness=listener.likeness(wave), seconds=len(samples) / RATE, endless=facts["endless"],
                      pitch=spread_of_pitch(pitch), loudness=spread_of_loudness(level), parts=facts["parts"])
        if "pieces" in facts and not facts["endless"]:
            result["timing"] = of_words(listener, facts, samples)
        out.write_text(json.dumps(result))


# --- Verdict

def verdict(base: str, other: str, seeds: list[int] | None, against: list[int] | None) -> bool:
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
        return np.array([100 * wrong / words, *(mean(lambda clip: clip[key]) for key in MEASURES[1:])])

    draw = np.random.default_rng(0)
    we, they = averages(ours, texts), averages(theirs, texts)
    picks = [draw.choice(texts, len(texts)) for _ in range(1000)]
    drawn = np.array([[averages(ours, pick), averages(theirs, pick)] for pick in picks])

    def compared(ours, theirs):
        """Points for the wrong words and the likeness, percent for the others."""
        relative = 100 * (ours / theirs - 1)
        return np.where([True, True, False, False, False], ours - theirs, relative)

    change = compared(we, they)
    low, high = np.percentile(compared(drawn[:, 0], drawn[:, 1]), [2.5, 97.5], axis=0)
    (ours_endless, ours_count), (their_endless, their_count) = endless(ours), endless(theirs)
    good = {
        "wrong": change[0] <= 0.6 and low[0] <= 0,
        "likeness": change[1] >= -0.01,
        "seconds": abs(change[2]) <= 2,
        "pitch": low[3] > -10,
        "loudness": abs(change[4]) <= 3,
        "endless": ours_endless / ours_count - their_endless / their_count <= 3 / 600,
    }
    print(f"{other} ({ours_count} clips) against {base} ({their_count} clips), {len(texts)} texts")
    for i, key in enumerate(MEASURES):
        unit = "" if i < 2 else "%"
        print(f"  {key:9} {we[i]:8.3f} against {they[i]:8.3f}: {change[i]:+.3f}{unit}, 95% range {low[i]:+.3f} to "
              f"{high[i]:+.3f}  {'ok' if good[key] else 'MISSED'}")
    print(f"  endless   {ours_endless} of {ours_count} against {their_endless} of {their_count}  "
          f"{'ok' if good['endless'] else 'MISSED'}")
    timed = [clip["timing"] for number in texts for clip in ours[number] if clip.get("timing")]
    if timed:
        shares = {who: 100 * np.divide(*np.sum([clip[who] for clip in timed], 0)) for who in ("engine", "python")}
        good["timing"] = shares["engine"] >= shares["python"] - 1
        print(f"  right word highlighted: engine {shares['engine']:.1f}%, Python {shares['python']:.1f}% of {len(timed)} "
              f"clips  {'ok' if good['timing'] else 'MISSED'}")
    return all(good.values())


MEASURES = ["wrong", "likeness", "seconds", "pitch", "loudness"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["original", "engine", "flattened", "measure", "verdict"])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--method", choices=["fast", "original"], default="fast")
    parser.add_argument("--program", type=Path, default=ROOT / "target/release/chatterbox_probe")
    parser.add_argument("--seeds")
    parser.add_argument("--against")
    options = parser.parse_args()
    if options.what == "measure":
        return measure([CLIPS / name for name in options.names], options.shard)
    if options.what == "verdict":
        chosen = [seeds and numbers(seeds) for seeds in (options.seeds, options.against)]
        raise SystemExit(0 if verdict(*options.names, *chosen) else 1)
    name, seeds = options.names
    if options.what == "original":
        make_original(name, numbers(seeds), options.shard)
    elif options.what == "engine":
        make_engine(name, options.method, numbers(seeds), options.shard, options.program)
    else:
        make_flattened(name, numbers(seeds), options.shard)


if __name__ == "__main__":
    main()
