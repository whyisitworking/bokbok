"""When each word is heard: worked out in Python first, and rewritten in `src/chatterbox/{text,timing}.rs`.

`words` finds the caller's words and their tokens, and `times` their places in the sound, from how much four attention
heads look at each text token and from the pauses in the sound."""
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

REPLACED = [("…", ", "), (":", ","), ("—", "-"), ("–", "-"), (" ,", ","), ("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'")]
class Word(NamedTuple):
    text: str
    start: int  # characters of the caller's text
    end: int
    tokens: range
def normalised(text):
    """What the original's punc_norm makes of it: characters, each with the place it came from, or None."""
    chars = [(c, i) for i, c in enumerate(text)]
    if chars and chars[0][0].islower(): chars[:1] = [(c, 0) for c in chars[0][0].upper()]
    joined = []
    for c, i in chars:
        if not c.isspace(): joined.append((c, i))
        elif joined and joined[-1][0] != ' ': joined.append((' ', None))
    for old, new in REPLACED:
        out, at = [], 0
        while at < len(joined):
            if ''.join(c for c, _ in joined[at:at + len(old)]) == old:
                places = [i for _, i in joined[at:at + len(old)] if i is not None]
                out += [(c, None if c == ' ' else places[0]) for c in new]; at += len(old)
            else: out.append(joined[at]); at += 1
        joined = out
    while joined and joined[-1][0] == ' ': joined.pop()
    if not joined or joined[-1][0] not in '.!?-,': joined.append(('.', None))
    return joined
def words(tokenizer, text):
    if not text: return tokenizer("You need to add some text for me to talk.").input_ids, []
    chars = normalised(text)
    encoded = tokenizer(''.join(c for c, _ in chars), return_offsets_mapping=True)
    ids, spans = encoded.input_ids, encoded.offset_mapping
    tags = {i for t, i in tokenizer.get_added_vocab().items() if t.startswith('[')}
    apart = [c == ' ' for c, _ in chars] + [True]
    for i, (a, b) in zip(ids, spans):
        if i in tags: apart[a:b] = [True] * (b - a)
    found, begin = [], None
    for at, gap in enumerate(apart):
        if not gap: begin = at if begin is None else begin
        elif begin is not None:
            part = chars[begin:at]
            if any(c.isalnum() for c, _ in part):
                places = [i for _, i in part if i is not None]
                tokens = [k for k, (a, b) in enumerate(spans) if a < at and b > begin and ids[k] not in tags]
                start = min(places); end = start + len(text[start:max(places) + 1].split()[0])  # "Yes ," is one word for the original
                found.append(Word(text[start:end], start, end, range(tokens[0], tokens[-1] + 1)))
            begin = None
    return ids, found


STEP = 0.04
def path(share, skip):
    """The text token at each speech token, never going back. `skip` is the price of every text token passed over."""
    good = np.log(share + 1e-4); steps, texts = good.shape; price = skip * np.arange(texts)
    best = good[0] - price; came = np.zeros((steps, texts), int)
    for t in range(1, steps):
        ahead = best + price; furthest = np.maximum.accumulate(ahead)
        source = np.maximum.accumulate(np.where(ahead >= furthest, np.arange(texts), 0))
        moved = np.full(texts, -np.inf); moved[1:] = furthest[:-1] - price[:-1]
        stays = best >= moved; came[t] = np.where(stays, np.arange(texts), np.concatenate([[0], source[:-1]]))
        best = good[t] + np.where(stays, best, moved)
    at = [int(np.argmax(best - price[::-1]))]
    for t in range(steps - 1, 0, -1): at.append(int(came[t, at[-1]]))
    return np.array(at[::-1])
def raw_starts(share, words, skip):
    """Seconds. What is passed over starts with what comes next."""
    p = path(share, skip); return np.array([np.searchsorted(p, w.tokens.start) * STEP for w in words])


RATE = 24000
@dataclass
class Settings:
    skip: float      # price of a text token passed over
    before: float    # a word belongs to a pause from this long before it on
    delay: float     # added in running speech
    shortest: float  # pause that counts
    depth: float = 28  # dB under the loud parts that count as quiet
def pauses(wav, shortest, depth=28):
    """Seconds. Quiet is `depth` dB under the 95th percentile, in windows of 20 ms every 10 ms."""
    windows = np.lib.stride_tricks.sliding_window_view(wav, RATE // 50)[::RATE // 100]
    loud = 10 * np.log10((windows ** 2).mean(1) + 1e-10); quiet = loud < np.percentile(loud, 95) - depth
    edges = np.flatnonzero(np.diff(np.concatenate([[0], quiet, [0]]))).reshape(-1, 2)
    return [(a * .01, b * .01 + .01) for a, b in edges.tolist() if (b - a + 1) * .01 >= shortest]
def dipped(raw, wav, delay, reach=.12, price=20):
    """Every start but the first moved to the quietest moment near it, in windows of 40 ms; `price` dB for 100 ms of distance."""
    power = np.pad(np.asarray(wav, float) ** 2, RATE // 50); total = np.cumsum(np.concatenate([[0], power]))
    loud = 10 * np.log10((total[RATE // 25:] - total[:-(RATE // 25)])[::RATE // 100].clip(0) / (RATE // 25) + 1e-8); out = np.array(raw, float)
    for i in range(1, len(out)):
        middle = out[i] + delay; t = np.arange(max(0, int((middle - reach) * 100)), min(len(loud), int((middle + reach) * 100) + 1))
        out[i] = t[np.argmin(loud[t] + price * ((t * .01 - middle) / .1) ** 2)] * .01 if len(t) else middle
    return np.maximum.accumulate(out) if len(out) else out
def corrected(raw, found, length, s):
    """Start and end of every word. After a pause a word starts where the sound does, and the one before ends with it."""
    raw = np.asarray(raw, float); starts, ends = raw + s.delay, {}; last = length; near = {}
    for a, b in found:
        if b >= length - .03: last = a; continue
        if not len(raw): continue
        w = int(np.argmin(abs(raw - a)))
        if a - s.before <= raw[w] <= b and (w not in near or abs(raw[w] - a) < abs(raw[w] - near[w][0])): near[w] = (a, b)
    for w, (a, b) in near.items():
        starts[w] = b; starts[:w] = np.minimum(starts[:w], a); ends[w - 1] = a
    starts = np.minimum(np.maximum.accumulate(starts), length) if len(raw) else starts
    return [(float(x), float(max(x, ends.get(i, starts[i + 1] if i + 1 < len(raw) else last)))) for i, x in enumerate(starts)]
def times(share, words, wav, s):
    return corrected(dipped(raw_starts(share, words, s.skip), wav, s.delay), pauses(wav, s.shortest, s.depth), len(wav) / RATE, replace(s, delay=0))


SETTINGS = Settings(skip=0.5, before=0.24, delay=0.08, shortest=0.12, depth=28)
