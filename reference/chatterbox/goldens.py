#!/usr/bin/env python
"""Save what the original gives, for the tests in `src/chatterbox`: models/chatterbox_nano_golden.ktw.

    python goldens.py [--model nano|turbo] [--out ../../models]     # everything, about 3 minutes for Nano

The model speaks with its own voice. Random numbers are saved with the results. `torch.multinomial` cannot be replayed,
so tokens are drawn here: from one uniform number each, by a running sum over the tokens in the order of their numbers.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.distributions.uniform import Uniform

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference"))
import chatterbox.models.s3gen.decoder as decoder_module
import chatterbox.models.s3gen.transformer.upsample_encoder as encoder_module
from chatterbox.models.s3gen.const import S3GEN_SIL
from chatterbox.tts_turbo import punc_norm
from container import KIND_BYTES, KIND_I32, Writer
from convert import TIMING_HEADS
from source import load
from texts import TEXTS
from timing import SETTINGS, times, words
from watermark import mark
from transformers.generation.logits_process import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                                    TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper)

MEDIUM = ("In four hundred metres, turn left onto Station Road. Then keep right, and take the second exit at the "
          "roundabout.")
CASES = {
    "short": "Turn left.",
    "medium": MEDIUM,
    "long": MEDIUM + " After the bridge, stay in the middle lane for two kilometres, then follow the signs for the "
            "airport. Your destination is on the right, just past the petrol station.",
    "numbers": "The meeting on March 3rd, 2027 starts at 9:45 and costs $12.50 per person.",
    "question": "Are you sure you want to delete this file? It can't be undone!",
}
START, STOP, LONGEST = 6561, 6562, 1001
# Tokens at the end of the clip that are not frozen: the encoder looks ahead from them.
OPEN = 6

PROCESSORS = LogitsProcessorList([TemperatureLogitsWarper(0.8), TopKLogitsWarper(1000), TopPLogitsWarper(0.95),
                                  RepetitionPenaltyLogitsProcessor(1.2)])


def probabilities(logits: torch.Tensor, earlier: list[int]) -> torch.Tensor:
    return torch.softmax(PROCESSORS(torch.tensor([earlier]), logits[None]), -1)[0]


class Original:
    """The parts of the original, one by one."""

    def __init__(self, model: str = "nano"):
        self.model, self.heads = load(model=model), TIMING_HEADS[model]
        self.voice = self.model.conds
        self.frozen = None                      # tokens of the clip that see nothing but each other
        for module in (decoder_module, encoder_module):
            module.add_optional_chunk_mask = self.masked(module.add_optional_chunk_mask)

    def masked(self, original):
        def mask(x, *arguments, **named):
            result = original(x, *arguments, **named)
            if self.frozen is None:
                return result
            steps = x.shape[1]
            frozen = self.frozen * (steps // self.tokens)
            result = result.bool().expand(1, steps, steps).clone()
            result[:, :frozen, frozen:] = False
            return result
        return mask

    def text(self, text: str) -> torch.Tensor:
        return self.model.tokenizer(punc_norm(text), return_tensors="pt").input_ids

    def embedded(self, text: torch.Tensor, speech: list[int]) -> torch.Tensor:
        return self.model.t3.prepare_input_embeds(t3_cond=self.voice.t3, text_tokens=text,
                                                  speech_tokens=torch.tensor([speech]), cfg_weight=0.0)[0]

    def speak(self, text: torch.Tensor, uniform: torch.Tensor) -> list[int]:
        """The tokens, with the one that ends them."""
        t3, tokens = self.model.t3, []
        out = t3.tfmr(inputs_embeds=self.embedded(text, [START]), use_cache=True)
        for number in uniform:
            logits = t3.speech_head(out[0][:, -1])[0]
            sums = probabilities(logits, tokens or [START]).double().cumsum(0)
            tokens.append(int(torch.searchsorted(sums, number.double() * sums[-1], right=True)))
            if tokens[-1] == STOP:
                break
            out = t3.tfmr(inputs_embeds=t3.speech_emb(torch.tensor([tokens[-1:]])), use_cache=True,
                          past_key_values=out.past_key_values)
        return tokens

    def logits(self, text: torch.Tensor, tokens: list[int]) -> torch.Tensor:
        """Row `i` is what token `i` was drawn from."""
        hidden = self.model.t3.tfmr(inputs_embeds=self.embedded(text, [START, *tokens[:-1]]))[0]
        return self.model.t3.speech_head(hidden[0, -len(tokens):])

    def shares(self, text: torch.Tensor, tokens: list[int]) -> torch.Tensor:
        """How much the four heads look at each text token when token `i` is drawn: each head divided by its own sum over
        the text, then their mean."""
        config = self.model.t3.tfmr.config
        usual, config._attn_implementation = config._attn_implementation, "eager"
        layers = self.model.t3.tfmr(inputs_embeds=self.embedded(text, [START, *tokens[:-1]]), output_attentions=True,
                                    use_cache=False).attentions
        config._attn_implementation = usual
        begin = layers[0].shape[-1] - len(tokens) - text.shape[1]
        heads = torch.stack([layers[layer][0, head, -len(tokens):, begin:begin + text.shape[1]]
                             for layer, head in self.heads])
        return (heads / heads.sum(2, keepdim=True)).mean(0)

    def spectrogram(self, tokens: torch.Tensor, noise: torch.Tensor, times: list[float], frozen: bool,
                    keep: dict | None = None) -> torch.Tensor:
        """`tokens` and `noise` begin with the clip's."""
        flow, clip = self.model.s3gen.flow, self.voice.gen
        self.tokens, clip_tokens = len(tokens), clip["prompt_token"].shape[1]
        self.frozen = clip_tokens - OPEN if frozen else None
        speaker = flow.spk_embed_affine_layer(torch.nn.functional.normalize(clip["embedding"], dim=1))
        hidden, _ = flow.encoder(flow.input_embedding(tokens[None]), torch.tensor([len(tokens)]))
        hidden = flow.encoder_proj(hidden).transpose(1, 2)
        condition = torch.zeros_like(hidden)
        condition[:, :, :2 * clip_tokens] = clip["prompt_feat"].transpose(1, 2)
        x, mask = noise[None], torch.ones(1, 1, hidden.shape[2])
        for step, (begin, end) in enumerate(zip(times, times[1:])):
            begin, end = torch.tensor([begin]), torch.tensor([end])
            velocity = flow.decoder.estimator(x, mask, hidden, begin, speaker, condition, end)
            x = x + (end - begin) * velocity
            if keep is not None:
                keep[f"step.{step}"] = velocity[0]
        self.frozen = None
        if keep is not None:
            keep.update(encoded=hidden[0], speaker=speaker[0])
        return x[0, :, 2 * clip_tokens:]

    def excitation(self, pitch: torch.Tensor) -> dict[str, torch.Tensor]:
        """The vocoder's excitation, and the random numbers in it."""
        vocoder, drawn = self.model.s3gen.mel2wav, {}
        sample, normal = Uniform.sample, torch.randn_like

        def phases(*arguments, **named):
            drawn["phases"] = sample(*arguments, **named)
            return drawn["phases"]

        def noise(*arguments, **named):         # the second call makes noise that the original throws away
            numbers = normal(*arguments, **named)
            drawn.setdefault("harmonic_noise", numbers)
            return numbers

        Uniform.sample, torch.randn_like = phases, noise
        try:
            excitation, _, _ = vocoder.m_source(vocoder.f0_upsamp(pitch[None, None]).transpose(1, 2))
        finally:
            Uniform.sample, torch.randn_like = sample, normal
        return dict(phases=drawn["phases"].reshape(-1), harmonic_noise=drawn["harmonic_noise"][0],
                    excitation=excitation.reshape(-1))

    def sound(self, mel: torch.Tensor, keep: dict) -> torch.Tensor:
        vocoder = self.model.s3gen.mel2wav
        keep["pitch"] = vocoder.f0_predictor(mel[None])[0]
        keep.update(self.excitation(keep["pitch"]))
        with hooked(keep, spectrum=vocoder.conv_post):
            wave = vocoder.decode(x=mel[None], s=keep["excitation"][None, None])[0].reshape(-1)
        fade = self.model.s3gen.trim_fade
        wave[:len(fade)] *= fade
        return wave


@contextlib.contextmanager
def hooked(keep: dict, **modules):
    """Keeps the results of modules, as [channels][steps] where they are given the other way round."""
    def hook(name):
        def take(_module, _inputs, output):
            output = output[0] if isinstance(output, tuple) else output
            keep[name] = output[0].clone()
        return take
    handles = [module.register_forward_hook(hook(name)) for name, module in modules.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def case(original: Original, name: str, text: str, seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    out = {"uniform": torch.rand(LONGEST), "text": original.text(text)[0]}
    tokens = original.speak(out["text"][None], out["uniform"])
    assert tokens[-1] == STOP and all(token < START for token in tokens[:-1]), name
    out.update(tokens=torch.tensor(tokens), logits=original.logits(out["text"][None], tokens),
               shares=original.shares(out["text"][None], tokens))
    clip = original.voice.gen["prompt_token"][0].long()
    all_tokens = torch.cat([clip, torch.tensor(tokens[:-1] + [S3GEN_SIL] * 3)])
    out["noise"] = noise = torch.randn(80, 2 * len(all_tokens))
    encoder, stages = original.model.s3gen.flow.encoder, {}
    with hooked(stages, embedded=encoder.embed, ahead=encoder.pre_lookahead_layer, first=encoder.encoders[0],
                sixth=encoder.encoders[-1], doubled=encoder.up_embed, last=encoder.up_encoders[-1]):
        out["mel.original"] = original.spectrogram(all_tokens, noise, [0.0, 0.5, 1.0], False, out)
    out.update({f"encoder.{stage}": value.T for stage, value in stages.items()})
    out["mel.original.frozen"] = original.spectrogram(all_tokens, noise, [0.0, 0.5, 1.0], True)
    out["mel.fast"] = original.spectrogram(all_tokens, noise, [0.0, 1.0], False)
    out["mel.fast.frozen"] = original.spectrogram(all_tokens, noise, [0.0, 1.0], True)
    out["sound"] = original.sound(out["mel.original"], out)
    out["marked"] = mark(original.model.watermarker.perth_net.encoder, out["sound"])
    return out


def choices(golden: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """40 rows of logits, with what the original's four steps make of them."""
    tokens = golden["tokens"].tolist()
    rows = [round(i * (len(tokens) - 1) / 39) for i in range(40)]
    made = [probabilities(golden["logits"][row], tokens[:row] or [START]) for row in rows]
    return {"rows": torch.tensor(rows), "probabilities": torch.stack(made)}


def timing_case(original: Original, text: str, seed: int) -> dict:
    torch.manual_seed(seed)
    ids, found = words(original.model.tokenizer, text)
    ids = torch.tensor([ids])
    tokens = original.speak(ids, torch.rand(LONGEST))
    assert tokens[-1] == STOP
    shares = original.shares(ids, tokens)[[token < START for token in tokens]]
    speech = torch.cat([torch.tensor(tokens)[torch.tensor(tokens) < START], torch.tensor([S3GEN_SIL] * 3)])
    sound = original.model.s3gen.inference(speech_tokens=speech, ref_dict=original.voice.gen, n_cfm_timesteps=2)[0][0]
    heard = times(shares.numpy(), found, sound.numpy(), SETTINGS)
    place = [(len(text[:w.start].encode()), len(text[:w.end].encode()), w.tokens.start, w.tokens.stop) for w in found]
    return dict(string=text, text=ids[0], tokens=torch.tensor(tokens), shares=shares, sound=sound,
                words=torch.tensor(place), times=torch.tensor(heard))


def odd_texts() -> list[str]:
    """What the corpus lacks."""
    parts = ["🙂", "👩‍🚀", "e\u0301", "“so”", "‘it’s’", "[laugh]", "[clear throat]", "[Laugh]", "[ laugh]", "<|endoftext|>",
             "\t", "\x1c", "\u00a0", "\u200b", "\u3000", "ß", "ⅰ", "Ω", "½", "²", "१२३", "你好", "…", " ,", "—", "don't",
             "I'LL", "we've", "'s", "a:b", "1,234.5", "()", "%", "\r\n", "ǅ", "ʰ", "$5", "!!", "?", "-"]
    odd = [" ", "  \n ", ".", ",", "…", "🙂", " hello", "ßa", "ⅰ", "ⅰ a", "ŉ", "hello ", "hello\x1c", "\x1chello", "éa",
           "[laugh]", "[laugh] Hello", "Hello[laugh]there", "a <|endoftext|> b", "What?”", "“Yes , it’s $5” [laugh] — ok…",
           "x" * 300, "ends with a quote\"", "ends-", "Hello   there", "Hello\u00a0there", "\ud7ff\ue000", "\U0010ffff"]
    draw = np.random.default_rng(0)
    while len(odd) < 200:
        odd.append(draw.choice(["", " "]).join(draw.choice(parts, draw.integers(1, 9))))
    return odd


def reading(original: Original) -> dict[str, tuple]:
    """Texts and the original's tokens for them."""
    corpus = [json.loads(line)["text"] for line in open(ROOT / "reference/data/corpus.jsonl", encoding="utf-8")]
    texts = [text for text in [*TEXTS, *odd_texts(), *corpus] if text]
    tokens = [original.model.tokenizer(punc_norm(text)).input_ids for text in texts]
    return {"texts": np.frombuffer("".join(texts).encode(), np.uint8), "tokens": np.concatenate(tokens),
            "text_lengths": np.array([len(text.encode()) for text in texts]), "token_lengths": np.array([len(t) for t in tokens])}


def add(out: Writer, name: str, value) -> None:
    if isinstance(value, str):
        value = np.frombuffer(value.encode(), np.uint8)
    value = value.numpy() if isinstance(value, torch.Tensor) else value
    kind = {"u": KIND_BYTES, "i": KIND_I32}.get(value.dtype.kind, 0)
    out.add(name, value, kind)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=tuple(TIMING_HEADS), default="nano")
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    arguments = parser.parse_args()
    out, original = Writer(), Original(arguments.model)
    for name, value in reading(original).items():
        add(out, f"reading.{name}", value)
    for seed, (name, text) in enumerate(CASES.items()):
        golden = case(original, name, text, seed)
        if name == "medium":
            golden.update(choices(golden))
        for key, value in golden.items():
            add(out, f"{name}.{key}", value)
        print(name, len(golden["tokens"]), "tokens, highest pitch", float(golden["pitch"].max()), flush=True)
    voiced = torch.cat([torch.full((100,), 180.0), torch.zeros(50), torch.linspace(90, 300, 100)])
    for key, value in {"pitch": voiced, **original.excitation(voiced)}.items():
        add(out, f"voiced.{key}", value)
    for i, text in enumerate(TEXTS[::2]):
        for key, value in timing_case(original, text, i).items():
            add(out, f"timing.{i}.{key}", value)
    arguments.out.mkdir(parents=True, exist_ok=True)
    path = arguments.out / f"chatterbox_{arguments.model}_golden.ktw"
    print(f"{path}: {out.save(path) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
