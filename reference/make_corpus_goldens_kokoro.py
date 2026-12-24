#!/usr/bin/env python
"""How Kokoro's own package reads the texts of the front end's corpus, to compare our front end with.

usage: make_corpus_goldens_kokoro.py

It is `KPipeline` with KittenTTS' fallback for unknown words in place of espeak. Compare with tests/check_kokoro.py.
"""
import argparse
import ast
import json
import re
import sys
import types
import typing
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sources/KittenTTS"))

# Hints, which the corpus does not have
HINTS = """\
[Kokoro](/kˈOkəɹO/) is a model.
I love [New York City](/nˌu jˈɔɹk/), really.
[Hello](+2) there [or](-1) [or](-2) [now](+1) [the](1) [cat](0) [an](0.5) [apple](-0.5).
Visit [our site](https://example.com/a) and [this](x).
He paid $[5](+2) and [$3.50](-1).
Say [Goethe](/ɡˈɜɹɾə/)'s name.
[10](-2) [1984](2) [B2B](1) [T-shirt](-2)
[]() [x]() [y](//) [z](/)
[well-known](/wˌɛl nˈOn/) man
un[believ](+2)able
[The quick brown](2) fox
[the](+1) [NASA](-1) [iPhone12](-1), [can't](/kˈɑnt/).
€[20](/twˈɛnti/) 30 and $[a](/ˈA/) 5
""".splitlines()


def load(models):
    """The text functions of the package's KPipeline, without the imports of the rest."""
    global g2p, pipeline, vocab
    from kittenml.kittentts2_tiny.frontend.english import Fallback
    from misaki import en

    tree = ast.parse((ROOT / "sources/kokoro/kokoro/pipeline.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "KPipeline")
    wanted = {"tokens_to_ps", "waterfall_last", "tokens_to_text", "en_tokenize"}
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    names = {**vars(typing), "en": en, "logger": types.SimpleNamespace(debug=lambda *_: None)}
    exec(compile(ast.Module([cls], []), "pipeline.py", "exec"), names)
    pipeline = names["KPipeline"]
    vocab = json.loads((models / "kokoro/config.json").read_text())["vocab"]
    data = models / "mini/g2p"
    fallback = Fallback(str(data / "g2p_bart_en_us"), str(data / "cmu_misaki_us.json"))
    g2p = en.G2P(trf=False, british=False, fallback=fallback, unk="")


def read(text):
    """= KPipeline.__call__"""
    chunks = []
    for line in re.split(r"\n+", text.strip()):
        if line.strip():
            chunks += [ps[:510] for _, ps, _ in pipeline.en_tokenize(None, g2p(line)[1]) if ps]
    tokens = [[0, *(vocab[c] for c in ps if c in vocab), 0] for ps in chunks]
    return json.dumps(dict(text=text, chunks=chunks, tokens=tokens), ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/corpus.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "goldens/corpus_kokoro.jsonl")
    parser.add_argument("--models", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    texts = [json.loads(line)["text"] for line in args.corpus.open(encoding="utf-8")] + HINTS
    with Pool(6, load, [args.models]) as pool:
        lines = pool.map(read, texts, chunksize=64)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(lines)} texts")


if __name__ == "__main__":
    main()
