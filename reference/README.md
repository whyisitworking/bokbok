# Comparison with the original models

The library must read a text like the original Python code, and sound like the original PyTorch models. This folder runs
those originals, keeps what they give (the "goldens"), and compares the library with it. It also holds the converters that
make the library's model files.

None of this is part of the library or of a package.

## Set up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). In this folder:

```bash
uv venv -p 3.11 && uv pip install -r requirements.txt
source .venv/bin/activate
python fetch_sources.py     # the original code of KittenTTS and Kokoro, at fixed commits, into sources
python fetch_weights.py     # the original weights, at fixed revisions, into weights
```

`fetch_weights.py --families nano` fetches one model only. Kokoro's text processing also needs the dictionaries of `mini`.

Then make what the comparison needs, which is not in Git:

```bash
python make_goldens.py                  # sound: 11 texts for each of the 4 models
python make_corpus_goldens.py           # how KittenTTS reads the 15,111 texts of data/corpus.jsonl
python make_corpus_goldens_kokoro.py    # how Kokoro's package reads them
```

## Compare

The library's own model files have to be in `models`, where `scripts/fetch-models.sh` or the converters put them. In the root
of the repository:

```bash
cargo build --release --features probes
reference/.venv/bin/python -m pytest reference/tests
```

The feature `probes` adds hooks to the C API and a few small programs. Never put such a build into an app. `BB_LIB` names
another library, `BB_PROBES` another folder with the programs, and `BB_ACCELERATE=0` tests the kernels that phones use on a
Mac.

| Tests | What they compare |
|---|---|
| `test_library.py` | The sound and every stage of the network, in all precisions, and the C API |
| `test_frontend.py` | The reading of the 15,111 texts at every step, and regular expressions, Unicode and number words on their own |
| `test_original.py` | The comparison itself: the goldens reproduce, and good and bad candidates are told apart |

### On a phone

`library.py` writes the inputs of the goldens into one file for `bokbok-bench`, and turns what that saves into something to
compare. In this folder, with `bokbok-bench` [built for Android](../docs/development.md#build):

```bash
python library.py make-inputs --family nano --out nano.ktin
adb push ../target/aarch64-linux-android/release/bokbok-bench ../models/nano.ktw nano.ktin /data/local/tmp/
adb shell "cd /data/local/tmp && ./bokbok-bench nano.ktw nano.ktin --out nano.ktout"
adb pull /data/local/tmp/nano.ktout
python library.py read-outputs --family nano --ktin nano.ktin --ktout nano.ktout --out out/nano
python compare.py synth --golden goldens/nano --candidate out/nano --tier exact
```

## Acceptance tiers

**`exact`** is for single precision, given the same noise as the original. For every piece of text:

- the tokens and the length of every sound are identical
- each stage of the network that the candidate contains is within its limit, listed in `metrics.py`
- the waveform has a signal-to-noise ratio of at least 25 dB, or 20 dB for Kokoro
- the log-mel spectrograms, aligned by the lengths of the sounds, correlate to at least 0.9995

**`reduced`** is for half precision, int8 or the library's own noise:

- the length of every sound is within one frame (25 ms)
- the total is within 2 frames or 2%, whichever is more
- the log-mel spectrograms correlate to at least 0.99

How others do, over 12 pieces each for pico, nano and mini:

| Candidate | Log-mel correlation | Lengths identical | `exact` | `reduced` |
|---|---|---|---|---|
| The original with other noise | 0.9986 to 0.9999 | 100% | not applicable | pass |
| The original with rounding errors in all weights | at least 0.99998 | 100% | 36 of 36 | pass |
| KittenML's int8 model | 0.9943 to 0.9997 | 95 to 100% | fail | 36 of 36 |
| KittenML's int4 model | 0.9837 to 0.9990 | 88 to 100% | fail | 33 of 36 |
| Another voice | 0.82 to 0.98 | 39 to 67% | fail | fail |

So `reduced` asks the library to be at least as close as KittenML's own int8 model. `perturb.py` makes such candidates.

**Why 25 dB is enough:** the phase of the harmonics adds up over every sample, so a difference of 1e-6 in the pitch becomes a
drift. Even correct single-precision code reaches only 33 to 69 dB. Everything before that agrees to about 1e-6.

## The format of a candidate

A file `<case>.npz` for each case, with these arrays for each piece of text `i`:

- `c<i>.tokens`, `c<i>.durations` (int64) and `c<i>.wav` (float32, 600 samples for each frame of the durations), all with one
  dimension. `reduced` does not need the tokens
- any stage of the network, by the name and in the shape that `STAGES` in `original/kitten.py` lists. This is how to find where
  a difference begins

The inputs are in the golden itself: `c<i>.tokens`, `c<i>.style`, and the speed in `manifest.json`. So is the noise that the
decoder drew: `noise.rand_ini`, `noise.sine` and `noise.source`. The first changes nothing, since the network throws away what
depends on it, and PyTorch computes the last without using it. The library takes `noise.sine`.

## Files

| File | What it does |
|---|---|
| `original/` | Runs the original networks, unchanged, and records every stage |
| `compare.py`, `metrics.py` | The comparison and its limits |
| `library.py` | Runs the library through its C API |
| `convert_weights.py`, `convert_frontend.py` | Write the library's files into `models` |
| `make_corpus.py` | Writes `data/corpus.jsonl`. Needs the word lists of macOS in `/usr/share/dict` |
| `make_fixture.py` | Picks a few hundred of those texts for `cargo test`, into `tests/data` |
| `make_patterns.py` | Writes `data/patterns.json`, the regular expressions of the original code |
| `make_unicode_tables.py` | Writes `src/fe/unicode_tables.rs` |
| `perturb.py` | Makes candidates with known faults |
| `bench_onnx.py` | Times KittenML's ONNX models |

## Where the texts come from

Part of the texts in `data/corpus.jsonl` are sentences from the documentation of Python (the module `pydoc_data.topics`),
unchanged, alone and joined into longer texts. They are © 2001-2026 Python Software Foundation, under the
[PSF License](../licenses/PSF-Python-3.11.txt). [`tests/data/frontend.txt`](../tests/data/frontend.txt) and
[`frontend_kokoro.txt`](../tests/data/frontend_kokoro.txt) have a selection of the corpus, including some of these sentences,
with their phonemes. So has [`frontend_kokoro_app.txt`](../tests/data/frontend_kokoro_app.txt), but that is the library's own
output, for a test in [`tests/frontend.rs`](../tests/frontend.rs).

The words, names and phrases are from the lists in `/usr/share/dict` on macOS. All other texts were written or generated for
this project. No library or package contains any of these texts.
