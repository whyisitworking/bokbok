# Comparison with the original Chatterbox Nano

Makes the library's files of Chatterbox Nano, and saves what the original gives for the tests in `src/chatterbox`.

The original is [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) at `ab55923`, with the weights of
[ResembleAI/chatterbox-nano](https://huggingface.co/ResembleAI/chatterbox-nano) at `71ccd1d`. Both are under the MIT licence.

In this folder:

```bash
uv venv -p 3.11 && uv pip install --no-deps -r requirements.txt
source .venv/bin/activate
hf download ResembleAI/chatterbox-nano --revision 71ccd1d0081b430592cea481f4307e764e07bc64
python convert.py                       # models/chatterbox_nano.ktw and .cbv, what apps use
python convert.py --precision fp32      # models/chatterbox_nano_fp32.ktw, to compare with PyTorch
python goldens.py                       # models/chatterbox_nano_golden.ktw, about 3 minutes
python convert.py --cloning             # models/chatterbox_nano_clone.ktw, for making voices
python convert.py --cloning --precision fp32
python clone_goldens.py                 # models/chatterbox_nano_clone_golden.ktw
python settings_goldens.py              # models/chatterbox_nano_settings_golden.ktw, after goldens.py
python -m pytest test_convert.py
```

Chatterbox Turbo has a larger language part and is otherwise the same. Its weights are
[ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) at `749d1c1`, also MIT. The language
part alone is enough beside Nano's download; a full download of Turbo works as well. `test_convert.py` needs it too.

```bash
hf download ResembleAI/chatterbox-turbo t3_turbo_v1.safetensors --revision 749d1c1a46eb10492095d68fbcf55691ccf137cd
python convert.py --model turbo         # models/chatterbox_turbo.ktw and .cbv
python convert.py --model turbo --precision fp32
python goldens.py --model turbo         # models/chatterbox_turbo_golden.ktw, about 6 minutes
python judge.py original short 0-9 --model turbo      # judge.py takes --model too; its clips are in models/gate_turbo
```

Making voices needs nothing else: both models use Nano's `chatterbox_nano_clone.ktw`.

Then, in the root of the repository:

```bash
cargo test --release --features chatterbox,probes -- --include-ignored
```

| File | |
|---|---|
| `source.py` | loads the original, after checking its files |
| `convert.py` | the converter; says how the tensors are stored |
| `goldens.py` | runs the original part by part and saves its results, with the random numbers it used |
| `clone.py` | makes a voice file from a recording, as the original does. The library's `clone_probe` does the same without Python |
| `clone_goldens.py` | saves how the original makes a voice, step by step, from recordings of its own voice |
| `settings_goldens.py` | saves what the original makes of other settings for how freely the model chooses |
| `watermark.py` | the watermark at 24 kHz, as the library adds it |
| `letters.py` | writes `src/chatterbox/letters.rs`: letters and numbers as the original's tokenizer sees them |
| `timing.py` | word times in Python, which the library's are compared with |
| `texts.py` | 60 texts, and 14 long ones |
| `judge.py` | compares clips of the library with clips of the original: wrong words, voice, length, and how lively they are |

`judge.py` needs a few hours and about 1 GB for all clips, see its beginning. It also downloads a speech recogniser of 378 MB,
wav2vec 2.0, the first time.
