# Kitten TTS 2 native port: Phase 0 (reference and test harness, English)

Phase 0 builds the yardstick for the Rust port: fp32 reference outputs ("goldens") for
pico, nano, mini and Kokoro-82M, a grader that checks a port against them, and ONNX Runtime baselines to beat.
It covers only the English path: the espeak-free front end and the Apache-2.0 weights.

| What | Where |
|---|---|
| Upstream reference code, pinned | `third_party/KittenTTS` @ `7dbd28f` (2026-12-14) |
| Kokoro's network, pinned | `third_party/kokoro` @ `dfb907a` (2025-08-06), used by `kitten_ref/kokoro.py` |
| Model files, pinned Hub revisions | `models/<family>/`, `models/revisions.json` |
| Instrumented fp32 reference | `kitten_ref/reference.py` |
| Metrics and acceptance tiers | `kitten_ref/metrics.py` |
| Synthesis goldens (11 cases x 4 families) | `goldens/<family>/<case>.npz`, `goldens/<family>/manifest.json` |
| Front-end goldens (40 lines x 2 phonemizers) | `goldens/frontend_v1.jsonl` (pico, nano), `goldens/frontend_v2.jsonl` (mini) |
| Grader | `scripts/compare.py` |
| ONNX Runtime baseline | `scripts/bench_ort.py`, results in `baselines/` |
| Harness self-tests | `tests/test_harness.py` |

## Setup

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -r requirements.txt
.venv/bin/python scripts/fetch_models.py          # ~950 MB, English files only
.venv/bin/python scripts/make_goldens.py          # ~470 MB, about 2 minutes on an M5
.venv/bin/python -m pytest -q tests               # 14 tests, under 10 s
```

## What a port must produce

For each golden case, the port writes `<case>.npz` holding, for each text chunk `i`:

- `c<i>.durations` (int64 [T]) and `c<i>.wav` (float32 [600·frames]). Both are required.
- Optionally, any stage tensor from the table below, under the same name and layout. Every stage that is present gets checked. Emitting stages is how you localise a bug while building the engine.

The inputs come from the golden itself: `c<i>.tokens`, `c<i>.style` and the case's `speed` in `manifest.json`.
This keeps the network test separate from the front-end test.

| Stage | Shape | What it is |
|---|---|---|
| `t_en` | [1,H,T] | text_encoder (CNN + BiLSTM) |
| `bert` | [1,T,Hb] | ALBERT last hidden state |
| `d_en` | [1,H,T] | bert_encoder, transposed |
| `d` | [1,T,H+128] | DurationEncoder output (style concatenated) |
| `dur_lstm`, `dur_logits` | [1,T,H], [1,T,50] | duration LSTM, duration_proj |
| `dur_raw` | [T] | Σ sigmoid(logits) / speed, before rounding |
| `durations` | [T] | max(1, round(dur_raw)) |
| `en`, `asr` | [1,·,F] | frame-aligned features (F = Σ durations) |
| `shared_lstm`, `F0`, `N` | [1,F,H], [1,2F], [1,2F] | prosody LSTM, pitch (Hz), energy |
| `dec_encode`, `dec_decode` | [1,C,F], [1,C,2F] | decoder encode block, last decode block |
| `har_source` | [1,S,1] | harmonic source after tanh(Linear(9→1)) |
| `har` | [1,22,S/5+1] | STFT of har_source: 11 magnitudes, then 11 phases |
| `gen_up0`, `gen_up1`, `conv_post` | | generator stage outputs and conv_post |
| `wav` | [S] | raw waveform, S = 600·F |

The full-dump cases (`hello`, `names`, `numbers`) carry every stage. The other cases carry the I/O set.

Grade with:

```bash
.venv/bin/python scripts/compare.py synth --golden goldens/nano --candidate <port_out>/nano --tier exact
.venv/bin/python scripts/compare.py frontend --golden goldens/frontend_v1.jsonl --candidate <port_out>/frontend_v1.jsonl
```

`scripts/emulate_candidate.py` writes candidate directories from the reference. It is a working example of the file format.

### Noise: the test-mode contract

The decoder draws three random tensors, always in this order, and the goldens store each one:

| Key | Distribution | Shape | Use |
|---|---|---|---|
| `noise.rand_ini` | U[0,1) | [1,9] | initial phase per harmonic; column 0 is zeroed after the draw |
| `noise.sine` | N(0,1) | [1,S,9] | additive noise on the harmonics |
| `noise.source` | N(0,1) | [1,S,1] | noise branch of the source module: **computed upstream but never used** |

The port needs a test mode that takes these tensors in place of its own RNG. In production it can use any fast generator (counter-based Philox or xoshiro, Ziggurat), and it can skip `noise.source` entirely.

Why this matters: upstream draws with `randn_like` on the global generator, and that stream differs from `randn(generator=…)`. Only an injected tape gives a port sample-level comparability. `tests/test_harness.py::test_reference_is_upstream_decoder` proves the instrumented reference equals the unmodified upstream decoder bit for bit when both get the same tape.

## Acceptance tiers

**`exact`** is for an fp32 engine fed the golden noise. A suite passes only if every chunk passes. A chunk passes when all of these hold:

- the port echoes `tokens`, and they and the durations are identical
- each stage tensor is within its relative-L2 limit
- waveform SNR is at least 25 dB
- duration-aligned log-mel correlation is at least 0.9995

**`reduced`** is for fp16, quantized or own-noise engines. A chunk passes when:

- every token's duration is within ±1 frame
- total frames are within max(2, 2%)
- duration-aligned log-mel correlation is at least 0.99

Both tiers also require `durations`, `wav` and `tokens` to be 1-D (tokens when present), and `len(wav)` to equal 600 × Σ durations.
A batched `[1,S]` output or a waveform with a trailing tail fails cleanly. One malformed file fails its own
chunk and does not stop the run.

### Calibration

All on an Apple M5, 12 chunks per family:

| Candidate | Log-mel corr. (min–max) | Durations identical | exact | reduced |
|---|---|---|---|---|
| fp32, different noise seed (noise floor) | 0.9986–0.9999 | 100% | n/a | pass |
| fp32, weights jittered ~4 ULP (= a different engine's rounding) | ≥ 0.99998 | 100% | **36/36** | pass |
| Official int8 ONNX | 0.9943–0.9997 | 95–100% | fail | **36/36** |
| Official int4 ONNX | 0.9837–0.9990 | 88–100% | fail | 33/36 |
| fp16 storage in decoder, fp32 duration path, fp32 sine/STFT | pico 0.9918+, nano 0.9991+, mini 0.9993+ | 100% | fail (6/36 chunks pass; the suite fails) | **36/36** |
| fp16 everywhere | 0.9914+ | 97–100% (±1 flips) | fail | 36/36 |
| Wrong voice | 0.82–0.98 | 39–67% | fail | fail |

So `reduced` asks a port to be at least as faithful to fp32 as KittenML's own shipped int8 build.

### Findings from building the harness

1. **Duration-aligned comparison is mandatory.**
   - A ±1-frame duration change shifts every later sample by 25 ms.
   - Plain frame-by-frame log-mel then scores 0.62–0.86 for audio that is actually fine.
   - The grader warps the candidate per token using both duration vectors. A pure 25 ms shift then scores 0.9998.
2. **Two decoder stages are numerically ill-conditioned by design, even in fp32.**
   - `har_source` accumulates phase with a cumsum over every sample, so F0 differences of 1e-6 become phase drift. ULP-level jitter gives up to 3.5e-3 relative error there.
   - `har`'s phase half is `atan2` of near-zero bins, which gives up to 0.16 relative error, so the grader compares `har` as a complex spectrum (3e-3).
   - Everything after these stages inherits the drift, so even a correct fp32 engine lands at 33–69 dB waveform SNR. This is why the SNR floor is 25 dB and not 40.
   - Everything before them (text encoder → F0/N) agrees to about 1e-6.
3. **fp16 storage in the vocoder is nearly free for nano and mini.**
   - It scores 0.9991+ log-mel, within the noise floor and closer to fp32 than the official int8 build.
   - Pico is more sensitive (0.992), just under int8.
   - This supports the Phase 3 plan: fp16 generator, fp32 accumulation, fp32 sine/phase, fp32 duration path.
4. **The duration path must stay fp32.** fp16 everywhere flips durations by ±1 on up to 2.7% of tokens (nano) and 0.5% (mini); pico was unaffected on these cases.
5. **int4 is not faster under ONNX Runtime.** It is slightly slower than int8 at every size, so on CPU it only saves disk space.

## Baseline: ONNX Runtime 1.32, Apple M5 (`baselines/apple-m5.json`)

| Model | 1 thread RTF | 4 threads RTF | First call, "hello" (1 thr) |
|---|---|---|---|
| pico int8 | 0.032 (31× realtime) | 0.018 (55×) | 55 ms |
| nano int8 | 0.062 (16×) | 0.032 (31×) | 126 ms |
| mini int8 | 0.508 (2.0×) | 0.199 (5.0×) | 742 ms |
| pico / nano / mini int4 | 0.035 / 0.065 / 0.534 | 0.018 / 0.034 / 0.225 | |

RTF is synthesis time ÷ audio duration, from the median of 3 warm runs over all 11 cases. Short utterances
have the worst RTF: `one_word` reaches 0.093 on nano with 1 thread, because fixed per-call overhead dominates.
`bench_ort.py` needs only `numpy` and `onnxruntime`, so the same baseline can be measured on a Pi 5, an Android phone (Termux) or an x86 laptop:

```bash
pip install numpy onnxruntime && python scripts/bench_ort.py --out baselines/$(hostname).json
```

## Not done in Phase 0

- **Baselines on target hardware.** Only the M5 is measured. Pi 5, a mid-range Android phone and an x86 laptop need someone to run `bench_ort.py` on them.
- **Extracting KittenML's QAT int8/int4 scales from the ONNX graphs.** Deferred:
  - the fp16-decoder result above makes fp16, not int8, the first reduced-precision target;
  - int8 kernels belong to Phase 4.
- **A native front-end port.** Its goldens exist (`frontend_v*.jsonl`), but the corpus is 40 lines.
  - It should grow before misaki is reimplemented: misaki's rules are context-sensitive (spaCy POS tags), so expect a long tail.
  - Upstream's normaliser has quirks a port must copy, not fix. For example, "€3.50" becomes "euros three point five zero".
- **Non-English languages.** They need espeak-ng (GPL-3.0), so they are out of scope here.
