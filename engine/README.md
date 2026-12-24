# C++ reference engine

The C++17 version of the library in [`rust/`](../rust/README.md), which was ported from it. It reads the same nano and
pico files and gives the same results, but lacks the newer parts of the C API: the `kt_tts_*` functions, the
accelerators, `kt_frontend_set_model`, `kt_last_error_kind` and mixes of voices. New work goes into the Rust library, and both are
checked against the original Python models. This directory stays because the C header, model converters, measurements
and comparison tests here serve both. The [project README](../README.md) introduces the models.

It runs the KittenTTS 2 **nano** and **pico** English models (`istftnet_mini_2` decoder) with a fixed forward pass and
its own NEON kernels, in fp32 unless a [faster mode](#half-precision-vocoder) is chosen. The English text front end
(text → phonemes → tokens) is a port of the Python package's.

Both models pass the `exact` tier of the [grader](../phase0/README.md#acceptance-tiers), 12 of 12 chunks each, on the
Mac and on a Snapdragon 8 Elite phone. Durations are identical on every token, and the audio is 37–73 dB SNR against
the PyTorch reference.

Where a table below names a file in `baselines/`, that has its raw data. The accuracy results and the tables below
for GPUs were not archived; the tools listed here repeat them.

## Layout

| Path | What |
|---|---|
| `include/kitten_tts.h` | Public C API (model, context, synthesize, voices, post-processing) |
| `src/kitten_tts_test.h` | Hooks for the golden tests; not part of the public API |
| `src/model.cpp` | The forward pass, one function per upstream module |
| `src/kernels.cpp`, `src/vmath.h` | conv1d micro-kernel, norms, BiLSTM, GELU/softmax, NEON sin/exp/tanh |
| `src/common.*`, `src/threadpool.*`, `src/weights.*` | Activations with halos, scratch allocator, thread pool, mmapped weights |
| `tools/convert_weights.py` | PyTorch checkpoint → `models/<family>.ktw` + `<family>_en.ktv` voices |
| `tools/run_engine.py` | ctypes driver: golden candidates for `compare.py`; `.ktin`/`.ktout` bundles for the phone |
| `tools/ort_cli.cpp` | The same benchmark on ONNX Runtime |
| `gpu/` | Vulkan compute trial of the vocoder convolutions |
| `licenses/`, `THIRD_PARTY_NOTICES.md` | Notices to ship with an app |
| `tools/kt_cli.cpp` | Benchmark / batch CLI (runs on Android via adb) |
| `tests/test_kernels.cpp`, `tests/test_engine.py` | Kernel unit tests + benchmark; engine-level tests against the goldens |
| `baselines/` | Phone measurements: JSON lines, and the output of `kitten-bench` for Kokoro (text) |
| `src/fe/` | English text front end: normaliser, spaCy tokenizer + tagger, misaki, CMUdict + BART fallback, regex engine, num2words, Unicode |
| `tools/convert_frontend.py`, `tools/gen_unicode.py` | Front-end data → `models/en_frontend.ktf`; Unicode tables from Python itself |
| `tools/kt_say.cpp` | Text → WAV with only the C API (front end + engine) |
| `tools/make_fe_corpus.py`, `tools/make_fe_goldens.py`, `tests/fe/`, `tests/test_fe.py` | Front-end corpus, Python goldens, probes and comparisons |

## Build, convert, test

```bash
# from the project root; Python steps use phase0's venv
cmake -S engine -B engine/build/mac -G Ninja && cmake --build engine/build/mac
cd phase0
.venv/bin/python ../engine/tools/convert_weights.py nano pico
../engine/build/mac/kt_tests                                   # kernel tests (+ `bench 1` for GMAC/s)
.venv/bin/python -m pytest -q ../engine/tests/test_engine.py   # exact tier, threads, errors, post-processing, voices
# text front end: data file, corpus, Python goldens, then compare (about 2 minutes)
.venv/bin/python ../engine/tools/convert_frontend.py --model-dir models/nano --out ../engine/models/en_frontend.ktf
.venv/bin/python ../engine/tools/make_fe_corpus.py --out ../engine/tests/fe/corpus.jsonl
.venv/bin/python ../engine/tools/make_fe_goldens.py
.venv/bin/python -m pytest -q ../engine/tests/test_fe.py
# text to speech
../engine/build/mac/kt_say ../engine/models/nano.ktw ../engine/models/nano_en.ktv ../engine/models/en_frontend.ktf \
  "Hello there." out.wav
```

Android (NDK r29, arm64-v8a, API 26+):

```bash
NDK=~/Library/Android/sdk/ndk/29.0.14206865
cmake -S engine -B engine/build/android-arm64 -G Ninja -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 && cmake --build engine/build/android-arm64
# run on a phone: bundle golden inputs, push, run, pull the audio back and grade it
cd phase0
.venv/bin/python ../engine/tools/run_engine.py make-inputs --family nano --out ../engine/out/nano.ktin
adb push ../engine/build/android-arm64/kt_cli ../engine/models/nano.ktw ../engine/out/nano.ktin /data/local/tmp/kitten/
adb shell "cd /data/local/tmp/kitten && ./kt_cli nano.ktw nano.ktin --threads 2 --pin 6,7 --out out.ktout"
adb pull /data/local/tmp/kitten/out.ktout ../engine/out/
.venv/bin/python ../engine/tools/run_engine.py read-outputs --family nano --ktin ../engine/out/nano.ktin \
  --ktout ../engine/out/out.ktout --out ../engine/out/nano_phone
.venv/bin/python scripts/compare.py synth --golden goldens/nano --candidate ../engine/out/nano_phone --tier exact
```

`KT_PROFILE=1` prints a per-stage profile in `kt_cli`. `KT_KERNEL=lane|dup` forces a micro-kernel variant.

The stripped Android library is 1.42 MB with libc++ linked statically and kept private: only the 32 `kt_*` functions
are exported. The weights are mmapped, so loading them takes a few milliseconds at most.

## Results

These are the C++ engine's figures. The current ones, of the Rust library, are in
[Speed and accuracy](../docs/results.md), with raw runs in `baselines/snapdragon-8-elite-current.jsonl` and
`baselines/iphone-14-pro.jsonl`.

RTF = compute time ÷ audio duration; lower is better. All runs use the 11 golden cases (12 chunks; 71.7 s of audio
for nano, 68.0 s for pico), take the median of the timed runs, and use the engine's own noise. The phone runs are from
2026-12-22.

**Phone: OnePlus, Snapdragon 8 Elite (8 Oryon cores)**

| Model | 1 thread (prime core) | 2 threads (both prime cores) | 4 threads | 8 threads | Peak RSS (longest chunk) |
|---|---|---|---|---|---|
| nano | 0.127 | **0.066** | 0.053 | 0.038 | 194 MB |
| pico | 0.091 | **0.048** | — | 0.022 | 121 MB |

- The phone caps the prime cores at **2.44 GHz** under sustained load (`scaling_max_freq`), against 4.32 GHz
  peak, and dropped the cap to 1.69 GHz after a long benchmarking session (2 threads then measured 0.091). The
  table was measured at the 2.44 GHz cap. Absolute phone numbers move with the phone's temperature; compare
  builds back to back (an A/B of the ARMv8.0 and ARMv8.2 builds under the same cap gave identical times).
- A short sentence ("hello", 1.4 s of audio) takes 56 ms on the two prime cores (nano).
- Peak RSS counts the 65 MB of mmapped weights. `baselines/*.jsonl` were recorded before the scratch allocator
  started releasing unused blocks, so they show 234 MB (nano) where the current build peaks at 194 MB. Peak scratch
  is 72 MB for a 17.8 s chunk and scales with chunk length.
- The pico runs did not record the clock cap. pico was faster in a later session (0.058 and 0.030 on 1 and 2 threads,
  see [nano or pico](#6-nano-or-pico-by-device)), so the phone was probably throttled more here.

**Against ONNX Runtime on the same phone** (nano; ORT 1.32.0 Android with KittenML's int8 model, which
computes in fp32). The two ran alternately, two rounds each, under the same `taskset` pinning, with the
prime-core cap steady at 3.51 GHz throughout. Raw runs are in `baselines/snapdragon-8-elite-ort-vs-engine.jsonl`.

| Threads | ORT RTF | Engine RTF | Speed-up | "hello" (1.4 s audio): ORT → engine | Peak RSS: ORT → engine |
|---|---|---|---|---|---|
| 1 (cpu7) | 0.152 | **0.127** | 1.20× | 305 → 114 ms | 357 → 188 MB |
| 2 (cpu6-7) | 0.091 | **0.065** | 1.40× | 226 → 61 ms | 358 → 189 MB |
| 8 | 0.079 | **0.037** | 2.16× | 217–275 → 43–47 ms | 358 → 189 MB |

- ORT's audio from the phone passes the `reduced` tier, 12/12. Its int8 weights shift a few durations by
  ±1 frame, as Phase 0 measured on the Mac. The engine's passes `exact`.
- Short sentences gain most (2.7× on 1 thread, 3.7× on 2 and about 5× on 8). ORT pays a fixed
  per-call cost (dequantising weights, graph dispatch) that the engine does not have.
- ORT barely scales past 2 threads on this phone (0.091 → 0.079); the engine goes from 0.065 to 0.037.
- `tools/ort_cli.cpp` is the ORT harness. It reads the same `.ktin` bundles and writes the same `.ktout`.
  ORT comes from `third_party_dl/ort-android-1.32.0/`: Maven Central `onnxruntime-android-1.32.0.aar`,
  SHA-1 `e66a7eab2d1ce3118eb0cfb75ef190c2f4a83024`, checked against Maven's published checksum.
  Build it with `aarch64-linux-android26-clang++ -O2 -std=c++17 -static-libstdc++ -I<aar>/headers
  tools/ort_cli.cpp -L<aar>/jni/arm64-v8a -lonnxruntime`, and run it on the phone with `LD_LIBRARY_PATH=.`.

**Mac: Apple M5, same suite.** ONNX Runtime's figures are from `phase0/baselines/apple-m5.json`.

| | 1 thread | 4 threads |
|---|---|---|
| This engine, nano, Accelerate (the default on Apple) | **0.0194** | not recorded |
| This engine, nano, NEON kernels only | 0.0655 | 0.0200 |
| ONNX Runtime 1.32, nano int8 (computed in fp32) | 0.0617 | 0.0320 |

On NEON alone, one thread is slightly slower than ONNX Runtime, which runs ALBERT's GEMMs on the M5's SME matrix unit
(565–656 GMAC/s) against NEON's 60 or so. The engine now reaches that unit [through Accelerate](#3-matrix-units).
The Snapdragon 8 Elite's cores have no such path in either runtime.

**Where the time goes** (nano, phone, 1 thread): ALBERT 34%, generator stage 1 (48 ch, 4,800 frames/s)
31%, generator stage 0 15%, harmonic source + STFT 4%, everything else under 3% each. The conv micro-kernel
runs at 52–63 GMAC/s on an unthrottled Oryon core, close to the 61 GMAC/s measured FMA peak.

## Design notes

- **One kernel for everything.** All activations are channel-major `[C, T]` with zero halos (64 floats) on
  both sides of each row. Every Conv1d, Linear and LSTM input projection is a direct conv with an 8×12
  (channels × time) NEON micro-kernel. A Linear is a K=1 conv. Weights are pre-packed `[Cout/8][K][Cin][8]`
  by the converter, so there is no im2col and no repacking at run time.
- **Two micro-kernel variants, picked per CPU.** The engine times both once (about 1 ms) on first use:
  - by-element FMLA wins on Apple cores;
  - `ld1r` broadcast + vector FMLA wins on Qualcomm Oryon, where by-element FMLA runs at about half rate
    (33 vs 61 GMAC/s, measured).
- **Row strides are an odd number of cache lines.** A 48,000-sample row is exactly 47 pages, which made all
  48 input rows thrash a few L1 sets. The odd stride took the phone's k=11 conv from 28 to 40 GMAC/s before
  the FMLA change.
- **Rewrites that keep the math exact:**
  - The ConvTranspose upsamplers run as `stride` polyphase K=2 convs.
  - The stride-6 `noise_convs[0]` runs as a K=2 conv over a 6-phase view of its input.
  - Weight norm is baked in at conversion.
  - ALBERT's Q/K/V are fused into one projection.
  - Each LSTM's two directions share one input projection.
- **Numerics that follow PyTorch on purpose** (they matter for the exact tier):
  - the harmonic phase cumsum accumulates in double, as torch's CPU cumsum does;
  - `%` is `fmod`-based;
  - the predictor divides by √2 and the decoder multiplies by `rsqrt(2)`;
  - STFT phase on real bins uses +0 for the imaginary part;
  - `rand_ini` is not drawn at all, because the downsampling discards it (verified in Phase 0's reference).
- **Vector maths only where tolerances allow.** Cephes-style NEON sin/exp/tanh (about 1e-7 absolute) are used
  in Snake, GELU and softmax. libm stays in the harmonic source (phases reach about 1e5 rad), the LSTMs and the
  duration head.
- **Threads** split each conv over (channel group × time span) tiles. Output is bit-identical for any thread
  count (tested). The LSTMs are sequential and run their two directions in parallel.
- **Memory.** A scratch allocator reuses blocks. After each call it releases the blocks that call did not
  use. The iSTFT builds its frames per output block, so it holds no whole-utterance frame buffer. One call
  is capped at `KT_MAX_FRAMES` = 3,000 frames (75 s of audio, about 300 MB of scratch at the limit for nano).
  Callers should chunk by sentence, as the Python package already does; typical chunks are 2–25 s.

## Half-precision vocoder

`kt_ctx_set_precision(ctx, KT_PRECISION_FP16_VOCODER)` (or `KT_PRECISION=fp16`) runs the generator's residual-block
convolutions in fp16. Those are the `resblocks` and `noise_res` convs, about 55% of single-thread time.
- **What changes:** conv inputs (written as halves by the Snake activation) and weights (fp16 copies made at
  load, about 1.9 MB) are fp16, and the multiplies are 8-lane fp16 FMLA. fp16 partial sums are flushed into
  fp32 every 16 input channels; FPCR.FZ16 flushes fp16 subnormals.
- **What stays fp32:** conv outputs, AdaIN statistics, the residual stream, and everything before the vocoder.
  Durations are therefore untouched.
- **Where it runs:** `src/kernels_fp16.cpp` is the only file compiled for ARMv8.2+fp16, and it runs only when the
  CPU reports FEAT_FP16 (`HWCAP_ASIMDHP`; all Apple arm64). On ARMv8.0 phones, fp32 is
  used instead; `kt_ctx_set_precision` returns the mode in effect.

| | nano | pico |
|---|---|---|
| `reduced` tier | 12/12 | 12/12 |
| log-mel correlation vs PyTorch | 0.9999–1.0000 | 0.9991–0.9997 |
| durations | identical | identical |
| waveform SNR | 37–53 dB | 37–47 dB |

nano even clears the `exact` tier's waveform thresholds. pico narrowly misses its 0.9995 log-mel floor, because
rounding inputs and weights to fp16 costs more at pico's smaller channel counts; flushing more often does not
recover it.

**Speed.**
- The fp16 conv kernel runs at 82–84 GMAC/s on the phone and 81–90 on the M5, against 47–63 for fp32
  (1.33–1.44×).
- End to end this is about 10% faster: Mac 1 thread 0.0649 → 0.0580; phone 2 threads 1.07–1.20× faster in
  three interleaved rounds (`baselines/snapdragon-8-elite-fp16-vs-fp32.jsonl`). That run was capped at
  1.21 GHz; a fourth round was disturbed by throttling and is discarded.
- The vocoder convs are only half the time, and ALBERT (35%) stays fp32.

**Tried and dropped: fp16 ALBERT.** It changed durations on 1–2 of 12 chunks (still passing `reduced`) and
gave **no** speed-up on the M5 (0.0645 vs 0.0649). Short sequences waste most of the 24-wide fp16 tile, and the
extra conversion and flush passes eat the rest.

**The engine's own noise** now draws from a fixed 65,536-entry N(0,1) table instead of a Box–Muller transform
per sample. That halves the source stage when no test tape is given (Mac: 217 → 103 ms over the suite); it still
passes the `reduced` tier.

## Later speed work

| # | Item | Result |
|---|---|---|
| 1 | **int8 ALBERT (I8MM), `KT_PRECISION_FAST`** | Kept. Kernel 2.8× fp32 on the M5 (183–186 GMAC/s); end to end 1.40× (Mac, 1 thread) and 1.43–1.53× (phone, 2 threads, same clock cap; without the first of three rounds, which gave 0.97×). |
| 2 | **Overlap sentences**, `kt_synthesize_batch` | Kept, used automatically at 6+ threads. 1.78× on the phone at 8 threads; slower at 2–4 threads, where it is not used. |
| 3 | **Matrix units (Apple)** | Kept. Every conv / linear layer and the attention go through Accelerate on Apple. Mac 1 thread 0.0641 → **0.0194**, 3× faster than ORT; still exact. |
| 4 | **Small vocoder wins** | No measurable phone gain (0.0641 → 0.0644 fp32, 0.0473 → 0.0469 fast, alternating runs at a steady 2.65 GHz). Kept because tested and slightly more accurate. |
| 5 | **GPU vocoder (Adreno, Vulkan)** | Stopped at the feasibility gate, then taken up again with better shaders. Now the `vulkan` feature of the Rust library, about 2× on the phone. Spikes in `gpu/`. |
| 6 | **pico for low-end phones** | Measured; `FAST` degrades gracefully. |

### 1. int8 ALBERT

- **Scheme:** weights int8 per output channel; activations int8 per token per group of 64 input channels (one
  scale per token was not enough: ALBERT has outlier channels). SMMLA 8×8 tiles; int32 sums per group, rescaled
  into fp32. The kernel lives in `src/kernels_i8.cpp`, built for ARMv8.6+i8mm and dispatched at run time.
- **Quality:** passes the `reduced` tier 12/12 for nano and pico, on the Mac and from the phone. Worst log-mel
  0.9953 (nano) and 0.9943 (pico); KittenML's own int8 release scores 0.9961 and 0.9943. Durations change by
  ±1 frame on some tokens in 5/12 nano chunks, as with that release.
- **Simulation first:** Phase 0's emulator was extended with `--mode albert_int8` (env `KT_EMU_GROUP`,
  `KT_EMU_WGROUP`, `KT_EMU_SKIP`) to check this before writing the kernel.

### 2. Overlapping sentences

- `kt_synthesize_batch` runs chunk i+1's front half (text, ALBERT, prosody) while chunk i's vocoder runs, on
  separate thread pools, and hands each chunk's audio to a callback as soon as it is ready.
- The output is bit-identical to calling `kt_synthesize` chunk by chunk (tested).
- Splitting cores only pays where one pool scales poorly. Measured:
  - 8 threads: 1.78× on the phone (two core clusters);
  - 2–4 threads: 0.7–0.8× on the phone and Mac;
  - 10 threads on the Mac: 1.25×, but only matching the best 8-thread run.
- So it runs automatically at 6+ threads; `KT_PIPELINE=0|1` overrides.

### 3. Matrix units

- On Apple, each conv is computed as per-tap `cblas_sgemm` over the shifted rows of the input, with no im2col.
  Attention's QKᵀ and PVᵀ also go through it.
- Accelerate measured 575–840 GMAC/s on ALBERT's projections and 190–630 on the vocoder convs, against about
  63 for NEON.
- **Builds:** the iOS library builds (259 KB; minimum iOS 16.4 for this CBLAS interface).
- **Precision modes:** every mode runs as fp32 on Apple, because fp32 on the matrix unit is both faster and exact.
- **Android SME2** (Arm C1 cores, e.g. Dimensity 9500) would need KleidiAI's SME kernels; there is no such device
  here to test on.

### 4. Small vocoder wins

- The harmonic source's `sin` is now a vectorised double-precision version, correctly rounded in 1.6M/1.6M tests.
- AdaIN statistics are accumulated in the conv epilogue.
- The upsamplers run in fp16 in the fp16 and fast modes. `conv_post` stays fp32: fp16 there feeds `exp()`
  and dropped pico to log-mel 0.988, below the `reduced` tier.

### 5. GPU vocoder

- On the Adreno 830, the dominant 48-channel k=11 conv reached 79–110 GMAC/s in fp32 (naive shader) and 95–165 in
  fp16 (shared-memory tiling, but fp16 accumulation with 3e-3 error).
- That is roughly two CPU cores. Beating the CPU would need LiteRT-class tuning (about 300 GMAC/s effective) plus
  GPU versions of AdaIN, Snake, the upsamplers and the source; that is days of work for at most about 2×, with
  unmeasured battery benefit.
- Pipeline compile is 40–80 ms per shader.

Better shaders changed that. The Rust library's `vulkan` feature now runs the whole vocoder core, all but the excitation
source and the Fourier transforms, on the GPU. Measured on 2026-12-23 on a Snapdragon 8 Elite phone (Adreno 830),
`Fastest` mode, 2 threads on the prime cores, which the phone held to 1.69 GHz, plugged in, from the adb shell. The same
12 texts each time, about 70 s of audio. Real-time factors, lower is faster:

| | CPU | GPU | GPU, `kt_synthesize_batch` |
|---|---|---|---|
| nano | 0.0605–0.0647 | 0.0304–0.0305 | 0.0270 |
| pico | 0.0316–0.0323 | 0.0164–0.0166 | 0.0151 |
| nano, one word | 67–68 ms | 32 ms | |
| pico, one word | 36–38 ms | 19–20 ms | |

- **Quality:** on the phone, against PyTorch, in standard mode, nano passes the `exact` tier 12 of 12. Pico passes the
  `reduced` tier 12 of 12 and the `exact` tier 4 of 12: its log-mel correlation is at the floor of 0.9995. In fast mode
  both pass the `reduced` tier 12 of 12.
- **Cost:** 0.25–0.29 s to prepare, 0.17 MB of library, 5 MB more resident memory at the peak for nano and 29 MB for
  pico.
- **The main convolution** reaches 550–680 GMAC/s. It reads inputs and weights as RGBA16F texel buffers, sums over the
  taps in fp16 and over the channels in fp32, and computes four time steps per invocation, 64 apart, so that
  neighbouring invocations read the same cache lines. Weights in uniform buffers, eight steps, unrolling, and two or
  three output groups at once were no better or worse.
- **The decoder** joined the vocoder on the GPU on 2026-12-24; the figures here are from before that. On an M5 through
  MoltenVK it takes 39 ms there instead of 375 for 31 s of Kokoro's speech, and its weights take 62 MB more GPU memory
  for mini and Kokoro.
- **Batches:** all CPU threads work out the next chunk's prosody while the GPU renders. Splitting the threads was
  slower.
- **Not measured:** battery use, use inside an app, and any other phone or GPU. OpenCL ran the same
  convolution at the same speed as Vulkan.

**ALBERT on the GPU.** With `Fastest`, ALBERT runs there too, for texts from 100 tokens. The same 12 texts, before and
after in turns, on the same phone later on 2026-12-23. "Cool" runs began at the full 3.5 GHz and mostly ended at 2.4:

| | GPU vocoder | With ALBERT | Batch, GPU vocoder | Batch, with ALBERT |
|---|---|---|---|---|
| nano, 2 threads, cool | 0.0226–0.0228 | 0.0185–0.0186 | 0.0192–0.0194 | 0.0147 |
| pico, 2 threads, cool | 0.0124–0.0127 | 0.0116–0.0123 | 0.0108 | 0.0086–0.0089 |
| nano, 2 threads, 1.69 GHz | 0.0308–0.0310 | 0.0245–0.0247 | 0.0272–0.0273 | 0.0199 |
| pico, 2 threads, 1.69 GHz | 0.0169–0.0170 | 0.0141–0.0142 | 0.0150–0.0151 | 0.0121–0.0122 |
| nano, 8 threads, 1.69 GHz | 0.0202–0.0205 | 0.0183–0.0185 | 0.0171 | 0.0138–0.0140 |
| pico, 8 threads, 1.69 GHz | 0.0129–0.0132 | 0.0111–0.0113 | 0.0098–0.0102 | 0.0081–0.0084 |

- **Why 100 tokens:** the GPU goes to sleep between single texts and needs 10–15 ms to wake. On the cool phone, whole
  texts took this long with ALBERT on the CPU and on the GPU (medians of 4, in ms):

  | Tokens | 9 | 51 | 67 | 105 | 197 | 333 |
  |---|---|---|---|---|---|---|
  | nano | 25 / 42 | 73 / 85 | 92 / 108 | 138 / 124 | 246 / 187 | 412 / 290 |
  | pico | 20 / 28 | 34 / 36 | 51 / 55 | 78 / 76 | 121 / 107 | 212 / 182 |

  In batches, where the GPU is awake, or on a throttled CPU, shorter texts would gain too. But only the length decides,
  so that a text always sounds the same.
- **Batches:** the next chunk's ALBERT runs on the GPU while the CPU prepares the current chunk's vocoder inputs.
- **Quality:** both models pass the `reduced` tier 12 of 12 from the phone. The worst log-mel correlation is 0.9952 for
  nano, as before, and 0.9963 for pico, up from 0.9943. 2 of 12 nano chunks have a token whose length differs from
  PyTorch's, instead of 4. Token by token, on a Mac, ALBERT's median error against fp32 is 0.3% for nano (int8: 4.8%)
  and 0.08% for pico (1.0%).
- **Cost:** 0.43–0.52 s instead of 0.28 to prepare nano and 0.28–0.34 instead of 0.19 for pico (4 threads), and 2–8 MB
  more resident memory at the peak. The library grows by another 0.07 MB, to 1.59 MB stripped.

**On Macs, through Metal.** The `metal` feature runs the decoder and the vocoder on a Mac's GPU, and with `Fastest`
ALBERT too. Measured on 2026-12-24 on an M5 with macOS 27.0.1, the 12 texts above, 2 threads, times real time. Raw runs
are in `baselines/mac_m5_metal_2026-12-24.txt`:

| | CPU | GPU | GPU, `kt_synthesize_batch` |
|---|---|---|---|
| nano | 73× | 127× | 154× |
| nano, `Fastest` | 73× | 208× | 256× |
| pico | 149× | 250× | 303× |
| pico, `Fastest` | 149× | 333× | 385× |
| mini | 14× | 62× | 81× |
| mini, `Fastest` | 14× | 79× | 98× |
| Kokoro | 14× | 67× | 84× |
| Kokoro, `Fastest` | 14× | 81× | 100× |

- **The decoder** went to the GPU last. Before, mini and Kokoro reached 55× and 58×, and 67× and 69× with `Fastest`.
  Nano and pico gained 4% at most.
- **How:** each convolution is a sum of small matrix products, one per filter tap, from Apple's Metal Performance
  Primitives. Those run on the M5's neural accelerators. Inputs and weights are in half precision, sums in single.
- **Size of a matrix product:** 16 time steps at once are 1.5 times faster than 32 for nano and 1.1 times for pico.
- **Against MLX:** a trial of the vocoder with MLX took 2.6 times as long for nano and 3.8 times for pico, compiled
  again for new lengths of text, and would have added a dependency many times the size of this library.
- **Accuracy:** between the audio from the GPU and from the CPU there are 50 to 62 dB for mini and Kokoro, 51 to 57 for
  pico and 37 to 58 for nano, with the same durations. All four models pass the `exact` tier, 12 of 12. `Fastest`
  changed the duration of one token each for mini and Kokoro, by one frame, among some 1,180. In that mode all chunks
  pass the `reduced` tier, but only 3 of nano's pass the `exact` one, 5 of mini's, 6 of Kokoro's and 11 of pico's.
  Nano's pitch drifts a little, which shifts the waveform. The log-mel correlation is at least 0.9964.
- **ALBERT** takes a third to a quarter of the CPU's time for nano, and half to a quarter for pico. After a pause of 250
  ms it is still faster for a text of 9 tokens, so unlike on the Adreno, there is no shortest length.
- **Memory:** the peak of the working memory for a piece of 17 to 19 s, and of the whole process, in MB. The latter
  includes the GPU's own copy of the weights:

  | | nano | pico | mini | Kokoro |
  |---|---|---|---|---|
  | Working memory, CPU | 66 | 41 | 220 | 228 |
  | Working memory, GPU | 140 | 106 | 398 | 414 |
  | Working memory, GPU, `Fastest` | 154 | 112 | 412 | 427 |
  | Process, CPU | 157 | 81 | 555 | 565 |
  | Process, GPU | 308 | 208 | 952 | 972 |
  | Process, GPU, `Fastest` | 337 | 220 | 981 | 1001 |

- **Not done:** no other Mac has been tried, battery use has not been measured, and Macs without neural accelerators may
  gain less or nothing.

### 6. nano or pico, by device

Phone measurements, RTF at a 2.65 GHz cap:

| | 1 thread fp32 | 1 thread fast | 2 threads fp32 | 2 threads fast |
|---|---|---|---|---|
| nano | 0.124 | 0.089 | 0.064 | 0.047 |
| pico | 0.058 | 0.045 | 0.030 | 0.028 |

- **Flagship Android** (Snapdragon 8 Elite / Gen 3, Dimensity 9300+, which all have I8MM): nano, `FAST`,
  2 threads on the prime cores (≈20× real time). Use 8 threads with `kt_synthesize_batch` for long text.
- **Mid-range** (Cortex-A78/A710 big cores): nano, `FAST`. A710 and later have I8MM; A78 gets the fp16
  vocoder only.
- **Low-end** (Cortex-A55/A53 only): pico. On one prime core here pico runs at 0.045–0.058; an A55 is several
  times slower per core, so expect roughly real time to 5× real time on one or two little cores. Not measured:
  no such phone was available.
- **iPhone / Mac:** nano, any mode (runs as fp32 on Accelerate); 1–4 threads.
- `KT_PRECISION_FAST` never fails: without I8MM it drops int8 ALBERT, without FP16 the fp16 vocoder.
  `kt_ctx_get_precision` says what is in effect.

## Text front end (English)

`src/fe/` turns English text into the model's token ids with no Python: the same pipeline as
`kittentts2_tiny.frontend` for nano and pico (phonemizer v1), ported piece by piece.

| Stage | Python | C++ |
|---|---|---|
| Normalise numbers, dates, money, units, abbreviations | `tts_norm.py` | `tts_norm.cpp` |
| Split into tokens | spaCy 3.8 tokenizer, `en_core_web_sm` rules | `spacy.cpp` (`SpacyTokenizer`) |
| Part-of-speech tags (pick "read" /ɹɛd/ vs /ɹid/) | spaCy tok2vec + tagger | `spacy.cpp` (`SpacyTagger`), same weights |
| Dictionary, stress and number rules | misaki 0.9.4 `en.py` | `misaki.cpp` (`Lexicon`, `Misaki`) |
| Unknown words: CMUdict, then a 0.75 M-parameter BART | `english.py` `Fallback` | `misaki.cpp` (`Fallback`), `bart.cpp` |
| Symbol folding, vocab filter, 350-phoneme chunks, token ids | `phonemize_v1.py`, `__init__.py` | `frontend.cpp` |

Supporting pieces, each checked against Python on its own:
- `regex.cpp`: a port of CPython's `re` (parser, compiler and matcher), plus the three `\p{..}` classes
  misaki needs from the `regex` module. 1,722,829 comparisons, 0 mismatches.
- `num2words.cpp`: English number words. num2words is LGPL, so this was written from its outputs only,
  without its code. 309,349 comparisons, 0 mismatches, including every input where Python raises.
- `unicode.cpp`: `str.lower/upper/capitalize/isalpha/...` and NFKC/NFKD, with tables generated from
  Python 3.11's own Unicode 14 data (`tools/gen_unicode.py`). Every code point plus 200,000 random strings: 0
  mismatches.

**Correctness.** The corpus (`tools/make_fe_corpus.py`) has 15,111 texts:
- Python's documentation;
- words, names and phrases from `/usr/share/dict`;
- the Phase 0 texts;
- about 60 hand-written edge cases;
- 6,000 templated lines of numbers, money, dates, times, units, phone numbers and contractions;
- 300 long texts that need chunking;
- long links and codes.

Every text is identical to Python at every stage: normalised text, spaCy tokens, tagger features, tags,
misaki string, phonemes, fallback report, skipped and dropped symbols, chunks and token ids. The Mac, the phone and
an ASan + UBSan build were checked on an earlier corpus of 15,104 texts, 7,276 of which reach the CMUdict/BART
fallback. The Rust library was checked on all 15,111, on both devices.
`tests/test_fe.py` runs all four comparisons (about 2 minutes).

The networks accumulate in float32, as numpy and PyTorch do: 8 partial sums per dot product, several
rows at a time. A near-tie between two tags or two BART symbols could in principle resolve differently than
in numpy, but none does on this corpus. A separate check of the tagger alone found no tag difference among
179,719 tokens whose inputs matched.

**Speed** (300 ordinary sentences, 74 characters on average, half of them with an unknown word):

| Device | Per sentence | Load |
|---|---|---|
| M5 Mac, 1 core | 1.0 ms | 6 ms |
| Snapdragon 8 Elite, 1 prime core (4.32 GHz) | 1.3 ms | 9–22 ms |
| Snapdragon 8 Elite, 1 little core (3.53 GHz) | 3.4 ms | 13–17 ms |

That is under 1% of synthesis time. A 10-second sentence on two prime cores took 3–4 ms in the
front end and 480–500 ms in synthesis (`kt_say`). The first sentence with a new unknown word pays about 0.6 ms
per word for BART on the Mac; later ones hit a memo.

Getting there took three changes:
- a key/value cache for BART decoding (19.8 → 4.5 ms per word);
- float dot products with 8 accumulators instead of scalar double (→ 1.0 ms);
- computing several rows per pass so the dependent add chains overlap (→ 0.6 ms).

At the same 2.65 GHz cap, the phone went from 1.6–1.8 s to 0.59 s for the 300 sentences (2.7×).

**Size.**
- **Library:** the front end accounts for about 830 KB of the stripped Android library, most of it Unicode tables.
- **Data:** `en_frontend.ktf` is 24.7 MB and mmapped. That's the misaki and CMUdict lexicons (14 MB), the
  tagger (6.3 MB) and BART (3 MB).
- **Memory:** peak resident memory of the whole test probe on the phone is 35 MB.

**Input limits.** These are not in the Python, which has the same costs:
- **At most 10,000 code points per call** (about 10 minutes of speech). Longer text returns -1 with a clear
  error; split it by paragraph.
- **Runs of more than 80 characters without whitespace, links and e-mails apart, get a space every 80
  characters.** misaki's search
  over a word written without spaces costs about the cube of its length: "ab-ab-ab…" of 1,200 characters
  took 6 s in both languages, and 6,000 characters didn't finish. No real word comes close to 80
  characters. (Until the Rust front end's review, this cut long links in two before they were recognised.)

The goldens apply the same rule before calling Python.

With these limits, the worst inputs found (10,000 characters of glued "ab-", "x1", digits, emoji, spaces,
dots, or combining marks) take 0.02–1.1 s on the Mac, including process start-up.

**API.** `kt_frontend_load(path)`, `kt_frontend_run(f, utf8)` → number of chunks, then
`kt_frontend_tokens(f, i, &n)` straight into `kt_synthesize`. `kt_frontend_phonemes` and
`kt_frontend_text` are for display. A `kt_frontend` keeps a BART memo and per-call reports: use one per
thread. `tools/kt_say.cpp` is the whole text-to-WAV path in 150 lines.

**Licences of the redistributed data:**
- misaki lexicon: Apache-2.0;
- spaCy and `en_core_web_sm` weights: MIT;
- CMUdict: BSD-2-Clause;
- BART (`PeterReid/graphemes_to_phonemes_en_us`): Apache-2.0.

No GPL or LGPL code is included. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists what each
ported file and each data record derive from, and `licenses/` holds the full texts (PSF, Apache-2.0, MIT,
BSD-2 CMUdict, Unicode v3). Ship both with an app.

**Not covered:**
- Other languages (espeak-ng, GPL).
- mini's phonemizer v2 fold, which changes nothing in English.
- Markdown-style `[text](/phonemes/)` overrides (the Rust library has them for Kokoro), which misaki supports but which can't survive `tts_norm`
  (it removes brackets).

### Front-end review

An independent review read the port against the Python sources. It also ran an ASan/UBSan harness and
about 5,800 adversarial texts through both implementations, and found no memory-safety bug. Every text
where Python returns a result matched, except one. Fixed since:

| Severity | Finding | Fix |
|---|---|---|
| High | Glued text with no spaces takes cubic time: seconds to minutes per call (Python is the same) | The input cap and run breaking above |
| Medium | Memory grows about 1.4 KB per input character: 140 MB at 100 K characters | Bounded by the 10,000-character cap |
| Medium | "$١٢.٥K" (Arabic-Indic digits with a magnitude) differed from Python | Unicode digits mapped before parsing |
| Medium | `strtod` follows the host app's locale ("$1.5K" → 1 under de_DE) | Exact, locale-free parser shared with num2words |
| Low | Malformed data file: modulo by a zero-row table, unchecked value sizes | Checked at load and lookup |
| Low | `TtsNorm` copyable with a raw pointer (double free on copy) | Copying deleted |
| Low | BART memo grows forever in a long-running app | Cleared at 20,000 words |
| Low | `kt_say` crashed on a voices file without voices or on bad options | Errors reported |
| Low | No third-party notices for the ported code and data | `THIRD_PARTY_NOTICES.md`, `licenses/`, file headers |
| Low | `kt_frontend_run` takes a NUL-terminated string; JNI's "modified UTF-8" mangles emoji | Documented in the header |

Two of the review's low items were left as they are:
- **One U+FFFD per invalid byte.** Python's `errors="replace"` gives one per maximal sequence; this only
  affects the `skipped` report.
- **A punctuation-tagged token containing "İ".** Python raises here, and C++ says nothing for that token.

After the fixes:
- the 15,104 goldens match at every stage on the Mac;
- `test_fe.py` passes 4/4 and `test_engine.py` 14/14;
- ASan + UBSan are clean on the corpus and the worst cases.

The C++ front end's phone check (15,104/15,104) dates from before the fixes and was not repeated. The Rust front end,
which has the fixes, matched on the phone on 2026-12-23.

## Review and hardening

An independent review found no critical or high-severity issues; it found 6 medium and 8 low ones, all fixed,
with regression tests in `tests/`:
- bounds checks that could wrap on corrupt `.ktv`/`.ktw` files;
- C API calls that could abort the app instead of failing (`kt_voices_name` out of range, thread start
  failure, unchecked NULLs);
- exported libc++ symbols;
- a frame cap that allowed over 1 GB per call;
- pinning that affected the caller's thread;
- exceptions inside parallel regions;
- unbounded `vsin` for huge arguments;
- stale durations after a failed call.

The engine also runs clean under AddressSanitizer, UBSan and ThreadSanitizer, and matches PyTorch in the
`exact` tier on inputs outside the goldens: 3, 4, 60 and 510 tokens, and speeds 0.5 and 2.0.

`kt_last_error()` is per thread: Kotlin coroutine or JNI callers must read it on the thread that made the
failing call.

## Not done

- **Bounded memory.** The instance norms in the generator need whole-utterance statistics, so making memory
  independent of length takes a two-pass scheme. Today it grows by about 4 MB per second of audio.
- **SME2 kernels** (KleidiAI) for Android phones with Arm C1 cores.
- **Other devices.** The Android build targets baseline ARMv8.0 (no `-march` flags) but has only run on the
  Snapdragon 8 Elite. The Rust library also runs on an iPhone 14 Pro. x86-64 is out of scope.
- **mini** and **Kokoro** (`istftnet` decoder) run in the Rust library only. This C++ engine cannot speak with their
  files: synthesis fails with "missing weight".
