# Bokbok

The Rust library: English text to 24 kHz speech with KittenTTS 2 (pico, nano and mini) and Kokoro-82M, without
dependencies unless you turn on the [GPU](#with-the-gpu). The [project README](../README.md) has the quick start and
supported platforms, and [Using the library in an app](../docs/apps.md) has the ready-made packages for Swift and
Kotlin, an example in C, and the limits. This page is about building the library for a device yourself, its structure
and its tests.

## Build

```bash
cargo build --release
```

This makes a shared library for Android and C (`libbokbok.so` or `.dylib`), a static one for iOS
(`libbokbok.a`), and the tools below. The C header is [`bokbok.h`](../engine/include/bokbok.h).

For Android, add the target with `rustup target add aarch64-linux-android` and point Cargo at the linker in the NDK
(tested with r29 on a Mac):

```bash
NDK=~/Library/Android/sdk/ndk/29.0.14206865
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android26-clang \
  cargo build --release --target aarch64-linux-android
```

The library is 12.0 MB with its debug information and 1.35 MB once stripped, which the NDK's `llvm-strip` does. It
exports only the `bb_*` functions, and its segments are aligned for 16 KB pages.

For iOS, the library needs version 16.4 or later, for Accelerate's current matrix interface. Add the targets with
`rustup target add aarch64-apple-ios aarch64-apple-ios-sim`, and link `libbokbok.a` into the app:

```bash
export IPHONEOS_DEPLOYMENT_TARGET=16.4
cargo build --release --target aarch64-apple-ios      # iPhone
cargo build --release --target aarch64-apple-ios-sim  # simulator on Apple silicon
```

### With the GPU

Add `--features vulkan` to build in the Vulkan backend, 0.24 MB more and the one direct dependency (`ash`), and turn it
on with `BokbokTts::builder().accelerator(Accelerator::Gpu)` or `bb_tts_set_accelerator`. It moves the decoder and the
vocoder's convolutions to the GPU, which makes speech about twice as fast on a Snapdragon 8 Elite. With the precision
`Fastest`, ALBERT, the text model, goes there too, for texts from 100 tokens; shorter ones are sooner done on the CPU.
The library loads Vulkan at run time, so an app with it also starts on phones without.

The CPU does the work wherever the GPU cannot: without Vulkan 1.1, half-precision arithmetic, subgroups or large enough
buffers, if a short self-test at the start gives wrong results, or if the GPU fails in the middle of a text. If it
hangs, the CPU waits for about 10 s and a tenth of the piece's duration before it does that piece itself.
`BokbokTts::accelerator` tells which is in use. Tested on one phone, with an Adreno 830 GPU. Preparing the GPU takes
about 0.25 s, or up to 0.5 s with ALBERT, so open the engine early.

After changing a shader in `src/accel/vulkan/shaders`, run `build.sh` there. It needs `glslc`, which comes with the NDK.

**On a Mac,** add `--features metal` instead, and turn it on the same way. It needs macOS 26. On an M5, the only Mac
tested, it makes nano and pico speak 1.7 times as fast, mini 4.4 and Kokoro 4.7 times. With `Fastest`, ALBERT goes there
too, for texts of any length: that makes it 2.9 times for nano, 2.2 for pico, 5.6 for mini and 5.7 for Kokoro
([figures](../engine/README.md#5-gpu-vocoder)). It adds 0.13 MB, three direct dependencies with Apple's interfaces
(`objc2`, `objc2-foundation` and `objc2-metal`) and no build tools: macOS compiles the kernels, the `.metal` files in
`src/accel/metal`, when the engine opens. Opening takes up to 0.5 s the first time, and from then on 0.03 to 0.06 s for
nano and pico and 0.10 to 0.13 s for mini and Kokoro. The CPU takes over in the same cases as above. The feature changes
nothing on other systems, iOS included. A program that links `libbokbok.a` needs `-framework Metal -framework
Foundation -lobjc`, besides the `-framework Accelerate` that it always needs on a Mac.

## Tools

| Command | What it does |
|---|---|
| `bokbok-say MODEL TEXT OUT.wav` | Speaks a text. `MODEL` is a path like `models/nano`, for `nano.ktw` and the files next to it. Options: `--voice` (a name or a mix like `otis:70+eleanor:30`), `--speed` (0.7 to 4), `--threads`, `--precision fp32\|fp16\|fast`, `--accelerator cpu\|gpu`, `--seed`, and `--words` to list when each word is heard |
| `bokbok-bench MODEL.ktw CASES.ktin` | Times synthesis, by stage with `--profile`. `--accelerator gpu` uses the GPU, `--batch` times overlapped chunks, `--pin` picks the CPUs and `--out` saves the audio for grading |

`engine/tools/run_engine.py make-inputs` writes the `.ktin` files, from the reference outputs.

## Inside

`cargo doc --document-private-items --open` is the guided tour. In short: `fe` turns text into tokens, `model` is
the network with one type per module of the PyTorch original, `kernels` holds the arithmetic, and `Synthesizer`
runs it all.

- **Same results as the original.** The front end must match KittenTTS' Python code exactly, and for Kokoro that
  of its own package, but with KittenTTS' way to say unknown words. The network must match PyTorch closely enough
  that no sound changes length. Where the order of operations decides that, the code follows PyTorch's and says so.
- **Little `unsafe`, in known places:** the convolution kernels, the tensor allocator, the thread pool, the
  vector types, CPU pinning, the memory-mapped files, the Vulkan and Metal calls and the C API. The network and the
  front end are safe code.
- **One binary for every 64-bit phone.** Half-precision and int8 kernels are chosen at run time. Their
  instructions are written as inline assembly, because Rust's intrinsics for them are not stable yet.

The reasoning behind the kernels, and what was tried and dropped, is in
[`engine/README.md`](../engine/README.md#design-notes).

## Test

```bash
cargo test --release
BB_ACCELERATE=0 cargo test --release
```

The second run is for Macs: it tests the kernels that phones use instead of Apple's matrix unit. The tests of synthesis
need pico in `engine/models`, those of word timings take whichever models are there, and those of the front end need
`en_frontend.ktf`. `BB_MODELS` names another folder for them. Without these files such tests pass without testing
anything, unless `BB_REQUIRE_MODELS=1` is set, which asks for all four models.

With `--features vulkan`, the tests also compare the GPU with the CPU. On a Mac this needs the Vulkan loader and
MoltenVK. Two variables help: `BB_REQUIRE_GPU=1` makes a missing GPU or model an error, and
`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` has every Vulkan call checked. With `VK_LAYER_VALIDATE_SYNC=1` and
`VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1`, and only with both, it also finds a missing barrier, which the tests
alone can miss on a Mac. What it finds does not fail a test, but is printed with `-- --nocapture`. For a phone, build
the tests with `cargo test --release --features vulkan --target aarch64-linux-android --no-run`, then push and run them
with `adb`.

With `--features metal`, a Mac needs nothing else. `MTL_DEBUG_LAYER=1` has the Metal calls checked.
`MTL_SHADER_VALIDATION=1` with `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` reports what the small kernels read and write
out of bounds, but the tests still pass then, so read the output. It does not see the matrix products of the
convolutions and the text model. The two tests called `nothing_reaches_past_a_buffer_or_races` work out their bounds
instead. If you change a kernel, change its test too.

The comparisons with Python and PyTorch live in `engine/tests`. They need the reference outputs, which
[`phase0/README.md`](../phase0/README.md#setup) and [`engine/README.md`](../engine/README.md#build-convert-test) explain
how to make. Both need the `probes` feature, which adds hooks to the C API and a few small programs. Never put such a
build into an app. The one of the network runs against the library:

```bash
cargo build --release --features probes
BB_LIB=$PWD/target/release/libbokbok.dylib ../phase0/.venv/bin/python -m pytest -q ../engine/tests/test_engine.py
```

The one of the front end checks every stage on 15,111 texts:

```bash
BB_PROBES=$PWD/target/release ../phase0/.venv/bin/python -m pytest -q ../engine/tests/test_fe.py
```

Last checked on a Snapdragon 8 Elite phone on 2026-12-23: the front end matched on all 15,111 texts, and the speech of
nano and pico passed the `exact` tier in standard mode and the `reduced` tier in fast mode, 12 of 12 each. In standard
mode the audio was 37 to 72 dB SNR against PyTorch. On an iPhone 14 Pro both passed the `exact` tier too. Phones slow
down as they warm up, so compare builds there by CPU cycles (`simpleperf stat`) or in alternating runs. With more
threads than fast cores, count time instead: cycles then include threads waiting for each other.

In the iOS 26.4 simulator, on 2026-12-23, nano and pico passed the `exact` tier, 12 of 12 each, and `cargo test` passed.
To run the tests there, boot a simulator first:

```bash
CARGO_TARGET_AARCH64_APPLE_IOS_SIM_RUNNER="xcrun simctl spawn booted" cargo test --release --target aarch64-apple-ios-sim
```

`tests/data/frontend.txt` holds a few hundred of those texts for `cargo test`; `tools/make_frontend_fixture.py` picks
them.
