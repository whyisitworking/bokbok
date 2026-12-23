# kitten-oxide

The Rust library: English text to 24 kHz speech with KittenTTS 2 (pico, nano and mini) and Kokoro-82M, without dependencies unless you
turn on the [GPU](#with-the-gpu). The
[project README](../README.md) has the quick start and supported platforms, and
[Using the library in an app](../docs/apps.md) has examples in C, Kotlin and Swift, and the limits. This page is about building the library for a device, its structure and its tests.

## Build

```bash
cargo build --release
```

This makes a shared library for Android and C (`libkitten_oxide.so` or `.dylib`), a static one for iOS
(`libkitten_oxide.a`), and the tools below. The C header is [`kitten_tts.h`](../engine/include/kitten_tts.h).

For Android, add the target with `rustup target add aarch64-linux-android` and point Cargo at the linker in the NDK
(tested with r29 on a Mac):

```bash
NDK=~/Library/Android/sdk/ndk/29.0.14206865
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android26-clang \
  cargo build --release --target aarch64-linux-android
```

The library is 12.0 MB with its debug information and 1.35 MB once stripped, which the NDK's `llvm-strip` does. It
exports only the `kt_*` functions, and its segments are aligned for 16 KB pages.

For iOS, the library needs version 16.4 or later, for Accelerate's current matrix interface. Add the targets with
`rustup target add aarch64-apple-ios aarch64-apple-ios-sim`, and link `libkitten_oxide.a` into the app:

```bash
export IPHONEOS_DEPLOYMENT_TARGET=16.4
cargo build --release --target aarch64-apple-ios      # iPhone
cargo build --release --target aarch64-apple-ios-sim  # simulator on Apple silicon
```

### With the GPU

Add `--features vulkan` to build in the Vulkan backend, 0.24 MB more and the one direct dependency (`ash`), and turn it on with
`KittenTts::builder().accelerator(Accelerator::Gpu)` or `kt_tts_set_accelerator`. It moves the decoder and the vocoder's convolutions to
the GPU, which makes speech about twice as fast on a Snapdragon 8 Elite. With the precision `Fastest`, ALBERT, the text
model, goes there too, for texts from 100 tokens; shorter ones are sooner done on the CPU. The library loads Vulkan at
run time, so an app with it also starts on phones without.

The CPU does the work wherever the GPU cannot: without Vulkan 1.1, half-precision arithmetic, subgroups or large
enough buffers, if a short self-test at the start gives wrong results, or if the GPU fails in the middle of a text. If
it hangs, the CPU waits for 1 s and a tenth of the piece's duration at most before it does that piece itself. `KittenTts::accelerator` tells which is in
use. Tested on one phone, with an Adreno 830 GPU. Preparing the GPU takes about 0.25 s, or up to 0.5 s with ALBERT, so open the engine early.

After changing a shader in `src/accel/vulkan/shaders`, run `build.sh` there. It needs `glslc`, which comes with the NDK.

## Tools

| Command | What it does |
|---|---|
| `kitten-say MODEL TEXT OUT.wav` | Speaks a text. `MODEL` is a path like `models/nano`, for `nano.ktw` and the files next to it. Options: `--voice`, `--speed`, `--threads`, `--precision fp32\|fp16\|fast`, `--accelerator cpu\|gpu`, `--seed`, and `--words` to list when each word is heard |
| `kitten-bench MODEL.ktw CASES.ktin` | Times synthesis, by stage with `--profile`. `--accelerator gpu` uses the GPU, `--batch` times overlapped chunks, `--pin` picks the CPUs and `--out` saves the audio for grading |

`engine/tools/run_engine.py make-inputs` writes the `.ktin` files, from the reference outputs.

## Inside

`cargo doc --document-private-items --open` is the guided tour. In short: `fe` turns text into tokens, `model` is
the network with one type per module of the PyTorch original, `kernels` holds the arithmetic, and `Synthesizer`
runs it all.

- **Same results as the original.** The front end must match KittenTTS' Python code exactly, and the network
  must match PyTorch closely enough that no sound changes length. Where the order of operations decides that,
  the code follows PyTorch's and says so.
- **Little `unsafe`, in known places:** the convolution kernels, the tensor allocator, the thread pool, the
  vector types, CPU pinning, the memory-mapped files, the Vulkan calls and the C API. The network and the
  front end are safe code.
- **One binary for every 64-bit phone.** Half-precision and int8 kernels are chosen at run time. Their
  instructions are written as inline assembly, because Rust's intrinsics for them are not stable yet.

The reasoning behind the kernels, and what was tried and dropped, is in
[`engine/README.md`](../engine/README.md#design-notes).

## Test

```bash
cargo test --release
KT_ACCELERATE=0 cargo test --release
```

The second run is for Macs: it tests the kernels that phones use instead of Apple's matrix unit. The tests of synthesis
need pico in `engine/models`, those of word timings take whichever models are there, and those of the front end need `en_frontend.ktf`; without them they pass without testing
anything.

With `--features vulkan`, the tests also compare the GPU with the CPU. On a Mac this needs the Vulkan loader and
MoltenVK. Three variables help: `KT_REQUIRE_GPU=1` makes a missing GPU an error, `KT_MODELS` names another folder for
the models, and `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` has every Vulkan call checked, with
`VK_LAYER_VALIDATE_SYNC=1` also for missing barriers, which no other test notices on a Mac. For a phone, build the
tests with `cargo test --release --features vulkan --target aarch64-linux-android --no-run`, then push and run them with
`adb`.

The comparisons with Python and PyTorch live in `engine/tests`. They need the reference outputs, which
[`phase0/README.md`](../phase0/README.md#setup) and [`engine/README.md`](../engine/README.md#build-convert-test)
explain how to make. The one of the network runs against any build of the library:

```bash
KT_LIB=$PWD/target/release/libkitten_oxide.dylib ../phase0/.venv/bin/python -m pytest -q ../engine/tests/test_engine.py
```

The one of the front end checks every stage on 15,111 texts, through small programs that the `probes` feature builds:

```bash
cargo build --release --features probes
KT_PROBES=$PWD/target/release ../phase0/.venv/bin/python -m pytest -q ../engine/tests/test_fe.py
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
