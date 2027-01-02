# Working on the library

How to build the Rust library for a device, how it is made, and how to test it. To use it in an app, see
[the app guide](apps.md).

## The repository

| Folder | Contents |
|---|---|
| `src`, `tests` | The library in Rust, its command-line tools (`src/bin`) and its tests |
| `include` | The C headers: [`bokbok.h`](../include/bokbok.h) for apps, [`bokbok_lowlevel.h`](../include/bokbok_lowlevel.h) for the parts behind it, [`bokbok_chatterbox.h`](../include/bokbok_chatterbox.h) for Chatterbox |
| `swift`, `Package.swift` | The Swift package |
| `android` | The two Kotlin libraries |
| `examples` | A demo app for iOS and one for Android |
| `tests/customer` | Two small apps that try the packages as a customer would |
| `reference` | The [comparison with the original models](../reference/README.md) in Python, and the converters of the model files |
| `benchmarks` | The raw data behind [the results](results.md) |
| `licenses`, `THIRD_PARTY_NOTICES.md` | What an app has to show |
| `scripts` | Building the packages, downloading the models, [releasing](releasing.md) |
| `models` | The model files, not in Git. `scripts/fetch-models.sh` downloads them |

## Build

```bash
cargo build --release
```

This makes a shared library for Android and C (`libbokbok.so` or `.dylib`), a static one for iOS (`libbokbok.a`), and
the [tools](#tools), all in `target/release`.

**Android.** Add the target with `rustup target add aarch64-linux-android` and point Cargo at the linker in the NDK
(tested with r29 on a Mac):

```bash
NDK=~/Library/Android/sdk/ndk/29.0.14206865
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android26-clang \
  cargo build --release --target aarch64-linux-android
```

The library is 12.0 MB with its debug information and 1.35 MB once stripped, which the NDK's `llvm-strip` does. It
exports only the `bb_*` functions, and its segments are aligned for 16 KB pages.

**iOS.** The library needs version 16.4 or later, for Accelerate's current matrix interface. Add the targets with
`rustup target add aarch64-apple-ios aarch64-apple-ios-sim`, and link `libbokbok.a` into the app:

```bash
export IPHONEOS_DEPLOYMENT_TARGET=16.4
cargo build --release --target aarch64-apple-ios      # iPhone
cargo build --release --target aarch64-apple-ios-sim  # simulator on Apple silicon
```

### With the GPU

Turn it on with `BokbokTts::builder().accelerator(Accelerator::Gpu)` or `bb_tts_set_accelerator`, in a library built for
it:

| | Vulkan, for Android | Metal, for Apple devices |
|---|---|---|
| Build with | `--features vulkan` | `--features metal` |
| Needs | Vulkan 1.1, half-precision arithmetic, subgroups and large enough buffers | iOS 26 or macOS 26, and an A14, M1 or later chip |
| Adds to the library | 0.24 MB | 0.13 MB |
| Direct dependencies | `ash` | `objc2`, `objc2-foundation`, `objc2-metal` |
| Preparing the GPU | About 0.25 s, up to 0.5 s with the text model | On the Mac up to 0.5 s the first time, then 0.03 to 0.13 s. On the iPhone up to 1.4 s, then 0.01 to 0.5 s |
| Tested on | One phone, with an Adreno 830 | One Mac, with an M5, and an iPhone 14 Pro |

- **What runs there:** the decoder and the vocoder's convolutions. With the precision `Fastest` also ALBERT, the text
  model: through Vulkan for texts from 100 tokens, and through Metal for all.
- **If the GPU cannot do it,** you get an error: if something above is missing, if a short self-test at the start gives
  wrong results, or if the GPU fails in the middle of a text. If it hangs, that takes about 10 s and a tenth of the
  piece's duration. With `cpu_fallback(true)` or `bb_tts_set_cpu_fallback`, the CPU does the work instead, and
  `BokbokTts::accelerator` tells which is in use.
- **Vulkan** is loaded at run time, so an app with it also starts on phones without. After changing a shader in
  `src/accel/vulkan/shaders`, run `build.sh` there. It needs `glslc`, which comes with the NDK.
- **Metal** needs no build tools: the system compiles the `.metal` files in `src/accel/metal` when the engine opens. The
  feature changes nothing on systems that are not Apple's. The Swift package is built with it. A program that links `libbokbok.a` needs `-framework Metal
  -framework Foundation -lobjc`, besides the `-framework Accelerate` that it always needs on a Mac.

## Tools

| Command | What it does |
|---|---|
| `bokbok-say MODEL TEXT OUT.wav` | Speaks a text. `MODEL` is a path like `models/nano`, for `nano.ktw` and the files next to it. Options: `--voice` (a name or a mix like `otis:70+eleanor:30`), `--speed` (0.7 to 4), `--threads`, `--precision fp32\|fp16\|fast`, `--accelerator cpu\|gpu`, `--seed`, and `--words` to list when each word is heard |
| `bokbok-bench MODEL.ktw CASES.ktin` | Times synthesis, by stage with `--profile`. `--accelerator gpu` uses the GPU, `--batch` times overlapped chunks, `--pin` picks the CPUs and `--out` saves the audio for grading |

[`reference/library.py`](../reference/README.md#on-a-phone) writes the `.ktin` files, from the reference outputs.

Phones slow down as they warm up, so compare builds there by CPU cycles (`simpleperf stat`) or in alternating runs. With
more threads than fast cores, count time instead: cycles then include threads waiting for each other.

## Structure

`cargo doc --document-private-items --open` is the guided tour. Its first page, which is the top of
[`src/lib.rs`](../src/lib.rs), lists the modules and where `unsafe` code may be. The network and the front end are safe
code.

## Design

### Same results as the original

- **The front end must match exactly:** KittenTTS' Python code, and for Kokoro that of its own package, but with
  KittenTTS' way to say unknown words. Oddities are copied, not corrected.
- **The network must match PyTorch** closely enough that no sound changes length. Where the order of operations decides
  that, the code follows PyTorch's and says so. For example, the phase of the harmonics accumulates in double precision,
  as it does in PyTorch, and `sin` is exact there because phases reach about 1e5.
- **Rewrites keep the mathematics:** transposed and strided convolutions run as plain ones over all phases of the input,
  the weight normalisation is applied during conversion, and ALBERT's query, key and value share one projection, as do
  the two directions of each LSTM.
- **The number of threads never changes the output,** and neither does overlapping pieces.
- **`num2words` is under the LGPL,** so `src/fe/num2words.rs` was written from that package's output alone. Keep it that
  way: do not look at its code.

### CPU

- **One kind of kernel does nearly everything.** A linear layer is a convolution with one tap. The output is computed in
  tiles of 8 channels by 12 time steps, whose sums stay in registers. The converter stores the weights in the order in
  which the kernel reads them.
- **Rows have zeros on both sides,** so a convolution can read past the ends. They are an odd number of cache lines
  apart: otherwise all rows of a layer fall into the same few sets of the first-level cache.
- **One library for every 64-bit phone.** The first use times two variants of the kernel and keeps the faster one, since
  Apple's and Qualcomm's cores prefer different instructions. Half-precision and int8 kernels are chosen at run time.
  Their instructions are written as inline assembly, because Rust's intrinsics for them are not stable yet.
- **Apple devices** compute the convolutions and the attention with Accelerate, which reaches the matrix unit. Every
  precision runs as single precision there, which is both faster and exact.
- **Half precision** covers the convolutions of the vocoder's residual blocks and the upsampling. Partial sums go into
  single precision after 16 terms. The last convolution stays in single precision, because an exponential follows it.
  Everything that decides the length of a sound comes before, so no length changes. ALBERT in half precision was tried,
  and was no faster.
- **Int8** is for ALBERT. Weights have a scale per output channel, inputs one per token and 64 channels. With one per
  token, a few outlier channels leave no precision for the others.
- **Several pieces:** with 6 threads or more, or with the GPU, the next piece's text model runs while the current one's
  vocoder does. With 2 to 4 threads on the CPU alone that was slower.

### GPU

- **What stays on the CPU:** the LSTMs, the excitation signal, which needs double precision, and the Fourier transforms.
- **Vulkan:** the main convolution reads inputs and weights in half precision, sums over the taps in half and over the
  channels in single precision, and computes four time steps per invocation, 64 apart, so that neighbouring invocations
  read the same cache lines. Weights in uniform buffers, eight steps, unrolling, and two or three output groups at once
  were no better or worse. OpenCL was no faster than Vulkan.
- **Why ALBERT needs 100 tokens there:** the GPU goes to sleep between single texts and needs 10 to 15 ms to wake up. In
  batches shorter texts would gain too, but only the length decides, so that a text always sounds the same.
- **Metal:** each convolution is a sum of small matrix products, one per tap, from Apple's Metal Performance Primitives,
  which run on the M5's neural accelerators. Chips without those gain less: an A16 about twice the speed with Kokoro. MLX was tried for the vocoder:
  it took 2.6 times as long for nano and 3.8 times for pico.

### Chatterbox Nano

It is built with `--features chatterbox`, and `vulkan` or `metal` besides for the GPU. It shares the kernels, the
memory and the device code with the other models, and nothing else. Chatterbox Turbo is the same engine: only its
language model is larger, with 3.4 times the work.

- **Language model:** int8, always on the CPU, up to four pieces side by side. Speech tokens are chosen one after the
  other, so a GPU would mostly wait.
- **Sound:** the encoder, which stays on the CPU, a decoder that turns noise into a spectrogram, and a vocoder. With
  Vulkan or Metal the last two run on the GPU, while the CPU chooses the next pieces' tokens.
- **What the GPU keeps:** the voice's clip for the methods that compute it beforehand, and five seconds of the
  vocoder's noise as its blocks make it, repeated without a seam. A piece in which the network finds a pitch gets its
  excitation from the CPU instead. So the GPU's samples differ from the CPU's by that noise.
- **Long pieces:** the vocoder works in windows that overlap by all it can see, so its memory does not grow. The
  decoder's does. What does not fit the largest buffers is the CPU's.
- **When the CPU steps in:** for a piece that the GPU has no memory for, for all after three such pieces in a row, and
  for all after an error or a failed self-test. A piece then starts again with the same random numbers. The CPU's
  matrices and tables are dropped while the GPU is in use, as both together would need too much memory.
- **The watermark:** added on the CPU at the end, after the words have been timed. A file without its weights does not
  open, so that nobody takes unmarked speech for marked.
- **Cloning:** `ChatterboxCloner` makes a voice file from a recording, on the CPU. Three networks run one after the other: one
  makes speech tokens, and two say what the voice is like. Their weights are in a file of their own, which speaking does
  not need. The two filters that lead to 16 kHz are different on purpose, as in the original.
- **Cached voices:** `cache_folder` keeps what the language model computes from a voice, 7.4 MB. Raise `VERSION` in
  `prefix_file.rs` when that changes.

### Limits on purpose

- **10,000 characters per call.** More is an error.
- **A space after every 80 characters** of a run without any, links and e-mail addresses apart. misaki's search over
  such a word takes about the cube of its length, in Python too.
- **3,000 frames, 75 s of speech, per piece.** Memory grows with the length of a piece, since the vocoder's
  normalisation needs the statistics of all of it. The front end makes pieces of up to 350 phonemes.

## Test

```bash
scripts/fetch-models.sh
cargo test --release
BB_ACCELERATE=0 cargo test --release
```

The last line is for Macs: it tests the kernels that phones use instead of Apple's matrix unit.

| Variable | Effect |
|---|---|
| `BB_MODELS` | Another folder than `models` |
| `BB_SKIP_MODELS=1` | Tests whose model is missing pass without testing anything, instead of failing |
| `BB_REQUIRE_GPU=1` | A missing GPU is an error |
| `BB_ACCELERATE=0` | Uses the NEON kernels on Apple devices |
| `BB_KERNEL=lane`, `dup` | Forces one of the two single-precision kernels |

The C API reads a few more, listed in [`src/capi/mod.rs`](../src/capi/mod.rs).

**Chatterbox Nano:** `scripts/fetch-models.sh chatterbox_nano chatterbox_nano_clone`, then the same with `--features chatterbox,vulkan` and
`-- --include-ignored`. The comparison with PyTorch also needs `probes` and [what these scripts
make](../reference/chatterbox/README.md). Chatterbox Turbo is `scripts/fetch-models.sh chatterbox_turbo`, once it has
been uploaded.

**Against the original models:** `reference` compares the front end at every step and the sound of all four models with
Python and PyTorch. [How to run it](../reference/README.md)

**Vulkan:** with `--features vulkan`, the tests also compare the GPU with the CPU. On a Mac this needs the Vulkan loader
and MoltenVK. `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` has every call checked. With `VK_LAYER_VALIDATE_SYNC=1`
and `VK_LAYER_SYNCVAL_SHADER_ACCESSES_HEURISTIC=1`, and only with both, it also finds a missing barrier, which the tests
alone can miss on a Mac. What it finds does not fail a test, but is printed with `-- --nocapture`. For a phone, build
the tests with `cargo test --release --features vulkan --target aarch64-linux-android --no-run`, then push and run them
with `adb`.

**Chatterbox Nano:** `cargo test --release --features chatterbox,probes,vulkan -- --include-ignored`, or with `metal`, needs
[its own files](../reference/chatterbox/README.md). Whether it still sounds like the original is for `judge.py` there to
say: it measures hundreds of clips, and compares the GPU with the CPU clip by clip.

**Metal:** with `--features metal`, a Mac needs nothing else. `MTL_DEBUG_LAYER=1` has the calls checked.
`MTL_SHADER_VALIDATION=1` with `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` reports what the small kernels read and write
out of bounds, but the tests still pass then, so read the output. It does not see the matrix products of the
convolutions and the text model. The two tests called `nothing_reaches_past_a_buffer_or_races` work out their bounds
instead. If you change a kernel, change its test too.

**iOS simulator:** boot one first, then:

```bash
CARGO_TARGET_AARCH64_APPLE_IOS_SIM_RUNNER="xcrun simctl spawn booted" cargo test --release --target aarch64-apple-ios-sim
```
