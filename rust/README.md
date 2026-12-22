# kitten-tts

On-device text to speech in Rust with KittenTTS 2 (nano and pico, English), written for phones: text in,
24 kHz audio out, with no Python, no ONNX Runtime and no dependencies.

```rust
let mut frontend = Frontend::load("en_frontend.ktf")?;
let voices = Voices::load("nano_en.ktv")?;
let mut synthesizer = Synthesizer::new(Arc::new(Model::load("nano.ktw")?), 2)?;

for tokens in &frontend.run(b"Hello there.")?.tokens {
    let style = voices.style("eleanor", tokens.len())?;
    let speech = synthesizer.synthesize(Chunk { tokens, style }, 1.0)?;
}
```

Kotlin, Swift and C use the same library through [`kitten_tts.h`](../engine/include/kitten_tts.h).

## Build

```bash
cargo build --release
```

For Android, point Cargo at the NDK's linker:

```bash
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android26-clang cargo build --release --target aarch64-linux-android
```

The data files come from the converters in [`engine/tools`](../engine/README.md#build-convert-test).

On iOS the library needs version 16.4 or later, for Accelerate's current matrix interface.

## Tools

| Command | What it does |
|---|---|
| `kitten-say MODEL VOICES FRONTEND TEXT OUT.wav` | Speaks a text |
| `kitten-bench MODEL CASES.ktin` | Times synthesis, by stage with `--profile`; `--batch` times overlapped chunks |

## Inside

`cargo doc --document-private-items --open` is the guided tour. In short: `fe` turns text into tokens, `model` is
the network with one type per module of the PyTorch original, `kernels` holds the arithmetic, and `Synthesizer`
runs it all.

- **Same results as the original.** The front end must match KittenTTS' Python code exactly, and the network
  must match PyTorch closely enough that no sound changes length. Where the order of operations decides that,
  the code follows PyTorch's and says so.
- **Little `unsafe`, in known places:** the convolution kernels, the tensor allocator, the thread pool, the
  vector types, CPU pinning, the memory-mapped files and the C API. The network and the front end are safe code.
- **One binary for every 64-bit phone.** Half-precision and int8 kernels are chosen at run time. Their
  instructions are written as inline assembly, because Rust's intrinsics for them are not stable yet.

## Test

```bash
cargo test --release
KT_ACCELERATE=0 cargo test --release
```

The second run is for Macs: it tests the kernels that phones use instead of Apple's matrix unit. Synthesis and
the front end are tested only if the converted models are in `engine/models`.

The comparisons with Python and PyTorch live in `engine/tests`. The one of the network runs against any build of the
library:

```bash
KT_LIB=$PWD/target/release/libkitten_tts.dylib ../phase0/.venv/bin/python -m pytest -q ../engine/tests/test_engine.py
```

The one of the front end checks every stage on 15,000 texts, through small programs that the `probes` feature builds:

```bash
cargo build --release --features probes
KT_PROBES=$PWD/target/release ../phase0/.venv/bin/python -m pytest -q ../engine/tests/test_fe.py
```

`tests/data/frontend.txt` holds a few hundred of those texts for `cargo test`; `tools/make_frontend_fixture.py` picks
them.
