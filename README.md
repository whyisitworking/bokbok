<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/myna-dark.svg">
  <img src="docs/images/myna-light.svg" width="640" alt="A talking myna, with a sound wave coming out of its beak">
</picture>

# Bokbok

Fast English text to speech that runs on the phone itself.<br>
For Swift, Kotlin, Rust and C.

[![Tests](https://github.com/whyisitworking/bokbok/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/whyisitworking/bokbok/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/whyisitworking/bokbok?color=c44a1c)](https://github.com/whyisitworking/bokbok/releases)
[![Maven Central](https://img.shields.io/maven-metadata/v.svg?metadataUrl=https%3A%2F%2Frepo1.maven.org%2Fmaven2%2Fio%2Fgithub%2Fwhyisitworking%2Fbokbok%2Fmaven-metadata.xml&label=Maven%20Central&color=c44a1c)](https://central.sonatype.com/artifact/io.github.whyisitworking/bokbok)
[![Swift Package Manager](https://img.shields.io/badge/SwiftPM-compatible-c44a1c)](#swift)
[![iOS 16.4+, macOS 13.3+, Android 8+](https://img.shields.io/badge/platforms-iOS%20%7C%20macOS%20%7C%20Android-c44a1c)](#platforms)
[![Models on Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-c44a1c)](https://huggingface.co/gareeeb/bokbok)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache--2.0-c44a1c)](LICENSE)

[Swift](#swift) · [Kotlin](#kotlin) · [Rust](#rust) · [Speed](#speed) · [App guide](docs/apps.md) · [Changelog](CHANGELOG.md)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" width="100%" alt="Time to make 10 seconds of speech. ONNX Runtime, int8 model: 910 ms. Bokbok, standard: 578 ms, fast: 401 ms, fast on the GPU: 190 ms, the same with overlapping pieces: 136 ms.">
</picture>

<p align="center"><i>Time to make 10 seconds of speech with KittenTTS nano on a Snapdragon 8 Elite, with two threads.</i></p>

- Runs four models: [KittenTTS 2](https://github.com/KittenML/KittenTTS) nano, pico and mini, and
  [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M). Each has 4 to 28 English voices, and you can
  [mix them](docs/apps.md#voices).
- nano, the one to start with, speaks up to 74 times faster than real time on the GPU of a Snapdragon 8 Elite, and
  Kokoro up to 20 times. On an iPhone 14 Pro's CPU they reach 47 and 9 times.
- On the Snapdragon's CPU, nano is 1.6 times as fast as KittenML's int8 model in ONNX Runtime, in less than half the
  memory. With the GPU it is up to 6.7 times as fast.
- Works offline. The network is used only if your app downloads a model.
- Tells your app [when each word is heard](docs/apps.md#captions), for captions and highlighting.
- Adds 1.6 MB of native code to an Android app, plus the model.
- Written in Rust, without an inference framework.

## Models

| Model | English voices | Files | For |
|---|---|---|---|
| KittenTTS 2 nano | 10 | 95 MB | Most apps |
| KittenTTS 2 pico | 4 | 55 MB | The smallest and fastest |
| KittenTTS 2 mini | 11 | 355 MB | The largest of the three KittenTTS models here |
| Kokoro-82M | 28 | 364 MB | The widest choice of voices |

mini and Kokoro need about eight times the computing of nano. On Android, use them with the GPU. The CPU of an iPhone 14
Pro is enough for them.

The weights are kept in full precision, so the files are larger than KittenML's int8 ones: 65 MB against 17 MB for
nano. The rest is voices and pronunciation data.

We compare the audio with the original PyTorch models. In standard mode on the CPU, all four models pass our
[strictest comparison](docs/results.md#accuracy) on the iPhone, and nano, pico and Kokoro pass it on the Android phone.
`fast` mode passes a looser one.

## Use it in an app

### Swift

Add the address of this repository in Xcode under File > Add Package Dependencies, or both lines to a `Package.swift`:

```swift
.package(url: "https://github.com/whyisitworking/bokbok", .upToNextMinor(from: "0.1.0")) // for the package
.product(name: "Bokbok", package: "bokbok") // for the target
```

Then, in an async function:

```swift
import Bokbok

// Downloads 95 MB the first time: ask the user before.
let files = try await BokbokModel.nano.download { print($0.fraction) }
let tts = try await BokbokTTS(files)
try await tts.speak("Hello from Swift.")
```

### Kotlin

The package is on Maven Central:

```kotlin
implementation("io.github.whyisitworking:bokbok-download:0.1.0")
```

Then, in a coroutine:

```kotlin
import io.github.whyisitworking.bokbok.BokbokModel
import io.github.whyisitworking.bokbok.BokbokTts
import io.github.whyisitworking.bokbok.download.download

if (BokbokTts.isSupported) { // not on 32-bit phones
    // Downloads 95 MB the first time: ask the user before.
    val files = BokbokModel.NANO.download(context) { println(it.fraction) }
    BokbokTts.open(context, files).use { tts -> tts.speak("Hello from Kotlin.") }
}
```

This runs on the CPU. For the [GPU](docs/apps.md#gpu), open the engine with
`BokbokTts.open(context, files, precision = Precision.FAST, accelerator = Accelerator.GPU)`.

### Rust

In a clone of this repository next to your project, add `bokbok = { path = "../bokbok/rust" }` to your dependencies:

```rust
use bokbok::{BokbokTts, Utterance};

let mut tts = BokbokTts::open("../bokbok/engine/models/nano")?; // from the quick start
tts.synthesize("Hello there.")?.write_wav("hello.wav")?;
tts.synthesize(Utterance::new("Good evening.").voice("otis"))?.write_wav("otis.wav")?;
```

The [app guide](docs/apps.md) covers models inside the app, long texts, the GPU, C and the limits. There is a demo app for
[iOS](examples/ios/README.md) and for [Android](examples/android/README.md).

## Quick start

To hear it before you write an app, you need a Mac with Apple silicon and [Rust](https://rustup.rs) 1.90 or later.
Clone the repository and download nano (95 MB) from [Hugging Face](https://huggingface.co/gareeeb/bokbok):

```bash
git clone https://github.com/whyisitworking/bokbok
cd bokbok
curl -fL --create-dirs --output-dir engine/models --remote-name-all \
  "https://huggingface.co/gareeeb/bokbok/resolve/main/tts/{nano.ktw,nano_en.ktv,en_frontend.ktf}"
```

Then build it and let it speak:

```bash
cargo build --release --manifest-path rust/Cargo.toml
rust/target/release/bokbok-say engine/models/nano "Hello there." hello.wav
afplay hello.wav
```

## Speed

| Times faster than real time | nano | pico | mini | Kokoro |
|---|---|---|---|---|
| Snapdragon 8 Elite, GPU, long texts in overlapping pieces | **74×** | **118×** | **19×** | **20×** |
| Snapdragon 8 Elite, GPU | 53× | 93× | 16× | 17× |
| Snapdragon 8 Elite, CPU, `fast` | 25× | 50× | 3× | 3× |
| Snapdragon 8 Elite, CPU, standard | 17× | 39× | 2× | 2× |
| iPhone 14 Pro, CPU, standard | 47× | 88× | 7× | 9× |

Both phones ran two threads and were cool; a warm phone is slower. No other phone has been measured. Working out the
pronunciation of the text is not included in any of these times.

The [GPU mode](docs/apps.md#gpu) is optional: Vulkan on Android, and Metal on Macs from Rust and C only. The Swift package
uses the CPU. The GPU rows are in `fast` mode, which can shift the length of a sound by 25 ms.

[How this was measured, with memory and accuracy](docs/results.md)

## Platforms

| Platform | Status |
|---|---|
| Android 8 or later | Tested on a OnePlus with a Snapdragon 8 Elite |
| iOS 16.4 or later | Tested on an iPhone 14 Pro |
| macOS 13.3 or later on Apple silicon | Tested on an M5 |
| Linux on arm64 | Expected to work, untested |

x86-64 and Windows are not supported. This is version 0.1.0. See the [limits](docs/apps.md#limits).

## Licence

[Apache-2.0](LICENSE). Apps must also show the [third-party notices](engine/THIRD_PARTY_NOTICES.md), which the packages
[return as a text](docs/apps.md#speaking).

The models and voices are by [KittenML](https://github.com/KittenML/KittenTTS) and, for Kokoro,
[hexgrad](https://github.com/hexgrad/kokoro). This is an independent port, not a release of either. There are
[other Rust ports](docs/apps.md#related-projects) too.
