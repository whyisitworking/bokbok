<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/myna-dark.svg">
  <img src="docs/images/myna-light.svg" width="640" alt="A talking myna, with a sound wave coming out of its beak">
</picture>

# Bokbok

Fast English text to speech that runs on the phone itself, even in your own voice.<br>
For Swift, Kotlin, Rust and C.

[![Tests](https://github.com/whyisitworking/bokbok/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/whyisitworking/bokbok/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/whyisitworking/bokbok?color=c44a1c)](https://github.com/whyisitworking/bokbok/releases)
[![Maven Central](https://img.shields.io/maven-metadata/v.svg?metadataUrl=https%3A%2F%2Frepo1.maven.org%2Fmaven2%2Fio%2Fgithub%2Fwhyisitworking%2Fbokbok%2Fmaven-metadata.xml&label=Maven%20Central&color=c44a1c)](https://central.sonatype.com/artifact/io.github.whyisitworking/bokbok)
[![Swift Package Manager](https://img.shields.io/badge/SwiftPM-compatible-c44a1c)](#swift)
[![iOS 16.4+, macOS 13.3+, Android 8+](https://img.shields.io/badge/platforms-iOS%20%7C%20macOS%20%7C%20Android-c44a1c)](#platforms)
[![Models on Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-c44a1c)](https://huggingface.co/gareeeb/bokbok)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache--2.0-c44a1c)](LICENSE)

[Speed](#speed) · [Your own voice](#your-own-voice) · [Swift](#swift) · [Kotlin](#kotlin) · [Rust](#rust)
· [Features](#what-you-can-do) · [Models](#models) · [App guide](docs/apps.md)

</div>

https://github.com/user-attachments/assets/1f6f3213-b68e-46d6-aa35-44c0dd20f425

<p align="center"><i>KittenTTS nano, pico and mini, and Kokoro, spoken by Bokbok. Turn the sound on.</i></p>

## Speed

On the same OnePlus 13:

| | ONNX Runtime | Bokbok | |
|---|---|---|---|
| **nano** | 11× | **74×** | **6.7 times as fast** |
| **mini** | 2× | **19×** | **9.5 times as fast** |

<sup>Times faster than real time. ONNX Runtime on the CPU with KittenML's int8 models, Bokbok on the GPU.</sup>

A minute of speech takes:

| | nano | Kokoro |
|---|---|---|
| OnePlus 13, GPU | **0.8 s** | **3.1 s** |
| iPhone 14 Pro, GPU, standard mode | **1.2 s** | **3.3 s** |
| iPhone 14 Pro, CPU | **1.3 s** | **6.5 s** |
| Mac with an M5, GPU | **0.2 s** | **0.6 s** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" width="100%" alt="Time to make 10 seconds of speech. ONNX Runtime, int8 model: 910 ms. Bokbok, standard: 578 ms, fast: 401 ms, fast on the GPU: 190 ms, the same with overlapping pieces: 136 ms.">
</picture>

<p align="center"><i>Time to make 10 seconds of speech with nano on the OnePlus, with two threads.</i></p>

<details>
<summary><b>KittenTTS and Kokoro on every device, Kokoro from 28.9 to 3.1 seconds, and how it was measured</b></summary>

<br>

| Times faster than real time | nano | pico | mini | Kokoro |
|---|---|---|---|---|
| Snapdragon 8 Elite, GPU, long texts in overlapping pieces | **74×** | **118×** | **19×** | **20×** |
| Snapdragon 8 Elite, GPU | 53× | 93× | 16× | 17× |
| Snapdragon 8 Elite, CPU, `fast` | 25× | 50× | 3× | 3× |
| Snapdragon 8 Elite, CPU, standard | 17× | 39× | 2× | 2× |
| iPhone 14 Pro, GPU, standard | 49× | 120× | 18× | 18× |
| iPhone 14 Pro, CPU, standard | 47× | 88× | 7 to 9× | 9× |
| Mac with an M5, GPU, long texts in overlapping pieces | 256× | 385× | 98× | 100× |

A minute of Kokoro's speech on the OnePlus, which has a Snapdragon 8 Elite:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/kokoro-dark.svg">
  <img src="docs/images/kokoro-light.svg" width="100%" alt="Time to make a minute of speech with Kokoro. CPU, standard: 28.9 s. CPU, fast: 18.5 s. GPU, fast: 3.6 s. The same, overlapping: 3.1 s.">
</picture>

- All with two threads. The phones were cool; a warm one is slower. No other device has been measured.
- Working out the pronunciation of the text is not included.
- The two tables at the top show Bokbok's best: on a GPU, that is `fast` mode with overlapping pieces, which only long
  texts have, except on the iPhone. That mode can shift the length of a sound by 25 ms.
- The [GPU mode](docs/apps.md#gpu) is optional: Vulkan on Android, and Metal on iPhones and Macs with iOS 26 or
  macOS 26.
- Chatterbox is measured apart, [on Android](docs/results.md#chatterbox-nano-on-android) and [on Apple
  devices](docs/results.md#chatterbox-on-apple-devices).

[Method, memory, accuracy and raw data](docs/results.md)

</details>

## Why Bokbok

- **13 ms** to compute "Hello there." with pico on the phone's GPU. nano takes 27 ms, and 214 ms in ONNX Runtime
- **118×** real time with pico, the smallest model: a minute of speech in half a second
- **Less than half the memory** of ONNX Runtime with nano on the CPU
- **2.4 MB** of native code in an Android app, plus the model
- **No ML framework.** Its own engine in Rust, down to the [matrix kernels and shaders](#how-it-works)
- **Offline.** The words never have to leave the phone
- **Your own voice,** [made on the device](#your-own-voice) from 10 to 15 seconds of speech, with Chatterbox
- **6 models, up to 28 voices,** and you can [mix them](#what-you-can-do) with KittenTTS and Kokoro
- **15,111 of 15,111** test texts read [exactly like the original](#how-it-is-tested)
- **42 hours of speech** without a crash, in eight test runs of 5 minutes on a Mac

<p align="center">
  <img src="docs/images/iphone-14-pro.jpg" height="520" alt="The iOS demo on an iPhone 14 Pro while nano speaks: the word being heard is highlighted">
  &nbsp;&nbsp;
  <img src="docs/images/oneplus-13.jpg" height="520" alt="The Android demo on a OnePlus 13 while nano speaks: the word being heard is highlighted">
</p>

<p align="center"><i>The demo apps for <a href="examples/ios/README.md">iOS</a> and
<a href="examples/android/README.md">Android</a>.</i></p>

## Your own voice

Chatterbox speaks with more expression than KittenTTS and Kokoro, and in a voice that it has heard for a few seconds.
The recording becomes a small voice file on the device, and is sent nowhere.

```kotlin
// 268 MB, once, and only for making voices
ChatterboxCloning.download(context).makeVoice(samples, sampleRate = 48_000, name = "me", file)

tts.addVoice(file) // tts is a ChatterboxTts
tts.speak("This is me.", voice = "me")
```

```swift
// 268 MB, once, and only for making voices
try await ChatterboxCloning.download().makeVoice(samples: samples, sampleRate: 48_000, name: "me", to: url)

try await tts.addVoice(url) // tts is a ChatterboxTTS
try await tts.speak("This is me.", voice: "me")
```

**Only clone your own voice, or one whose speaker agreed.** Chatterbox's speech carries a
[watermark](docs/apps.md#the-watermark) that is hard to hear, unless you switch it off.

It needs more than the other models: 494 MB of files with Nano, or 769 MB with the larger Turbo, and a recent phone. On
Android, use it with the GPU: with Nano, the OnePlus 13 made a text of two minutes 12 to 13 times faster than real
time at 35 °C, and 6.4 times at 49 °C. On an iPhone 14 Pro, Nano spoke such a text 7 to 8 times
faster than real time with the GPU, and about 4 times without. Turbo is slower: 7 to 8.5 times on the OnePlus for two
and a half minutes, and 4 to 5 times on the iPhone's GPU for two. It runs on iPhones with an A13 or later, and on Macs.
[How to open it, and its limits](docs/apps.md#chatterbox-nano)

## Use it in an app

### Swift

Add the address of this repository in Xcode under File > Add Package Dependencies, or both lines to a `Package.swift`:

```swift
.package(url: "https://github.com/whyisitworking/bokbok", .upToNextMinor(from: "0.3.0")) // for the package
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
implementation("io.github.whyisitworking:bokbok-download:0.3.0")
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

In a clone of this repository next to your project, add `bokbok = { path = "../bokbok" }` to your dependencies:

```rust
use bokbok::{BokbokTts, Utterance};

let mut tts = BokbokTts::open("../bokbok/models/nano")?; // from the quick start
tts.synthesize("Hello there.")?.write_wav("hello.wav")?;
tts.synthesize(Utterance::new("Good evening.").voice("otis"))?.write_wav("otis.wav")?;
```

**A whole app to read and try:** Bokbok itself, for [Android](apps/android) and for [iPhone and Mac](apps/apple). It reads
texts, EPUB and PDF files aloud, saves speech as audio with captions, and makes your own voice. It is not in the stores yet.

The [app guide](docs/apps.md) covers models inside the app, long texts, the GPU, C and the limits. There is a demo app
for [iOS](examples/ios/README.md) and for [Android](examples/android/README.md).

## What you can do

| | Swift | Kotlin |
|---|---|---|
| Speak | `try await tts.speak("Hi.")` | `tts.speak("Hi.")` |
| Choose voice and speed | `try await tts.speak("Hi.", voice: "otis", speed: 1.2)` | `tts.speak("Hi.", voice = "otis", speed = 1.2f)` |
| Follow each word as it is heard | `try await tts.speak("Hi.") { word in }` | `tts.speak("Hi.") { word -> }` |
| Pause and go on | `tts.pause()`, `await tts.resume()` | `tts.pause()`, `tts.resume()` |
| Save a WAV file | `try await tts.save("Hi.", to: url)` | `tts.save("Hi.", file)` |
| Get the samples as they are made | `for try await piece in tts.stream("Hi.") { }` | `tts.stream("Hi.").collect { piece -> }` |

Chatterbox does all of this too, except changing the speed.

**Mix a new voice.** With KittenTTS and Kokoro, a mix of the same model's voices works wherever a voice is asked for. This
one is 70 parts Eleanor and 30 parts Otis:

```swift
try await tts.speak("Nobody else sounds like this.", voice: "eleanor:70+otis:30")
```

**Light up the words.** `speak` tells your app where each word is in your text, at the moment it is heard:

```kotlin
tts.speak(text) { word -> highlighted = word.source } // text.substring(word.source) is the word
```

**Read a whole book.** Text can be any length, and the first piece plays while the next ones are computed. The
[app guide](docs/apps.md#long-texts) shows what an app needs to go on in the background.

## Models

| Model | English voices | Files | For |
|---|---|---|---|
| KittenTTS 2 nano | 10 | 95 MB | Most apps |
| KittenTTS 2 pico | 4 | 55 MB | The smallest and fastest |
| KittenTTS 2 mini | 11 | 355 MB | The largest of the three KittenTTS models here |
| Kokoro-82M | 28 | 364 MB | The widest choice of voices |
| [Chatterbox Nano](docs/apps.md#chatterbox-nano) | 1, and [your own](#your-own-voice) | 494 MB | The most expression |
| [Chatterbox Turbo](docs/apps.md#chatterbox-turbo) | 1, and [your own](#your-own-voice) | 769 MB | The larger Chatterbox: about half as fast |

<details>
<summary>Which one, and why the files are this large</summary>

<br>

mini and Kokoro need about eight times the computing of nano. On Android, use them with the GPU. The CPU of an iPhone 14
Pro is enough for them, and its GPU about twice as fast. Chatterbox is an engine of its own, and needs the GPU on Android
in practice.

The weights of KittenTTS and Kokoro are kept in full precision, so the files are larger than KittenML's int8 ones: 65 MB
against 17 MB for nano. The rest is voices and pronunciation data.

</details>

## Quick start

To hear it before you write an app, you need a Mac with Apple silicon and [rustup](https://rustup.rs).
Clone the repository and download nano (95 MB) from [Hugging Face](https://huggingface.co/gareeeb/bokbok):

```bash
git clone https://github.com/whyisitworking/bokbok
cd bokbok
scripts/fetch-models.sh nano
```

Then build it and let it speak:

```bash
cargo build --release
target/release/bokbok-say models/nano "Hello there." hello.wav
afplay hello.wav
```

## How it works

```mermaid
flowchart LR
  A[Your text] --> B[Pronunciation] --> C[Text model] --> D[Decoder] --> E[Vocoder] --> F[24 kHz sound]
```

This is how KittenTTS and Kokoro speak. Chatterbox has a [design of its own](docs/development.md#chatterbox-nano): a
language model chooses the sounds one after the other, and a decoder and a vocoder make them audible.

<details>
<summary>What runs where, and what happens if the GPU fails</summary>

<br>

The code for every step is in this repository: Rust, and some shaders. The dictionaries and the networks' weights come
with the model files.

- **Pronunciation:** a port of the Python packages' English rules and dictionaries, so numbers, abbreviations and names
  come out as they do there.
- **CPU:** hand-written Arm kernels for the convolutions and matrix products. On Apple devices, Accelerate's matrix unit
  does the heavy ones.
- **GPU:** the decoder and the heavy part of the vocoder as Vulkan and Metal shaders, and in `fast` mode the text model
  of longer pieces. While the GPU works on one piece, the CPU prepares the next.
- **If the GPU fails** or stops halfway, the library notices. Your app gets an error, or, if it allows that, the CPU speaks
  that piece and the rest.

There is no dependency for the CPU, and with the GPU only the bindings to Vulkan or Metal.

</details>

## How it is tested

KittenTTS and Kokoro, against the original Python models: how texts are read, and what the speech sounds like.

<details>
<summary>What was compared, and what was not</summary>

<br>

- **15,111 of 15,111 texts** come out of the text processing exactly as from KittenTTS' own Python code, at every step.
  For Kokoro, 15,123 of 15,124 match its package, [leaving aside](docs/results.md#accuracy) how unknown words are
  guessed and two smaller differences.
- **The same length for every sound** as in the original PyTorch models, in 12 test pieces per model. In standard mode
  on the CPU, all four pass this [strictest comparison](docs/results.md#accuracy) on the iPhone, and nano, pico
  and Kokoro on the Android phone. `fast` mode passes a looser one.
- **42 hours of speech** without a crash, in eight runs of 5 minutes: [11,730 random
  texts](benchmarks/mac-m5_endurance_2026-12-24.txt) on a Mac, with the same four models, on the CPU and the GPU.

</details>

## Platforms

| Platform | Status |
|---|---|
| Android 8 or later | Tested on a OnePlus with a Snapdragon 8 Elite |
| iOS 16.4 or later | Tested on an iPhone 14 Pro |
| macOS 13.3 or later on Apple silicon | Tested on an M5 |
| Linux on arm64 | The tests of the Rust library pass on Ubuntu 24.04. Not tried on a GPU |

Chatterbox needs a newer processor than the rest: an A13 or later on iPhones, and ARMv8.2 with half precision and dot
products on Android. Nano and Turbo have been measured on the OnePlus, the iPhone 14 Pro and the M5, and on nothing else.

x86-64 and Windows are not supported. This is version 0.3.0. See the [limits](docs/apps.md#limits).

## Licence

[Apache-2.0](LICENSE). Apps must also show the [third-party notices](THIRD_PARTY_NOTICES.md), which the packages
[return as a text](docs/apps.md#speaking).

The models and voices are by [KittenML](https://github.com/KittenML/KittenTTS), for Kokoro by
[hexgrad](https://github.com/hexgrad/kokoro), and for Chatterbox by [Resemble
AI](https://github.com/resemble-ai/chatterbox). This is an independent port, not a release of any of them. There are
[other Rust ports](docs/apps.md#related-projects) too.
