<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/myna-dark.svg">
  <img src="docs/images/myna-light.svg" width="640" alt="A talking myna, with a sound wave coming out of its beak">
</picture>

# Bokbok

**Give your app a voice that lives on the phone.**<br>
English text to speech for Swift, Kotlin, Rust and C. Fast, offline, and in your own voice if you like.

[![Tests](https://github.com/whyisitworking/bokbok/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/whyisitworking/bokbok/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/whyisitworking/bokbok?color=c44a1c)](https://github.com/whyisitworking/bokbok/releases)
[![Maven Central](https://img.shields.io/maven-metadata/v.svg?metadataUrl=https%3A%2F%2Frepo1.maven.org%2Fmaven2%2Fio%2Fgithub%2Fwhyisitworking%2Fbokbok%2Fmaven-metadata.xml&label=Maven%20Central&color=c44a1c)](https://central.sonatype.com/artifact/io.github.whyisitworking/bokbok)
[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache--2.0-c44a1c)](LICENSE)

[Swift](#swift) · [Kotlin](#kotlin) · [Rust and C](#rust-and-c) · [Models](#pick-a-model) ·
[Your own voice](#your-own-voice) · [Speed](#speed) · [App guide](docs/apps.md)

</div>

https://github.com/user-attachments/assets/1f6f3213-b68e-46d6-aa35-44c0dd20f425

<p align="center"><i>Turn the sound on. KittenTTS nano, pico and mini, and Kokoro, spoken by Bokbok.</i></p>

<table align="center">
  <tr>
    <td align="center"><h3>118×</h3>faster than real time<br><i>pico, long texts</i></td>
    <td align="center"><h3>13 ms</h3>to compute “Hello there.”<br><i>pico</i></td>
    <td align="center"><h3>6.7×</h3>as fast as ONNX Runtime<br><i>nano, long texts, GPU against CPU</i></td>
    <td align="center"><h3>2.4 MB</h3>of native code on Android<br><i>plus the model</i></td>
  </tr>
</table>

<p align="center"><sub>Speeds from a cool OnePlus 13, on its GPU. <a href="#speed">How they were measured</a></sub></p>

- **Offline.** Once the model is on the phone, it needs no network. The words never have to leave the device.
- **Six models, one library.** From a 55 MB model for quick replies to [Chatterbox](#your-own-voice), which speaks with the
  most expression.
- **Your own voice,** made on the device from 10 to 15 seconds of speech.
- **Every word, as it is heard.** Highlight the text in time with the voice, or make captions.
- **No ML framework.** The engine is written for these models in Rust, with its own Arm kernels and GPU shaders.

## Swift

In Xcode, choose File > Add Package Dependencies and enter `https://github.com/whyisitworking/bokbok`. Or add both lines to
your `Package.swift`:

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

## Kotlin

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

Both examples run on the CPU, which is plenty for nano. The [GPU](docs/apps.md#gpu) is one option away, and the
[app guide](docs/apps.md) covers the rest: models inside the app, long texts, background audio and errors.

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

**Read a whole book.** Text can be any length. The first piece plays while the next ones are computed.

**Invent a voice.** With KittenTTS and Kokoro, mix the voices of a model wherever a voice is asked for. This one is 70 parts
Eleanor and 30 parts Otis:

```swift
try await tts.speak("Nobody else sounds like this.", voice: "eleanor:70+otis:30")
```

<p align="center">
  <img src="docs/images/iphone-14-pro.jpg" height="440" alt="The iOS demo on an iPhone 14 Pro while nano speaks: the word being heard is highlighted">
  &nbsp;&nbsp;
  <img src="docs/images/oneplus-13.jpg" height="440" alt="The Android demo on a OnePlus 13 while nano speaks: the word being heard is highlighted">
</p>

<p align="center"><i>Words light up as they are heard. Both demo apps are here to copy from:
<a href="examples/ios/README.md">iOS</a> and <a href="examples/android/README.md">Android</a>.</i></p>

## Pick a model

**Start with nano.** Move to pico if size matters most, to Kokoro for the widest choice of voices, and to Chatterbox for
expression or your own voice.

| Model | English voices | Files | OnePlus 13, GPU | iPhone 14 Pro, GPU |
|---|---|---|---|---|
| **KittenTTS 2 nano** | 10 | 95 MB | 74× | 49× |
| **KittenTTS 2 pico** | 4 | 55 MB | 118× | 120× |
| **KittenTTS 2 mini** | 11 | 355 MB | 19× | 18× |
| **Kokoro-82M** | 28 | 364 MB | 20× | 18× |
| **[Chatterbox Nano](docs/apps.md#chatterbox-nano)** | 1, and your own | 494 MB | 12 to 13× | 6.7 to 7.9× |
| **[Chatterbox Turbo](docs/apps.md#chatterbox-turbo)** | 1, and your own | 769 MB | 7 to 8.5× | 4.2 to 4.8× |

Times faster than real time. On the OnePlus, all figures are for long texts, the first four in `fast` mode with overlapping
pieces, and Turbo without its watermark. On the iPhone, the first four spoke 12 test texts in standard mode on a cool phone,
and Chatterbox a text of two minutes on a warm one.

On Android, use the GPU for mini, Kokoro and Chatterbox. On an iPhone 14 Pro, the CPU keeps up with all six: nano ran 47
times faster than real time there, Kokoro 9 times, and Turbo 2.4 to 2.8 times for a text of two minutes.
[Voices and file sizes](docs/apps.md#models)

## Your own voice

Chatterbox speaks in a voice that it has heard for a few seconds. The recording becomes a small voice file on the device,
and is sent nowhere.

```swift
// 268 MB, once, and only for making voices
let cloning = try await ChatterboxCloning.download()
try await cloning.makeVoice(samples: samples, sampleRate: 48_000, name: "me", to: url)

try await tts.addVoice(url) // tts is a ChatterboxTTS
try await tts.speak("This is me.", voice: "me")
```

<details>
<summary>The same in Kotlin</summary>

```kotlin
import io.github.whyisitworking.bokbok.download.ChatterboxCloning
import io.github.whyisitworking.bokbok.makeVoice

// 268 MB, once, and only for making voices
val cloning = ChatterboxCloning.download(context)
cloning.makeVoice(samples, sampleRate = 48_000, name = "me", file)

tts.addVoice(file) // tts is a ChatterboxTts
tts.speak("This is me.", voice = "me")
```

</details>

> [!IMPORTANT]
> Only clone your own voice, or one whose speaker agreed. Chatterbox's speech carries a
> [watermark](docs/apps.md#the-watermark) that is hard to hear, unless you switch it off.

It needs a recent phone: an A13 or later on iPhones, and ARMv8.2 with half precision and dot products on Android.
[How to open it, how to record, and its limits](docs/apps.md#chatterbox-nano)

## Speed

Time to make 10 seconds of speech with nano on a OnePlus 13. Shorter is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" width="100%" alt="Time to make 10 seconds of speech. ONNX Runtime, int8 model: 910 ms. Bokbok, standard: 578 ms, fast: 401 ms, fast on the GPU: 190 ms, the same with overlapping pieces: 136 ms.">
</picture>

ONNX Runtime ran KittenML's int8 model on the CPU. On that same CPU, Bokbok is 1.6 times as fast in standard mode and 2.3
times in `fast` mode, with **less than half the memory**. With long texts, the GPU brings it
to 6.7 times, and to 9.5 times with mini.

A minute of speech takes:

| | nano | Kokoro |
|---|---|---|
| OnePlus 13, GPU | **0.8 s** | **3.1 s** |
| iPhone 14 Pro, GPU | **1.2 s** | **3.3 s** |
| Mac with an M5, GPU | **0.2 s** | **0.6 s** |

<details>
<summary><b>How this was measured, and what slows it down</b></summary>

<br>

- Two threads, and cool phones. **A warm phone is slower:** once the OnePlus had heated up, nano fell from 74 to 57 times
  real time on the GPU, and from 17 to 12 times on the CPU in standard mode.
- Working out the pronunciation of the text is not included, for either library.
- The best figures need `fast` mode and a text long enough for overlapping pieces. That mode can shift the length of a
  sound by 25 ms. The iPhone's are from standard mode.
- The [GPU mode](docs/apps.md#gpu) is optional: Vulkan on Android, and Metal with iOS 26 or macOS 26 and an A14, M1
  or later chip.
- Chatterbox slows down with heat too: Nano went from 12 to 13 times real time at 35 °C to 6.4 times at 49 °C.
- No other phone, tablet or Mac has been measured, and neither has battery use.

</details>

[Every device and model, memory, and the raw data](docs/results.md)

## Does it sound like the original?

KittenTTS and Kokoro are checked against the original Python models, from the text to the sound:

- **15,111 of 15,111 texts** are read exactly as by KittenTTS' own code, at every step. For Kokoro it is 15,123 of 15,124
  against its own package, with unknown words guessed in KittenTTS' way and [two other differences left
  aside](docs/results.md#accuracy).
- **Every sound has the same length** as in the original, in 12 test pieces per model, in standard mode on the CPU of the
  iPhone and the Mac.
- **42 hours of speech** came out of eight runs of 5 minutes on a Mac [without a
  crash](benchmarks/mac-m5_endurance_2026-12-24.txt).

Chatterbox is a [design of its own](docs/development.md#chatterbox-nano), and like the original it now and then repeats, drops
or changes a word.

## How it works

```mermaid
flowchart LR
  A[Your text] --> B[Pronunciation] --> C[Text model] --> D[Decoder] --> E[Vocoder] --> F[24 kHz sound]
```

This is the path of KittenTTS and Kokoro. Every step is code in this repository: a port of the original English rules,
hand-written Arm kernels for the CPU, and Vulkan and Metal shaders for the GPU. On iPhones and Macs, Apple's Accelerate does
the heavy work of the CPU. While the GPU works on one piece, the CPU
prepares the next. If the GPU fails halfway, your app gets an error, or the CPU goes on if you allow it.

[The design, and why](docs/development.md#design)

## Quick start

Hear it on a Mac with Apple silicon before you write an app. You need [rustup](https://rustup.rs). This downloads nano, 95
MB, from [Hugging Face](https://huggingface.co/gareeeb/bokbok):

```bash
git clone https://github.com/whyisitworking/bokbok
cd bokbok
scripts/fetch-models.sh nano
cargo build --release
target/release/bokbok-say models/nano "Hello there." hello.wav
afplay hello.wav
```

Add `--voice otis` for another voice.

### Rust and C

In a clone next to your project, add `bokbok = { path = "../bokbok" }` to your dependencies:

```rust
use bokbok::{BokbokTts, Utterance};

let mut tts = BokbokTts::open("../bokbok/models/nano")?; // from the quick start
tts.synthesize("Hello there.")?.write_wav("hello.wav")?;
tts.synthesize(Utterance::new("Good evening.").voice("otis"))?.write_wav("otis.wav")?;
```

For C and the languages that can call it, there is a [small C API](docs/apps.md#c).

## Platforms and limits

| Platform | Tried on |
|---|---|
| Android 8 or later, 64-bit | OnePlus 13 with a Snapdragon 8 Elite |
| iOS 16.4 or later | iPhone 14 Pro |
| macOS 13.3 or later, Apple silicon | M5 |
| Linux on arm64 | Ubuntu 24.04: the Rust tests pass. Not tried on a GPU |

- **English only.**
- **No x86-64 and no Windows.**
- **Young.** This is version 0.3.0. Until 1.0, a minor version can change the API; the [changelog](CHANGELOG.md) says what to
  change.

[All limits](docs/apps.md#limits) · [Other projects that may suit you better](docs/apps.md#related-projects)

## Contributing

Bug reports and pull requests are welcome, above all from phones that are not in the table.
[How to build and test](CONTRIBUTING.md)

## Licence and credits

[Apache-2.0](LICENSE). Apps must also show the [third-party notices](THIRD_PARTY_NOTICES.md), which the packages
[return as a text](docs/apps.md#speaking).

The models and voices are the work of [KittenML](https://github.com/KittenML/KittenTTS),
[hexgrad](https://github.com/hexgrad/kokoro) for Kokoro, and [Resemble AI](https://github.com/resemble-ai/chatterbox) for
Chatterbox. Bokbok is an independent port, not a release of any of them.

*Bokbok* is Bengali for chattering without a stop.
