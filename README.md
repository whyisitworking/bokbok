<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/kitten-dark.svg">
  <img src="docs/images/kitten-light.svg" width="640" alt="A sound wave that turns into a kitten">
</picture>

# kitten-oxide

**English text to speech that runs on the phone itself.**<br>
No network, no dependencies, and an optional GPU mode for Android.<br>
Written in Rust, with a C API for Swift and Kotlin.

</div>

```rust
use kitten_oxide::{KittenTts, Utterance};

let mut tts = KittenTts::open("engine/models/nano")?;
tts.synthesize("Hello there.")?.write_wav("hello.wav")?;
tts.synthesize(Utterance::new("Good evening.").voice("otis"))?.write_wav("otis.wav")?;
```

- **Fast:** nano speaks 45 times faster than real time on an iPhone's CPU. On an Android phone it reaches 66 times,
  for long texts on the GPU in `fast` mode, and 17 times on the CPU in standard mode.
- **Quick to answer:** once loaded, nano computes a short "Hello there." in 45 ms on the iPhone and 48 ms on the
  Android phone, or 34 ms there in `fast` mode.
- **Ahead of ONNX Runtime:** on the same Android phone with two threads, nano is 1.6 times as fast on the CPU with
  less than half the memory. In `fast` mode on the GPU it is 4 times as fast with about half.
- **True to the original:** in standard mode on the CPU of both phones, the audio passes our strictest comparison with
  KittenTTS' own PyTorch code. `fast` mode passes a looser one.
- **Small:** the library is 1.4 MB for Android, or 1.6 MB with GPU support. nano's files add 95 MB, pico's 55 MB.
- **Ready for captions:** every word comes with the time it is heard and its place in your text.
- **Private:** everything is computed on the device, so an app needs no network access for it.

It runs four models, all with the same functions:

| Model | English voices | Files | For |
|---|---|---|---|
| [KittenTTS 2](https://github.com/KittenML/KittenTTS) nano | 10 | 95 MB | Most apps |
| KittenTTS 2 pico | 4 | 55 MB | The smallest and fastest |
| KittenTTS 2 mini | 11 | 355 MB | KittenML's largest of the three |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | 28 | 364 MB | The widest choice of voices |

mini and Kokoro need about eight times the computing of nano, so on Android use them with the GPU. There Kokoro spoke 13 times
faster than real time on a warm phone, while the CPU [could barely keep up](docs/results.md#mini-and-kokoro). [Convert them yourself](docs/apps.md#convert-the-models-yourself); only nano and pico are ready to download.

https://github.com/user-attachments/assets/5ab278ff-34da-4d19-90b5-1d3e1a6f2ccd

## Quick start

You need a Mac with Apple silicon and [Rust](https://rustup.rs) 1.90 or later. Clone the repository, then
download nano (95 MB) from [Hugging Face](https://huggingface.co/gareeeb/kitten-oxide):

```bash
git clone https://github.com/whyisitworking/kitten-oxide
cd kitten-oxide
curl -fL --create-dirs --output-dir engine/models --remote-name-all \
  "https://huggingface.co/gareeeb/kitten-oxide/resolve/main/tts/{nano.ktw,nano_en.ktv,en_frontend.ktf}"
```

Then build and speak:

```bash
cargo build --release --manifest-path rust/Cargo.toml
rust/target/release/kitten-say engine/models/nano "Hello there." hello.wav
afplay hello.wav
```

## Use it in an app

- **Swift:** start from the [iOS demo](examples/ios/README.md).
- **Kotlin:** start from the [Android demo](examples/android/README.md).
- **C:** follow the [app guide](docs/apps.md).
- **Rust:** add `kitten-oxide = { path = "../kitten-oxide/rust" }` to your dependencies.

## Speed

Time to make 10 seconds of speech with nano on a Snapdragon 8 Elite, with two threads. Shorter is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <img src="docs/images/speed-light.svg" width="100%" alt="Time to make 10 seconds of speech. ONNX Runtime, int8 model: 908 ms. kitten-oxide, standard: 578 ms, fast: 399 ms, fast on the GPU: 223 ms.">
</picture>

| Times faster than real time, 2 threads | nano | pico |
|---|---|---|
| Snapdragon 8 Elite, standard | 17× | 38× |
| Snapdragon 8 Elite, `fast` | 25× | 49× |
| Snapdragon 8 Elite, `fast` on the GPU | 45× | 77× |
| The same, for long texts in overlapping pieces | 66× | 107× |
| iPhone 14 Pro, standard | 45× | 86× |

`fast` mode can shift the length of a sound by 25 ms. The [GPU mode](docs/apps.md#gpu) is optional and uses Vulkan. These
are the only two phones measured, and the time to turn text into sounds is not included.
[How this was measured, with memory and accuracy](docs/results.md)

## Platforms

| Platform | Status |
|---|---|
| Android 8 or later | Tested on a OnePlus with a Snapdragon 8 Elite |
| iOS 16.4 or later | Tested on an iPhone 14 Pro |
| macOS on Apple silicon | Tested on an M5 |
| Linux on arm64 | Expected to work, untested |

x86-64 and Windows are not supported. This is version 0.1.0, unreleased. See the [limits](docs/apps.md#limits).

## Licence

[Apache-2.0](LICENSE). Apps must also ship the [third-party notices](engine/THIRD_PARTY_NOTICES.md).

The models and voices are by [KittenML](https://github.com/KittenML/KittenTTS) and, for Kokoro,
[hexgrad](https://github.com/hexgrad/kokoro). This is an independent port, not a release of either. There are [other Rust ports](docs/apps.md#related-projects) too.
