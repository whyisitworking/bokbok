<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/kitten-dark.svg">
  <img src="docs/images/kitten-light.svg" width="640" alt="A sound wave that turns into a kitten">
</picture>

# kitten-oxide

**English text to speech that runs on the phone itself.**<br>
No network, no dependencies, and an optional GPU mode for Android.<br>
Written in Rust, with a C API for Swift and Kotlin.

Listen: [Eleanor](docs/audio/nano-eleanor.mp3) · [Otis](docs/audio/nano-otis-numbers.mp3) · [Grace](docs/audio/nano-grace-read.mp3) · [Eleanor on pico](docs/audio/pico-eleanor.mp3)

</div>

```rust
use kitten_oxide::{KittenTts, Utterance};

let mut tts = KittenTts::open("engine/models/nano")?;
tts.synthesize("Hello there.")?.write_wav("hello.wav")?;
tts.synthesize(Utterance::new("Good evening.").voice("otis"))?.write_wav("otis.wav")?;
```

It runs [KittenTTS 2](https://github.com/KittenML/KittenTTS) nano, with ten voices, and the smaller pico, with four.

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
- **Kotlin and C:** follow the [app guide](docs/apps.md).
- **Rust:** add `kitten-oxide = { path = "../kitten-oxide/rust" }` to your dependencies.

## Speed

nano speaks about 15 times faster than real time on a Snapdragon 8 Elite and 39 times on an iPhone 14 Pro, with two
threads on the CPU. [How that was measured, and how closely it matches the original](docs/results.md)

On Android, the optional [GPU mode](docs/apps.md#gpu) uses Vulkan. Side by side on the Snapdragon phone, it was about
twice as fast as the CPU. That is the only phone it has been tested on.

## Platforms

| Platform | Status |
|---|---|
| Android 8 or later | Tested on a OnePlus with a Snapdragon 8 Elite |
| iOS 16.4 or later | Runs on an iPhone 14 Pro; accuracy checked in the simulator only |
| macOS on Apple silicon | Tested on an M5 |
| Linux on arm64 | Expected to work, untested |

x86-64 and Windows are not supported. This is version 0.1.0, unreleased. See the [limits](docs/apps.md#limits).

## Licence

[Apache-2.0](LICENSE). Apps must also ship the [third-party notices](engine/THIRD_PARTY_NOTICES.md).

The models and voices are by [KittenML](https://github.com/KittenML/KittenTTS). This is an independent port, not a
KittenML release. There are [other Rust ports](docs/apps.md#related-projects) too.
