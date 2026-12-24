# iOS demo

A small SwiftUI app: choose one of the four models, type a text, pick a voice and a speed, and press Speak. You can
pause it, and a call or unplugged headphones pause it too. It shows each word as it is heard, and how long the library
took to compute the speech.

<img src="../../docs/images/iphone-14-pro.jpg" width="260" alt="The demo on an iPhone 14 Pro: 3.58 seconds of speech made in 82 ms">

## Run it

You need a Mac with Apple silicon and Xcode 16 or later (tested with 27.3). Open the project:

```bash
open examples/ios/KittenDemo.xcodeproj
```

Pick a simulator and press Run. The app contains no model. Choosing one, of 55 to 364 MB, downloads it from
[Hugging Face](https://huggingface.co/gareeeb/kitten-oxide). After that it works offline.

For an iPhone, choose your team under Signing & Capabilities and change the bundle identifier `com.example.KittenDemo`
to one of your own. The scheme runs the Release build, which is the one to measure.

### With your own build of the library

The demo uses the library of the latest release. To change the Rust code, you also need [Rust](https://rustup.rs). Build
the library before you open the project, and again after each change:

```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin
scripts/build-xcframework.sh
```

If Xcode had the project open before, it may keep the released library. Choose File > Packages > Reset Package Caches, or
run `swift package purge-cache` in the root of the repository.

## Files

The app uses the Swift package in the [root of the repository](../../Package.swift) and nothing else.

| File | Contents |
|---|---|
| [`SpeechModel.swift`](KittenDemo/SpeechModel.swift) | Downloads and opens a model, speaks, pauses and stops |
| [`ContentView.swift`](KittenDemo/ContentView.swift) | The screen, and the licences that an app has to show |

## Status

The release build ran on an iPhone 14 Pro on 2026-12-23, with nano. It made short speech 41 to 51 times faster than real
time (17 times on the very first run) and 67 s of speech about 45 times; a download cancelled at 20 MB went on from the same
byte, and Stop silenced it at once. Not tried: Pause, a call, headphones that disconnect, and music from another
app. The picture is from the version before it.
