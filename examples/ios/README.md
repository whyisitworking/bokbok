# iOS demo

A small SwiftUI app: type a text, pick one of nano's ten voices and a speed, and press Speak. It shows how long the
library took to compute the speech.

<img src="../../docs/images/iphone-14-pro.jpg" width="260" alt="The demo on an iPhone 14 Pro: 3.58 seconds of speech made in 82 ms">

## Run it

You need a Mac with Apple silicon and Xcode 16 or later (tested with 27.3). Open the project:

```bash
open examples/ios/KittenDemo.xcodeproj
```

Pick a simulator and press Run. The app contains no model: it offers to download nano, 95 MB, from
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
| [`SpeechModel.swift`](KittenDemo/SpeechModel.swift) | Downloads and opens the model, speaks and stops |
| [`ContentView.swift`](KittenDemo/ContentView.swift) | The screen, and the licences that an app has to show |

## Status

This version has run in the iOS 26.4 simulator, on 2026-12-23, but not yet on an iPhone. The timings are from the version
before it, which called the C API without the package: its Release build on an iPhone 14 Pro with iOS 27.2.1, the same day.

| Speech | Computing | First audio after | Faster than real time |
|---|---|---|---|
| 3.58 s | 82 ms | 82 ms | 43.7× |
| 78.48 s | 1,995 ms | 444 ms | 39.3× |

Each row is one reading, not a benchmark. A simulator uses the Mac's processor, so its timings say nothing about a phone.
