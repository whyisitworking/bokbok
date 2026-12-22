# iOS demo

A small SwiftUI app: type a text, pick one of nano's ten voices and a speed, and press Speak. It shows how long the
library took to compute the speech.

<img src="../../docs/images/iphone-14-pro.jpg" width="260" alt="The demo on an iPhone 14 Pro: 3.58 seconds of speech made in 82 ms">

## Run it

You need a Mac with Apple silicon, Xcode 16 or later (tested with 27.3), and the model files from the
[quick start](../../README.md#quick-start). Then add Rust's iOS targets and open the project:

```bash
rustup target add aarch64-apple-ios aarch64-apple-ios-sim
open examples/ios/KittenDemo.xcodeproj
```

Pick a simulator and press Run. Xcode builds the Rust library itself, through [`build-library.sh`](build-library.sh),
and copies the model files and licence texts into the app, which comes to 93 MB.

For an iPhone, choose your team under Signing & Capabilities and change the bundle identifier `com.example.KittenDemo`
to one of your own. To measure speed, also set the scheme's build configuration to Release.

## Files

| File | Contents |
|---|---|
| [`KittenTTS.swift`](KittenDemo/KittenTTS.swift) | The C API wrapped in a Swift actor. Copy this into your own app |
| [`AudioPlayer.swift`](KittenDemo/AudioPlayer.swift) | Plays chunks as they arrive, with `AVAudioEngine` |
| [`SpeechModel.swift`](KittenDemo/SpeechModel.swift), [`ContentView.swift`](KittenDemo/ContentView.swift) | The app's state and screen |
| [`module.modulemap`](CKittenTTS/module.modulemap) | Makes the C header importable from Swift |

## Status

Run on an iPhone 14 Pro and in the iOS 26.4 simulator on 2026-12-23. The Release build on the iPhone, with iOS 27.2.1,
showed:

| Speech | Computing | First audio after | Faster than real time |
|---|---|---|---|
| 3.58 s | 82 ms | 82 ms | 43.7× |
| 78.48 s | 1,995 ms | 444 ms | 39.3× |

Each row is one reading, not a benchmark. A simulator uses the Mac's processor, so its timings say nothing about a phone.
