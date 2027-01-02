# iOS demo

A small SwiftUI app in black and white, laid out like the [Android demo](../android/README.md). Choose one of the five
models in the list, where its row shows the progress of the download. Then type a text, pick a voice and a speed, and
press Speak, the button that stays at the bottom. The word that is heard is highlighted in the text. Afterwards a card
slides in, with a large figure for how many times faster than real time the library was. You can pause the speech, and a
call or unplugged headphones pause it too.

The switch "GPU" has the GPU do the heavy work, from iOS 26 and the A14 on; Chatterbox Nano stays on the CPU. iOS allows no
app to use the GPU in the background, so the demo changes to the CPU there, and back when it returns. There is no switch for
fast mode, because it makes no difference on the CPU of Apple devices.

Chatterbox Nano is in the list where the chip can compute it, from the A13 on. It has one speed, and can speak with your own
voice: "Make a voice from a recording" shows a text to read aloud, and turns what it hears into a voice, on the device. That
needs one more download, of 268 MB. The recording is only ever in memory, and is dropped once the voice is made. The voice
file stays in the app's own folder, without a backup, until you delete it where you choose the voice.

<img src="../../docs/images/iphone-14-pro.jpg" width="260" alt="The iOS demo on an iPhone 14 Pro while nano speaks: the word being heard is highlighted">

## Run it

You need a Mac with Apple silicon and Xcode 16 or later (tested with 27.3). Open the project:

```bash
open examples/ios/BokbokDemo.xcodeproj
```

Pick a simulator and press Run. The app contains no model. Choosing one, of 55 to 494 MB, downloads it from
[Hugging Face](https://huggingface.co/gareeeb/bokbok). After that it works offline.

For an iPhone, choose your team under Signing & Capabilities and change the bundle identifier `com.example.BokbokDemo`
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
| [`SpeechModel.swift`](BokbokDemo/SpeechModel.swift) | Downloads and opens a model, speaks, pauses and stops |
| [`DemoModel.swift`](BokbokDemo/DemoModel.swift) | What the app needs of the two engines, KittenTTS with Kokoro and Chatterbox Nano |
| [`ModelList.swift`](BokbokDemo/ModelList.swift) | The list of models, and the download |
| [`CloneView.swift`](BokbokDemo/CloneView.swift) | Making a voice from a recording |
| [`VoiceRecorder.swift`](BokbokDemo/VoiceRecorder.swift) | The microphone, and listening to the recording |
| [`OwnVoices.swift`](BokbokDemo/OwnVoices.swift) | Where the voices are that were made here |
| [`VoicePicker.swift`](BokbokDemo/VoicePicker.swift) | The voices to choose from |
| [`ContentView.swift`](BokbokDemo/ContentView.swift) | The screen, and the licences that an app has to show |

## Status

The package that this demo uses ran on an iPhone 14 Pro on 2026-12-24, in a test app, with the four models of KittenTTS
and Kokoro. Pause and Resume worked, speech went on with the screen locked, and a call paused it. A download that was
cancelled went on where it had stopped. Not tried: headphones that disconnect, and music from another app. On
2027-01-01, the demo itself made a voice from a recording on that iPhone, and spoke with it. [How fast it was](../../docs/results.md#iphone)
