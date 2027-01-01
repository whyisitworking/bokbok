# Android demo

A small Jetpack Compose app in black and white, laid out like the [iOS demo](../ios/README.md). Choose one of the six
models in the list, where its row shows the progress of the download. Then type a text, pick a voice and a speed, and
press Speak, the button that stays at the bottom. The word that is heard is highlighted in the text. You can pause the
speech, and a call, another app that takes the sound, or unplugged headphones pause it too.

"Runs on" switches between the CPU and the GPU. Afterwards a card slides in for each, with a large figure for how many
times faster than real time the library was, so you can compare them. "Fast mode" gives up a little accuracy for speed.

Chatterbox Nano and the larger, slower Chatterbox Turbo have their own engine, and other options: no speed, three
methods, and the GPU unless you choose the CPU. They can also speak with your own voice, and a voice made once works
with both: tap "Voice", then "Make a voice from a recording". The app shows a text to read
aloud, and makes the voice on the phone. This needs another download, of 268 MB, and the permission to use the microphone,
which the app asks for when you press Record. Only record your own voice, or one you may use. The recording is only in
memory and gone when the voice is made. The voice stays in the app's private files, outside of backups, until you delete it.

<img src="../../docs/images/oneplus-13.jpg" width="260" alt="The Android demo on a OnePlus 13 while nano speaks: the word being heard is highlighted">

## Run it

You need a 64-bit Arm phone or emulator with Android 8 or later, Android Studio with NDK 29.0.14206865 and CMake, and
[Rust](https://rustup.rs) with its Android target:

```bash
rustup target add aarch64-linux-android
```

Set `ANDROID_HOME`, or write `sdk.dir=…` into `android/local.properties` as well as into the demo's own: Gradle builds the
library from this repository, and looks for the SDK in both places. Then open `examples/android` in Android Studio and
press Run.

The app contains no model. Choosing one, of 55 to 769 MB, downloads it from
[Hugging Face](https://huggingface.co/gareeeb/bokbok). After that it works offline.

To measure speed, use the release build, which is 2.9 MB and shrunk by R8:

```bash
cd examples/android
./gradlew installRelease
```

It is signed with your debug key, which is enough for your own phone.

## Files

The app uses the two [Android libraries](../../android) and nothing else for the speech. Your own app
takes them from Maven Central; here, an `includeBuild` in [`settings.gradle.kts`](settings.gradle.kts) builds them from
this repository.

| File | Contents |
|---|---|
| [`SpeechModel.kt`](app/src/main/java/com/example/bokbokdemo/SpeechModel.kt) | Downloads and opens a model, speaks, pauses and stops |
| [`Speaker.kt`](app/src/main/java/com/example/bokbokdemo/Speaker.kt) | The two engines behind one interface, since the app offers both |
| [`ModelList.kt`](app/src/main/java/com/example/bokbokdemo/ModelList.kt) | The list of models, and the download |
| [`VoicePicker.kt`](app/src/main/java/com/example/bokbokdemo/VoicePicker.kt) | The voices to choose from, and your own to delete |
| [`CloneScreen.kt`](app/src/main/java/com/example/bokbokdemo/CloneScreen.kt) | The screen that makes a voice from a recording |
| [`CloneModel.kt`](app/src/main/java/com/example/bokbokdemo/CloneModel.kt) | What that screen does: download, record, listen, make the voice |
| [`VoiceRecorder.kt`](app/src/main/java/com/example/bokbokdemo/VoiceRecorder.kt) | The microphone, and playing the recording |
| [`SpeechScreen.kt`](app/src/main/java/com/example/bokbokdemo/SpeechScreen.kt) | The screen, and the licences that an app has to show |
| [`Theme.kt`](app/src/main/java/com/example/bokbokdemo/Theme.kt) | The colours, and the cards |

Until you choose a method, it is Balanced for the model's own voice and Original for yours, which is the library's default.

Fast mode, the method and the GPU are chosen when the model is opened, so changing one closes the engine and opens another. The library
reaches the GPU through Vulkan. If that cannot be used, the CPU speaks and the app says why. If it fails in the middle of a
text, the CPU takes over and no new timing is shown.

## Status

This app ran on a OnePlus 13 (Snapdragon 8 Elite) with Android 17, and in emulators with Android 8
and 15, on 2026-12-23. The figures are from the release build on the phone: nano on two threads, 4.17 s of speech,
medians of four runs each, CPU and GPU taking turns. The battery was full and the phone at 30 °C. The first speech after
opening the model is not counted.

| Mode | | CPU | GPU |
|---|---|---|---|
| Standard | Computing | 185 ms | 122 ms |
| | First audio after | 219 ms | 149 ms |
| | Memory of the app | 178 MB | 230 MB |
| Fast | Computing | 136 ms | 102 ms |
| | First audio after | 165 ms | 131 ms |
| | Memory of the app | 183 MB | 246 MB |

Memory is the highest of three readings (total PSS) while speaking a long text. It covers the whole app, and the GPU was
measured after the CPU in the same process, so part of its figure may be left over from before.

The phone sets its own clock speed, so expect other numbers on another day. No other phone has been tried.
