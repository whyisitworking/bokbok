# Android demo

A small Jetpack Compose app: choose one of the four models, type a text, pick a voice and a speed, and press Speak. Run it
on the CPU and through Vulkan, and it shows how long each took to compute the speech. While it speaks, it highlights the word that
is heard, and you can pause and resume it. A call, another app that takes the sound, or unplugged headphones pause it too.

<img src="../../docs/images/oneplus-13.jpg" width="260" alt="The demo on a OnePlus 13: 4.18 seconds of speech made in 518 ms on the CPU and 200 ms through Vulkan">

## Run it

You need a 64-bit Arm phone or emulator with Android 8 or later, Android Studio with NDK 29.0.14206865 and CMake, and
[Rust](https://rustup.rs) with its Android target:

```bash
rustup target add aarch64-linux-android
```

Set `ANDROID_HOME`, or write `sdk.dir=…` into `android/local.properties` as well as into the demo's own: Gradle builds the
library from this repository, and looks for the SDK in both places. Then open `examples/android` in Android Studio and
press Run.

The app contains no model. Choosing one, of 55 to 364 MB, downloads it from
[Hugging Face](https://huggingface.co/gareeeb/kitten-oxide). After that it works offline.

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
| [`SpeechModel.kt`](app/src/main/java/com/example/kittendemo/SpeechModel.kt) | Downloads and opens a model, speaks, pauses and stops |
| [`ModelList.kt`](app/src/main/java/com/example/kittendemo/ModelList.kt) | The list of models, and the download |
| [`SpeechScreen.kt`](app/src/main/java/com/example/kittendemo/SpeechScreen.kt) | The screen, and the licences that an app has to show |

Fast mode and Vulkan are chosen when the model is opened, so changing one closes the engine and opens another. If Vulkan
cannot be used, the CPU speaks and the app says why. If Vulkan fails in the middle of a text, the CPU takes over and no
timing is shown.

## Status

This version has run on a OnePlus 13 (Snapdragon 8 Elite) with Android 17, and in emulators with Android 8 and 15, on
2026-12-23. The figures are from the release build on the phone: nano on two threads, 4.17 s of speech, medians of four
runs each, CPU and Vulkan taking turns. The battery was full and the phone at 30 °C. The first speech after opening the
model is not counted.

| Mode | | CPU | Vulkan |
|---|---|---|---|
| Standard | Computing | 185 ms | 122 ms |
| | First audio after | 219 ms | 149 ms |
| | Memory of the app | 178 MB | 230 MB |
| Fast | Computing | 136 ms | 102 ms |
| | First audio after | 165 ms | 131 ms |
| | Memory of the app | 183 MB | 246 MB |

Memory is the highest of three readings (total PSS) while speaking a long text. It covers the whole app, and Vulkan was
measured after the CPU in the same process, so part of its figure may be left over from before.

An earlier version took 513 ms on the CPU and 237 ms through Vulkan in standard mode on the same day. The two were not
measured under the same conditions, so the difference is not a measure of the library's progress. The picture shows that
earlier version.

The phone sets its own clock speed, so expect other numbers on another day. No other phone has been tried.
