# Android demo

A small Jetpack Compose app: type a text, pick one of nano's ten voices and a speed, and press Speak. Run it on the CPU
and through Vulkan, and it shows how long each took to compute the speech.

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

The app contains no model: it offers to download nano, 95 MB, from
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
| [`SpeechModel.kt`](app/src/main/java/com/example/kittendemo/SpeechModel.kt) | Downloads and opens the model, speaks and stops |
| [`SpeechScreen.kt`](app/src/main/java/com/example/kittendemo/SpeechScreen.kt) | The screen, and the licences that an app has to show |

Fast mode and Vulkan are chosen when the model is opened, so changing one closes the engine and opens another. If Vulkan
cannot be used, the CPU speaks and the app says why. If Vulkan fails in the middle of a text, the CPU takes over and no
timing is shown.

## Status

This version has run in emulators with Android 8 and 15, on 2026-12-23, but not yet on a phone. The emulators have no GPU
that the library can use. The picture and the timings are from the version before it, which had its own copy of the
Kotlin code and a library built without full link-time optimisation: its release build on a OnePlus 13 (Snapdragon 8
Elite) with Android 17, the same day. nano on two threads, 4.18 s of speech, medians of four runs each, taking turns:

| Mode | CPU | Vulkan |
|---|---|---|
| Standard | 513 ms | 237 ms |
| Fast | 339 ms | 152 ms |

The phone sets its own clock speed, so expect other numbers on another day. No other phone has been tried.
