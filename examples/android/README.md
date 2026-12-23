# Android demo

A small Jetpack Compose app: type a text, pick one of nano's ten voices and a speed, and press Speak. Run it on the CPU
and through Vulkan, and it shows how long each took to compute the speech.

<img src="../../docs/images/oneplus-13.jpg" width="260" alt="The demo on a OnePlus 13: 4.18 seconds of speech made in 518 ms on the CPU and 200 ms through Vulkan">

## Run it

You need a 64-bit Arm phone with Android 8 or later, Android Studio with NDK 29.0.14206865 and CMake, and the model files
from the [quick start](../../README.md#quick-start). Then add Rust's Android target:

```bash
rustup target add aarch64-linux-android
```

Open `examples/android` in Android Studio and press Run. Gradle builds the Rust library itself, with `--features vulkan`,
and copies the model files and licence texts into the app, which comes to 105 MB.

To measure speed, use the release build, and set `JAVA_HOME` and `ANDROID_HOME` if Gradle asks for them:

```bash
cd examples/android
./gradlew installRelease
```

It is signed with your debug key, which is enough for your own phone.

## Files

| File | Contents |
|---|---|
| [`KittenTts.kt`](app/src/main/java/com/example/kittendemo/KittenTts.kt), [`kitten_jni.c`](app/src/main/cpp/kitten_jni.c) | The C API wrapped in a Kotlin class with coroutines. Copy these into your own app, and change the package name in the C functions |
| [`AudioPlayer.kt`](app/src/main/java/com/example/kittendemo/AudioPlayer.kt) | Plays pieces as they arrive, with `AudioTrack` and audio focus |
| [`SpeechModel.kt`](app/src/main/java/com/example/kittendemo/SpeechModel.kt), [`SpeechScreen.kt`](app/src/main/java/com/example/kittendemo/SpeechScreen.kt) | The app's state and screen. The model also unpacks the model files, because the library opens them by path |
| [`app/build.gradle.kts`](app/build.gradle.kts) | Builds the library and gathers the files |

The app asks for no permissions, so it has no network access either.

If Vulkan cannot be used, the CPU speaks and the app says why. If Vulkan fails in the middle of a text, the CPU takes over
and no timing is shown.

## Status

Run on a OnePlus 13 (Snapdragon 8 Elite) with Android 17 on 2026-12-23. Release build, nano on two threads, 4.18 s of
speech, medians of four runs each, taking turns:

| Mode | CPU | Vulkan |
|---|---|---|
| Standard | 513 ms | 237 ms |
| Fast | 339 ms | 152 ms |

The phone sets its own clock speed, so expect other numbers on another day. No other phone has been tried.
