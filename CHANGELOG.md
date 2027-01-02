# Changelog

All notable changes. Until 1.0, a new minor version (0.x) can change the API; what to change in your app is then written
here.

## 0.3.0, 2027-01-02

- Swift: `BokbokTTS` can use the GPU, with `accelerator: .gpu`. It needs iOS 26 or macOS 26, and an A14, M1 or later chip.
  The default is still the CPU, and the CPU takes over only with `cpuFallback: true`. `use(_:)` changes it at any time. On
  an iPhone 14 Pro, Kokoro and mini ran about twice as fast. See the [app guide](docs/apps.md#on-iphones-and-macs).
- Swift: `ChatterboxTTS` can use the GPU in the same way. On an iPhone 14 Pro, Nano ran about 1.9 times as fast, and Turbo 1.7
  times. In C and Rust, build with `--features chatterbox,metal`.
- C: `bb_chatterbox_set_accelerator` no longer ends the current text, which goes on with the new accelerator.
- Swift: a new error, `BokbokError.acceleratorFailed`.
- Swift: the library adds about 0.2 MB more to an app, also to one that does not use the GPU.
- C and Rust: `--features metal` works for iPhones and iPads too.
- Chatterbox Turbo, a larger model beside Chatterbox Nano: `ChatterboxModel.TURBO` in Kotlin, `.turbo` in Swift, and the
  files `chatterbox_turbo.ktw` and `.cbv` in C and Rust. A download of 769 MB. Its language part does 3.4 times the
  work, so it is about half as fast. Voice files work with both models.
- `deleteDownload` of either Chatterbox model deletes what was prepared of voices for both. It is computed again.
- `removeVoice` deletes what either Chatterbox model computed from the voice. After the update, each voice is prepared once
  more.

## 0.2.0, 2027-01-01

- Android: Chatterbox Nano, a second engine that speaks with more expression, as `ChatterboxTts` and `ChatterboxModel`. It
  has a download of its own, of 494 MB. Its speech carries a watermark, which can be switched off.
- C and Rust: the same engine, with `--features chatterbox`. `bokbok_chatterbox.h` is its header.
- Chatterbox Nano speaks with your own voice: a recording of more than 5 seconds becomes a voice file, on the device. It
  needs one more download, of 268 MB. See the [app guide](docs/apps.md#your-own-voice).
- Swift: Chatterbox Nano, as `ChatterboxTTS` and `ChatterboxModel`, on the CPU. For iPhones with an A13 or later, and Macs.
- Chatterbox Nano: a seed, and settings for how freely it chooses. The defaults are as before.
- Chatterbox Nano: the default method depends on the voice: `BALANCED` for the model's own, as before, and `ORIGINAL` for
  added ones, which is truer to the person.
- Swift: the library adds about 0.6 MB more to an app, also to one that does not use Chatterbox Nano.
- Android: the native library has grown from 1.6 to 2.4 MB, also for apps that do not use Chatterbox Nano.
- Kotlin: `UnsupportedDevice` says what the device lacks.
- Your app now decides what happens if the GPU cannot be used or fails. Before, the CPU took over by itself. Now that is an
  error, `BokbokException.AcceleratorFailed` in Kotlin, unless you allow it. **To keep the old behaviour,** add
  `cpuFallback = true` to `BokbokTts.open`, `.cpu_fallback(true)` in Rust, or call `bb_tts_set_cpu_fallback` in C. With
  Rust's `Synthesizer`, it is `set_cpu_fallback(true)`. Apps that do not ask for the GPU need no change.
- Kotlin: code that was compiled against 0.1.0 has to be compiled again, as `BokbokTts.open` has a new parameter.
- C: the functions for running the network without the front end moved to a header of their own, `bokbok_lowlevel.h`.
- C: functions that nothing used are gone: `bb_frontend_*`, `bb_ctx_get_accelerator`, `bb_ctx_get_precision`,
  `bb_ctx_pin`, `bb_ctx_set_accelerator`, `bb_ctx_trim`, `bb_profile` and `bb_voices_count`. Rust still has all of it.
- C: `bb_ctx_new` uses 2 threads by default, like `bb_tts_open`, and no longer 4.
- Kotlin: a failure in the middle of a text can no longer be taken for its end.
- Swift: error messages no longer begin with the library's name.

## 0.1.0, 2026-12-25

The first release.

- English text to speech on the device, with the models KittenTTS 2 pico, nano and mini, and Kokoro.
- A Swift package for iOS and macOS, and Kotlin packages for Android: speaking, pausing, streaming, saving as
  WAV, the time of each word, downloading the models.
- Mixing voices into new ones, like `"af_heart:70+am_adam:30"`.
- A Rust library and a C API.
- Optional GPU mode: Vulkan on Android, Metal on Macs (Rust and C only).
