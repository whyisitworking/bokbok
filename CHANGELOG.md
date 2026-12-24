# Changelog

All notable changes. Until 1.0, a new minor version (0.x) can change the API; what to change in your app is then written
here.

## 0.1.0, not released yet

The first release.

- English text to speech on the device, with the models KittenTTS 2 pico, nano and mini, and Kokoro.
- A Swift package for iOS and macOS, and Kotlin packages for Android: speaking, pausing, streaming, saving as
  WAV, the time of each word, downloading the models.
- Mixing voices into new ones, like `"af_heart:70+am_adam:30"`.
- A Rust library and a C API.
- Optional GPU mode: Vulkan on Android, Metal on Macs (Rust and C only).
