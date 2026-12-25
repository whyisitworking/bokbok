# Contributing

Bug reports and pull requests are welcome. For anything larger than a fix, please open an issue first, so that we can agree
on the direction before you spend time on it.

**A word is read wrongly?** The text front end follows the one of KittenTTS on purpose. Check whether the original reads it
the same way, and say so in the issue.

## Building and testing

You need a computer with a 64-bit Arm processor and [rustup](https://rustup.rs), which installs the right version of Rust by
itself. The tests need the model files:

```bash
scripts/fetch-models.sh # 795 MB
```

| Part | Tests |
|---|---|
| Rust | `cargo test --release` |
| Swift, on a Mac | `scripts/build-xcframework.sh`, then `BB_MODELS="$PWD/models" swift test` |
| Android, without a device | `cd android && ./gradlew testDebugUnitTest lint` |
| Android, on an emulator or a phone | `cd android && ./gradlew connectedDebugAndroidTest` |

Swift also needs the Rust targets of iPhones and Macs:
`rustup target add aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin`. Android needs a JDK (tested with 25), the
Android SDK with NDK 29.0.14206865 and CMake 3.22.1, and `rustup target add aarch64-linux-android`.

On a machine without a sound output, set `BB_NO_SOUND=1` for the Swift tests. It skips those that play something.

[Working on the library](docs/development.md) describes its structure, its design and its GPU tests, and
[reference](reference/README.md) how it is compared with the original models.

## Pull requests

- Add a test that fails without your change.
- `cargo fmt` and `cargo clippy --all-targets -- -D warnings` must pass, and so must `scripts/check-copies.sh` if you change a version or a model file.
- If you change the public API of the Swift or the Kotlin package, change the other one and
  [the app guide](docs/apps.md) too.
- Changes to the sound need the comparison with the original; say in the pull request what it showed.

By contributing, you agree that your work is under the [Apache License 2.0](LICENSE), like the rest.
