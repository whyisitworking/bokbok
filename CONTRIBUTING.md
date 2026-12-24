# Contributing

Bug reports and pull requests are welcome. For anything larger than a fix, please open an issue first, so that we can agree
on the direction before you spend time on it.

**A word is read wrongly?** The text front end follows the one of KittenTTS on purpose. Check whether the original reads it
the same way, and say so in the issue.

## Building and testing

You need a computer with a 64-bit Arm processor. The tests need the model files:

```bash
scripts/fetch-models.sh # 760 MB
```

| Part | Tests |
|---|---|
| Rust | `KT_REQUIRE_MODELS=1 cargo test --release --manifest-path rust/Cargo.toml` |
| Swift, on a Mac | `scripts/build-xcframework.sh`, then `KT_MODELS="$PWD/engine/models" swift test` |
| Android, without a device | `cd android && ./gradlew testDebugUnitTest lint` |
| Android, on an emulator or a phone | `cd android && ./gradlew connectedDebugAndroidTest` |

On a machine without a sound output, set `KT_NO_SOUND=1` for the Swift tests. It skips those that play something.

[rust/README.md](rust/README.md) describes the structure of the library and its GPU tests, and
[engine/README.md](engine/README.md) how its sound is compared with the original models.

## Pull requests

- Add a test that fails without your change.
- `cargo fmt` and `cargo clippy --all-targets -- -D warnings` must pass.
- If you change the public API of the Swift or the Kotlin package, change the other one and
  [the app guide](docs/apps.md) too.
- Changes to the sound need the comparison with the original; say in the pull request what it showed.

By contributing, you agree that your work is under the [Apache License 2.0](LICENSE), like the rest.
