#!/bin/sh
# Run by Xcode before it compiles the app: builds the Rust library for the device or simulator at hand, and copies
# the model files and licence texts into the app.
set -eu
export PATH="$HOME/.cargo/bin:$PATH"
root="$SRCROOT/../.."

case "$PLATFORM_NAME" in
    iphoneos) target=aarch64-apple-ios ;;
    iphonesimulator) target=aarch64-apple-ios-sim ;;
    *) echo "error: unsupported platform $PLATFORM_NAME"; exit 1 ;;
esac

command -v cargo >/dev/null || { echo "error: cargo not found. Install Rust from https://rustup.rs"; exit 1; }
if ! rustup target list --installed | grep -qx "$target"; then
    echo "error: Rust target missing. Run: rustup target add $target"; exit 1
fi
cargo rustc --release --lib --crate-type staticlib --target "$target" --manifest-path "$root/rust/Cargo.toml" \
    --target-dir "$root/rust/target"
mkdir -p "$DERIVED_FILE_DIR"
cp "$root/rust/target/$target/release/libkitten_oxide.a" "$DERIVED_FILE_DIR/"

resources="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
mkdir -p "$resources/Licences"
for file in nano.ktw nano_en.ktv en_frontend.ktf; do
    if [ ! -f "$root/engine/models/$file" ]; then
        echo "error: engine/models/$file is missing. Download it as the quick start in README.md shows."; exit 1
    fi
    cp "$root/engine/models/$file" "$resources/"
done
cp "$root/engine/THIRD_PARTY_NOTICES.md" "$root"/engine/licenses/*.txt "$resources/Licences/"
cp "$root/LICENSE" "$resources/Licences/Apache-2.0-kitten-oxide.txt"
