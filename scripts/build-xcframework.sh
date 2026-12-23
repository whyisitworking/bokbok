#!/bin/sh
# Builds the Rust library for iPhone, iPhone simulator and Mac (all arm64) into
# swift/Artifacts/CKittenOxide.xcframework, where Package.swift looks for it.
set -eu
export PATH="$HOME/.cargo/bin:$PATH"
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)

# The same as in Package.swift.
export IPHONEOS_DEPLOYMENT_TARGET=16.4 MACOSX_DEPLOYMENT_TARGET=13.3

# A target folder of its own: cargo does not notice when only the versions above differ from an earlier build.
target_dir="$root/rust/target/xcframework"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# In a folder named after the module, where the compiler looks too: Xcode copies the headers of all XCFrameworks of
# an app into one place, and two module maps at the top would collide.
mkdir -p "$work/include/CKittenOxide"
cp "$root/engine/include/kitten_tts.h" "$root/swift/CKittenOxide/module.modulemap" "$work/include/CKittenOxide/"

command -v cargo >/dev/null || { echo "error: cargo not found. Install Rust from https://rustup.rs" >&2; exit 1; }
command -v rustup >/dev/null || {
    echo "error: rustup not found. It installs the Rust targets for iPhone: https://rustup.rs" >&2; exit 1
}
set --
for target in aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin; do
    if ! rustup target list --installed | grep -qx "$target"; then
        echo "error: Rust target missing. Run: rustup target add $target" >&2; exit 1
    fi
    cargo rustc --release --lib --crate-type staticlib --target "$target" --manifest-path "$root/rust/Cargo.toml" \
        --target-dir "$target_dir" -- --remap-path-prefix "$HOME=/build" # keeps the builder's name out of messages
    mkdir "$work/$target"
    xcrun strip -S -o "$work/$target/libkitten_oxide.a" "$target_dir/$target/release/libkitten_oxide.a"
    set -- "$@" -library "$work/$target/libkitten_oxide.a" -headers "$work/include"
done

output="$root/swift/Artifacts/CKittenOxide.xcframework"
rm -rf "$output"
xcodebuild -create-xcframework "$@" -output "$output"
# Swift remembers what Package.swift said when there was no library yet.
echo "If Swift still tries to download the library, run: swift package purge-cache"
