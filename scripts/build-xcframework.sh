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

api=$(grep -oE 'kt_[a-z0-9_]+\(' "$root/engine/include/kitten_tts.h" | sed 's/^/_/; s/($//' | LC_ALL=C sort -u)
printf '%s\n' "$api" > "$work/api"

# slice <Rust target> <the linker's name of the platform> <SDK> <oldest version of the system>
slice() {
    if ! rustup target list --installed | grep -qx "$1"; then
        echo "error: Rust target missing. Run: rustup target add $1" >&2; exit 1
    fi
    cargo rustc --release --lib --crate-type staticlib --target "$1" --manifest-path "$root/rust/Cargo.toml" \
        --target-dir "$target_dir" -- --remap-path-prefix "$HOME=/build" # keeps the builder's name out of messages
    mkdir "$work/$1"
    # Links the library with the parts of Rust that it needs into one object that shows the C API only. Otherwise an app
    # could not contain a second library made with Rust: both would bring the same symbols. -S leaves out what is for
    # debuggers. The hooks for tests are not in the header, and so not in the list.
    xcrun --sdk "$3" ld -r -arch arm64 -platform_version "$2" "$4" "$(xcrun --sdk "$3" --show-sdk-version)" -S \
        -exported_symbols_list "$work/api" -u _kt_last_error "$target_dir/$1/release/libkitten_oxide.a" -o "$work/$1/kitten_oxide.o"
    xcrun libtool -static -o "$work/$1/libkitten_oxide.a" "$work/$1/kitten_oxide.o"

    symbols=$(xcrun nm -gU "$work/$1/libkitten_oxide.a" | awk 'NF == 3 { print $3 }' | LC_ALL=C sort)
    [ -n "$symbols" ] && [ "$symbols" = "$api" ] || {
        echo "error: the library for $1 should show the functions of kitten_tts.h and nothing else, and shows:
$symbols" >&2; exit 1
    }
}
slice aarch64-apple-ios ios iphoneos "$IPHONEOS_DEPLOYMENT_TARGET"
slice aarch64-apple-ios-sim ios-simulator iphonesimulator "$IPHONEOS_DEPLOYMENT_TARGET"
slice aarch64-apple-darwin macos macosx "$MACOSX_DEPLOYMENT_TARGET"

set --
for target in aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin; do
    set -- "$@" -library "$work/$target/libkitten_oxide.a" -headers "$work/include"
done

output="$root/swift/Artifacts/CKittenOxide.xcframework"
rm -rf "$output"
xcodebuild -create-xcframework "$@" -output "$output"
# Swift remembers what Package.swift said when there was no library yet.
echo "If Swift still tries to download the library, run: swift package purge-cache"
