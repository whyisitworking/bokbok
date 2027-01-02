#!/bin/sh
# Builds the Rust library for iPhone, iPhone simulator and Mac (all arm64) into
# swift/Artifacts/CBokbok.xcframework, where Package.swift looks for it.
set -eu
export PATH="$HOME/.cargo/bin:$PATH"
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)

# The same as in Package.swift.
export IPHONEOS_DEPLOYMENT_TARGET=16.4 MACOSX_DEPLOYMENT_TARGET=13.3

# A target folder of its own: cargo does not notice when only the versions above differ from an earlier build.
target_dir="$root/target/xcframework"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# Keeps the builder's name out of messages, also those of the packages that the library uses.
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$HOME=/build"

# In a folder named after the module, where the compiler looks too: Xcode copies the headers of all XCFrameworks of
# an app into one place, and two module maps at the top would collide.
mkdir -p "$work/include/CBokbok"
cp "$root/include/bokbok.h" "$root/include/bokbok_chatterbox.h" "$root/swift/CBokbok/module.modulemap" \
    "$work/include/CBokbok/"

command -v cargo >/dev/null || { echo "error: cargo not found. Install Rust from https://rustup.rs" >&2; exit 1; }
command -v rustup >/dev/null || {
    echo "error: rustup not found. It installs the Rust targets for iPhone: https://rustup.rs" >&2; exit 1
}

api=$(cat "$work"/include/CBokbok/*.h | grep -oE 'bb_[a-z0-9_]+\(' | sed 's/^/_/; s/($//' | LC_ALL=C sort -u)
printf '%s\n' "$api" > "$work/api"

# slice <Rust target> <the linker's name of the platform> <SDK> <oldest version of the system>
slice() {
    if ! rustup target list --installed | grep -qx "$1"; then
        echo "error: Rust target missing. Run: rustup target add $1" >&2; exit 1
    fi
    cargo rustc --release --locked --lib --crate-type staticlib --features chatterbox,metal --target "$1" \
        --manifest-path "$root/Cargo.toml" --target-dir "$target_dir"
    mkdir "$work/$1"
    # Links the library with the parts of Rust that it needs into one object that shows the C API only. Otherwise an app
    # could not contain a second library made with Rust: both would bring the same symbols. -S leaves out what is for
    # debuggers.
    xcrun --sdk "$3" ld -r -arch arm64 -platform_version "$2" "$4" "$(xcrun --sdk "$3" --show-sdk-version)" -S \
        -exported_symbols_list "$work/api" -u _bb_last_error "$target_dir/$1/release/libbokbok.a" -o "$work/$1/bokbok.o"
    xcrun libtool -static -o "$work/$1/libbokbok.a" "$work/$1/bokbok.o"

    # Without the bitcode in Rust's standard library, which can be too new for this Xcode's nm. The linker ignores it.
    symbols=$(xcrun nm --no-llvm-bc -gU "$work/$1/libbokbok.a" | awk 'NF == 3 { print $3 }' | LC_ALL=C sort)
    ! grep -aqF "$HOME/" "$work/$1/libbokbok.a" || {
        echo "error: the library for $1 contains the path $HOME" >&2; exit 1
    }
    [ -n "$symbols" ] && [ "$symbols" = "$api" ] || {
        echo "error: the library for $1 should show the functions of the two headers and nothing else, and shows:
$symbols" >&2; exit 1
    }
}
slice aarch64-apple-ios ios iphoneos "$IPHONEOS_DEPLOYMENT_TARGET"
slice aarch64-apple-ios-sim ios-simulator iphonesimulator "$IPHONEOS_DEPLOYMENT_TARGET"
slice aarch64-apple-darwin macos macosx "$MACOSX_DEPLOYMENT_TARGET"

set --
for target in aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin; do
    set -- "$@" -library "$work/$target/libbokbok.a" -headers "$work/include"
done

output="$root/swift/Artifacts/CBokbok.xcframework"
rm -rf "$output"
xcodebuild -create-xcframework "$@" -output "$output"
# Swift remembers what Package.swift said when there was no library yet.
echo "If Swift still tries to download the library, run: swift package purge-cache"
