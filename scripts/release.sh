#!/bin/sh
# Prepares a release: tests the library, puts the files for Swift and Android in dist/, and writes the address and
# checksum of the Swift library into Package.swift. Publishes, tags and commits nothing: that is up to you, and the end
# says how.
set -eu
export PATH="$HOME/.cargo/bin:$PATH"
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"

fail() {
    echo "error: $*" >&2
    exit 1
}

[ $# -eq 1 ] || { echo "usage: $0 <version>, such as 0.1.0" >&2; exit 2; }
version=$1

# What could make the release wrong, before anything takes long.

[ -z "$(git status --porcelain)" ] || {
    git status --short >&2
    fail "there are changes that are not committed. Commit or undo them, then run this again"
}

cargo_version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml)
[ "$cargo_version" = "$version" ] || fail "Cargo.toml has version $cargo_version, not $version. Change one of them"
scripts/check-copies.sh
scripts/make-licences.sh --check
! grep -qE "^turbo-revision 0*$" scripts/models.txt || fail "Chatterbox Turbo has not been uploaded yet: upload its
files, then name their revision, sizes and sums in scripts/models.txt and the two packages"
! grep -qE "^[a-z]+-revision 0*$" scripts/models.txt || fail "scripts/models.txt has a revision of zeros: upload those files first"
sources=$(scripts/library-sources.sh)

# RUSTUP_TOOLCHAIN, or a Rust that does not come from rustup, goes before rust-toolchain.toml.
rust=$("${RUSTC:-rustc}" --version) || fail "rustc does not run. Install Rust from https://rustup.rs"
rust=$(echo "$rust" | cut -d ' ' -f 2)
grep -qxF "channel = \"$rust\"" rust-toolchain.toml || fail "this is Rust $rust, and not the one of rust-toolchain.toml. For
another one, check the crates, versions and licences in the section of THIRD_PARTY_NOTICES.md on the standard library,
change the version in both files, and run scripts/make-licences.sh"

export BB_MODELS="$root/models"
scripts/fetch-models.sh
scripts/fetch-models.sh chatterbox_nano chatterbox_turbo chatterbox_nano_clone
scripts/check-downloads.sh # the files above can be right while their address is wrong

simulator=$(xcrun simctl list devices available | sed -n 's/^ *iPhone.* (\([0-9A-F-]\{36\}\)) .*/\1/p' | tail -1)
[ -n "$simulator" ] || fail "the tests for iOS need an iPhone simulator. Add one in Xcode > Settings > Components"

rm -rf dist # from here on, a failure leaves no files of an earlier run
mkdir dist

# The Android packages. These tests need no device; those that do are in the androidTest folders.

export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
ndk=$(sed -n 's/^ *ndkVersion = "\(.*\)"$/\1/p' android/bokbok/build.gradle.kts)
GLSLC="$ANDROID_HOME/ndk/$ndk/shader-tools/darwin-x86_64/glslc" src/accel/vulkan/shaders/build.sh --check ||
    fail "the compiled shaders for the GPU do not match their sources, or NDK $ndk is not installed"
(cd android && ./gradlew testDebugUnitTest -Pbokbok.allModels)
scripts/make-maven.sh "$version"

# The Swift library. Built first, because the Swift tests use it.

scripts/build-xcframework.sh

cargo test --release --locked
BB_ACCELERATE=0 cargo test --release --locked # the kernels that phones use
BB_REQUIRE_GPU=1 cargo test --release --locked --features metal # needs macOS 26
# Chatterbox Nano with its model, as the Android package is built. The comparisons with PyTorch need the probes and the
# files of reference/chatterbox, see docs/development.md.
cargo test --release --locked --features chatterbox,vulkan --test chatterbox -- --include-ignored
BB_ACCELERATE=0 cargo test --release --locked --features chatterbox,vulkan --test chatterbox -- --include-ignored
cargo test --release --locked --features chatterbox,vulkan --lib -- --include-ignored \
    capi::chatterbox the_watermark a_file_without_the_watermark
BB_REQUIRE_GPU=1 cargo test --release --locked --features chatterbox,metal --test chatterbox -- --include-ignored
BB_REQUIRE_GPU=1 cargo test --release --locked --features chatterbox,metal --lib -- --include-ignored capi::chatterbox
swift test
# What is for iOS only is neither compiled nor tested on the Mac.
xcodebuild test -quiet -scheme Bokbok -destination "platform=iOS Simulator,id=$simulator" -derivedDataPath .build/ios
xcodebuild build -quiet -scheme Bokbok -destination generic/platform=iOS -derivedDataPath .build/ios \
    CODE_SIGNING_ALLOWED=NO

zip=dist/CBokbok.xcframework.zip
ditto -c -k --norsrc --noextattr --keepParent swift/Artifacts/CBokbok.xcframework "$zip"

url="https://github.com/whyisitworking/bokbok/releases/download/$version/${zip##*/}"
checksum=$(swift package compute-checksum "$zip")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sed -e "s|^let libraryURL = \".*\"\$|let libraryURL = \"$url\"|" \
    -e "s|^let libraryChecksum = \".*\"\$|let libraryChecksum = \"$checksum\"|" \
    -e "s|^// Hash of its sources: .*|// Hash of its sources: $sources|" Package.swift > "$work/Package.swift"

# The tests used the library in swift/Artifacts. Customers have none, so ask Swift what they get: here there is only the
# manifest.
manifest=$(swift package --package-path "$work" dump-package | sed 's|\\/|/|g')
for expected in "$url" "$(swift package compute-checksum "$zip")"; do
    case $manifest in
        *"\"$expected\""*) ;;
        *) fail "Package.swift would not name $expected. Look at its libraryURL and libraryChecksum" ;;
    esac
done
grep -qxF "// Hash of its sources: $sources" "$work/Package.swift" ||
    fail "Package.swift has no line for the hash of the library's sources"
[ "$(scripts/library-sources.sh)" = "$sources" ] || fail "there was a commit in the meantime. Run this again"
cat "$work/Package.swift" > Package.swift

cat <<END

Release $version is ready, and nothing is published: $root/$zip
Its checksum, now in Package.swift, is $checksum
Go on with step 2 of docs/releasing.md. Running this script again makes another file with another checksum: undo the
change to Package.swift first.
END
