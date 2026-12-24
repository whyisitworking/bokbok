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

# check_version <file> <the version in it>
check_version() {
    [ "$2" = "$version" ] || fail "$1 has version $2, not $version. Change one of them"
}
check_version rust/Cargo.toml "$(sed -n 's/^version = "\(.*\)"$/\1/p' rust/Cargo.toml)"
check_version android/build.gradle.kts "$(sed -n 's/^    version = "\([^"]*\)".*/\1/p' android/build.gradle.kts)"

scripts/make-licences.sh --check
sources=$(scripts/library-sources.sh)

# The library contains parts of Rust's standard library, and the notices list the crates that come with it.
rust=$("${RUSTC:-rustc}" --version) || fail "rustc does not run. Install Rust from https://rustup.rs"
rust=$(echo "$rust" | cut -d ' ' -f 2)
noticed=$(sed -n 's/.*standard library of Rust \([0-9.]*[0-9]\).*/\1/p' engine/THIRD_PARTY_NOTICES.md)
[ "$rust" = "$noticed" ] || fail "this is Rust $rust, but engine/THIRD_PARTY_NOTICES.md is about Rust $noticed. Check the
crates, versions and licences in its section on the standard library against the new toolchain, change the version there,
and run scripts/make-licences.sh. Or build with Rust $noticed"

# Without KT_REQUIRE_MODELS, a Rust test that finds no model passes without testing anything.
export KT_MODELS="$root/engine/models" KT_REQUIRE_MODELS=1
for file in nano.ktw nano_en.ktv pico.ktw pico_en.ktv mini.ktw mini_en.ktv kokoro.ktw kokoro_en.ktv en_frontend.ktf; do
    [ -f "$KT_MODELS/$file" ] || fail "the tests need engine/models/$file. docs/apps.md says where to get it"
done

simulator=$(xcrun simctl list devices available | sed -n 's/^ *iPhone.* (\([0-9A-F-]\{36\}\)) .*/\1/p' | tail -1)
[ -n "$simulator" ] || fail "the tests for iOS need an iPhone simulator. Add one in Xcode > Settings > Components"

rm -rf dist # from here on, a failure leaves no files of an earlier run
mkdir dist

# The Android packages. These tests need no device; those that do are in the androidTest folders.

export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
ndk=$(sed -n 's/^ *ndkVersion = "\(.*\)"$/\1/p' android/kitten-oxide/build.gradle.kts)
GLSLC="$ANDROID_HOME/ndk/$ndk/shader-tools/darwin-x86_64/glslc" rust/src/accel/vulkan/shaders/build.sh --check ||
    fail "the compiled shaders for the GPU do not match their sources, or NDK $ndk is not installed"
(cd android && ./gradlew testDebugUnitTest)
scripts/make-maven.sh "$version"

# The Swift library. Built first, because the Swift tests use it.

scripts/build-xcframework.sh

cargo test --release --locked --manifest-path rust/Cargo.toml
KT_ACCELERATE=0 cargo test --release --locked --manifest-path rust/Cargo.toml # the kernels that phones use
KT_REQUIRE_GPU=1 cargo test --release --locked --features metal --manifest-path rust/Cargo.toml # needs macOS 26
swift test
# What is for iOS only is neither compiled nor tested on the Mac.
xcodebuild test -quiet -scheme KittenOxide -destination "platform=iOS Simulator,id=$simulator" -derivedDataPath .build/ios
xcodebuild build -quiet -scheme KittenOxide -destination generic/platform=iOS -derivedDataPath .build/ios \
    CODE_SIGNING_ALLOWED=NO

zip=dist/CKittenOxide.xcframework.zip
ditto -c -k --norsrc --noextattr --keepParent swift/Artifacts/CKittenOxide.xcframework "$zip"

url="https://github.com/whyisitworking/kitten-oxide/releases/download/$version/${zip##*/}"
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

Release $version is ready, and nothing is published. Next:
1. Try it as a customer would: tests/customer/swift/run.sh, and tests/customer/android/run.sh with an emulator.
2. Commit Package.swift and bring it to main. There, run: scripts/library-sources.sh --check
   It fails if main has other sources than the ones this library was made from. Then push.
3. On GitHub, draft a release on that commit, with the new tag $version and this very file attached. Save it as a draft:
   $root/$zip
   Its checksum, now in Package.swift, is
   $checksum
4. On GitHub, Actions > Release > Run workflow, on main, with $version: first as a dry run, then without. It builds,
   signs and uploads the Android packages itself. Once Maven Central has accepted them, it publishes the draft. That
   makes the tag, so there is never a tag without its file.
5. Publish the Android packages at https://central.sonatype.com/publishing/deployments. This cannot be undone.
Running this script again makes another file with another checksum. If you do, undo the change to Package.swift first,
and attach the new file.
END
