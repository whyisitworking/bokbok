#!/bin/sh
# Prepares a release: tests the library, puts the files to publish in dist/, and writes the address and checksum of the
# Swift library into Package.swift. Publishes, tags and commits nothing: that is up to you, and the end says how.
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

scripts/make-licences.sh --check

# Some of the Rust tests look nowhere else, and pass without testing anything if there are no models.
export KT_MODELS="$root/engine/models"
for file in pico.ktw pico_en.ktv en_frontend.ktf; do
    [ -f "$KT_MODELS/$file" ] || fail "the tests need engine/models/$file. docs/apps.md says where to get it"
done

# The Swift library. Built first, because the Swift tests use it.

scripts/build-xcframework.sh

cargo test --release --locked --manifest-path rust/Cargo.toml
KT_ACCELERATE=0 cargo test --release --locked --manifest-path rust/Cargo.toml # the kernels that phones use
swift test

rm -rf dist
mkdir dist
zip=dist/CKittenOxide.xcframework.zip
ditto -c -k --norsrc --noextattr --keepParent swift/Artifacts/CKittenOxide.xcframework "$zip"

url="https://github.com/whyisitworking/kitten-oxide/releases/download/$version/${zip##*/}"
checksum=$(swift package compute-checksum "$zip")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sed -e "s|^let libraryURL = \".*\"\$|let libraryURL = \"$url\"|" \
    -e "s|^let libraryChecksum = \".*\"\$|let libraryChecksum = \"$checksum\"|" Package.swift > "$work/Package.swift"
cat "$work/Package.swift" > Package.swift

# The tests used the library in swift/Artifacts. Customers have none, so ask Swift what they get: here there is only the
# manifest.
manifest=$(swift package --package-path "$work" dump-package | sed 's|\\/|/|g')
for expected in "$url" "$(swift package compute-checksum "$zip")"; do
    case $manifest in
        *"\"$expected\""*) ;;
        *) fail "Package.swift does not name $expected. Look at its libraryURL and libraryChecksum" ;;
    esac
done

cat <<END

Release $version is ready, and nothing is published. Next:
1. Try it as a customer would: tests/customer/swift/run.sh
2. Commit Package.swift, and tag that commit $version.
3. Attach this very file to the GitHub release $version:
   $root/$zip
   Its checksum, now in Package.swift, is
   $checksum
Running this script again makes another file with another checksum. If you do, undo the change to Package.swift first,
and attach the new file.
END
