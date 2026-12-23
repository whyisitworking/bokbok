#!/bin/sh
# Prints a hash of everything in the last commit that goes into the library for Swift. scripts/release.sh writes it into
# Package.swift, next to the library's checksum. With --check, prints nothing and fails if the sources have changed since:
# the published library would then not be the one of the published sources.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"

case "${1-}" in
    ""|--check) ;;
    *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

# All of rust/ but what is known not to matter, so that anything new counts. The first three do not exist today, and cargo
# and rustup would obey them.
files=$(git ls-tree -r HEAD -- .cargo rust-toolchain rust-toolchain.toml rust engine/include swift/CKittenOxide \
    scripts/build-xcframework.sh)
files=$(printf '%s\n' "$files" |
    grep -vE '[[:space:]]rust/(tests/|tools/|(README\.md|rustfmt\.toml|\.gitignore)$)')
rust=$(git show HEAD:engine/THIRD_PARTY_NOTICES.md | grep -o 'standard library of Rust [0-9.]*[0-9]') # what builds it
for expected in rust/Cargo.toml rust/Cargo.lock rust/src/ engine/include/ swift/CKittenOxide/ scripts/build-xcframework.sh; do
    case $files in
        *"$expected"*) ;;
        *) echo "error: there is no $expected any more. Name what replaces it in $0" >&2; exit 1 ;;
    esac
done
hash=$(printf '%s\n' "$files" "$rust" | shasum -a 256 | cut -d ' ' -f 1)

if [ "${1-}" = --check ]; then
    git show HEAD:Package.swift | grep -qxF "// Hash of its sources: $hash" || {
        echo "error: the library that Package.swift names was not made from the sources of this commit. Run
scripts/release.sh again, commit Package.swift, and attach the new file to the draft release" >&2
        exit 1
    }
else
    echo "$hash"
fi
