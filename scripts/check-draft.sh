#!/bin/sh
# Fails unless GitHub has a draft release of this version whose Swift library is the one that Package.swift names.
# For .github/workflows/release.yml. Needs the GitHub CLI with write access: nobody else sees drafts.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"

fail() {
    echo "error: $*" >&2
    exit 1
}

[ $# -eq 1 ] || { echo "usage: $0 <version>, such as 0.1.0" >&2; exit 2; }
version=$1
file=CKittenOxide.xcframework.zip

grep -qF "/releases/download/$version/$file\"" Package.swift ||
    fail "Package.swift does not name the library of $version. Commit what scripts/release.sh wrote"

found=$(gh release view "$version" --json isDraft,assets --jq '"\(.isDraft) \([.assets[].name] | join(" "))"') ||
    fail "there is no draft release with the tag $version. The end of scripts/release.sh says how to make it"
case $found in
    "true $file") ;;
    true*) fail "the draft must have one file, $file, and has: ${found#true}" ;;
    *) fail "the release $version is not a draft any more" ;;
esac

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
gh release download "$version" --pattern "$file" --dir "$work"
checksum=$(shasum -a 256 "$work/$file" | cut -d ' ' -f 1)
grep -qF "let libraryChecksum = \"$checksum\"" Package.swift ||
    fail "the draft's $file has the checksum $checksum, which is not the one in Package.swift. Attach the right file"

echo "The draft release $version has the library that Package.swift names."
