#!/bin/sh
# Some facts have to be written in several places. Fails if two of them differ:
#
#   the version       Cargo.toml has it, for the packages, the demos and the documentation
#   the version of Rust       rust-toolchain.toml has it, for the notices about its standard library
#   the model files   scripts/models.txt lists them, for the two packages and the app guide
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
status=0
wrong() {
    echo "error: $*" >&2
    status=1
}

# same <what> <how often> <file> <how sed finds it there> <the right one>
same() {
    found=$(sed -nE "$4" "$3")
    expected=$(yes "$5" | head -n "$2")
    [ "$found" = "$expected" ] || wrong "$3 should have $1 $5 in $2 place(s), and has: ${found:-none}"
}

version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml)
number='([0-9]+\.[0-9]+\.[0-9]+)'
for guide in README.md docs/apps.md; do
    same version 1 $guide "s/.*upToNextMinor\(from: \"$number\"\).*/\1/p" "$version"
done
same version 1 README.md "s/.*whyisitworking:bokbok-download:$number\".*/\1/p" "$version"
same version 2 docs/apps.md "s/.*whyisitworking:bokbok(-download)?:$number\".*/\2/p" "$version"
same version 1 README.md "s/.*This is version $number\..*/\1/p" "$version"
same version 1 examples/android/gradle/libs.versions.toml "s/^bokbok = \"$number\"$/\1/p" "$version"
same version 2 examples/ios/BokbokDemo.xcodeproj/project.pbxproj "s/.*MARKETING_VERSION = $number;/\1/p" "$version"
grep -qF "## $version" CHANGELOG.md || wrong "CHANGELOG.md has nothing about $version"

rust=$(sed -n 's/^channel = "\(.*\)"$/\1/p' rust-toolchain.toml)
same Rust 1 THIRD_PARTY_NOTICES.md "s/.*standard library of Rust $number.*/\1/p" "$rust"

swift=swift/Sources/Bokbok/Released
kotlin=android/bokbok-download/src/main/java/io/github/whyisitworking/bokbok/download/Released
# released <what its line in scripts/models.txt begins with> <copy>...: a revision, and the files that follow it there
released() {
    start=$1
    shift
    revision=$(sed -n "s/^$start //p" scripts/models.txt)
    listed=$(awk -v start="$start" '$1 ~ /revision$/ { on = $1 == start } on && NF == 3 && $2 ~ /^[0-9]+$/' scripts/models.txt)
    for copy in "$@"; do
        [ "$(grep -oE '\<[0-9a-f]{40}\>' "$copy")" = "$revision" ] || wrong "$copy should name the revision $revision, once"
        # Name, size and sum, in this order, whatever stands around them.
        found=$(tr -d '_\n' < "$copy" | grep -oE '"[a-z]+\.(kt[a-z]|cbv)"[^"]*"[0-9a-f]{64}"' || true)
        [ "$(echo "$found" | sed -E 's/^"([^"]*)"[^0-9]*([0-9]+)[^"]*"(.*)"$/\3 \2 \1/' | sort)" = \
            "$(echo "$listed" | tr -d _ | tr -s ' ' | sort)" ] || wrong "$copy does not have the files of scripts/models.txt"
    done
}
released revision ${swift}Files.swift ${kotlin}Files.kt
released chatterbox-revision ${swift}ChatterboxFiles.swift ${kotlin}ChatterboxFiles.kt
released turbo-revision ${swift}TurboFiles.swift ${kotlin}TurboFiles.kt
released clone-revision ${swift}CloningFiles.swift ${kotlin}CloningFiles.kt
revision=$(sed -n 's/^revision //p' scripts/models.txt)
[ "$(grep -oE '\<[0-9a-f]{40}\>' docs/apps.md)" = "$revision" ] || wrong "docs/apps.md should name the revision $revision, once"
exit $status
