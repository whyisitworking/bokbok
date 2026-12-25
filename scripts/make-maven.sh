#!/bin/sh
# Builds the two Android packages, not signed, into dist/maven, and checks what a customer would get: a version on Maven
# Central can never be changed or removed. scripts/release.sh runs it, and .github/workflows/release.yml before it uploads.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"

fail() {
    echo "error: $*" >&2
    exit 1
}

[ $# -eq 1 ] || { echo "usage: $0 <version>, such as 0.1.0" >&2; exit 2; }
version=$1

export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
ndk=$(sed -n 's/^ *ndkVersion = "\(.*\)"$/\1/p' android/bokbok/build.gradle.kts)
for readelf in "$ANDROID_HOME/ndk/$ndk"/toolchains/llvm/prebuilt/*/bin/llvm-readelf; do :; done
[ -x "$readelf" ] || fail "there is no NDK $ndk in $ANDROID_HOME. Install it with Android Studio's SDK Manager"

rm -rf dist/maven
(cd android && ./gradlew publishAllPublicationsToDistRepository)

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
group=dist/maven/io/github/whyisitworking
[ "$(ls "$group")" = "bokbok
bokbok-download" ] || fail "$group should have two packages, and has: $(ls "$group")"

for name in bokbok bokbok-download; do
    files="$group/$name/$version"
    [ -d "$files" ] || fail "there is no $files. Look at the version in android/build.gradle.kts"
    base="$name-$version"
    found=$(ls "$files" | LC_ALL=C sort | grep -vE '\.(md5|sha1|sha256|sha512)$')
    [ "$found" = "$base-javadoc.jar
$base-sources.jar
$base.aar
$base.module
$base.pom" ] || fail "$files should have an AAR, a POM, a module file, sources and documentation, and has:
$found"

    unzip -q "$files/$base.aar" -d "$work/$name"
    unzip -tq "$files/$base-javadoc.jar" > /dev/null
    unzip -l "$files/$base-sources.jar" | grep -q '\.kt$' || fail "$base-sources.jar has no sources"

    # For editors and Maven, and for Gradle
    cp "$files/$base.pom" "$files/$base.module" "$work/$name/"
done

# Permissions
manifest=AndroidManifest.xml
for name in bokbok bokbok-download; do
    grep -q '<manifest' "$work/$name/$manifest" || fail "the $manifest of $name cannot be read"
done
! grep -q 'uses-permission' "$work/bokbok/$manifest" || fail "bokbok asks for a permission. It must need none"
permissions=$(grep -o '<uses-permission.*' "$work/bokbok-download/$manifest") || true
[ "$permissions" = '<uses-permission android:name="android.permission.INTERNET" />' ] ||
    fail "bokbok-download must ask for INTERNET and nothing else, and asks for: $permissions"

# Native libraries
libraries=$(cd "$work" && find . -name '*.so' | LC_ALL=C sort)
[ "$libraries" = "./bokbok/jni/arm64-v8a/libbokbok.so
./bokbok/jni/arm64-v8a/libbokbok_jni.so" ] || fail "these are not the two libraries for arm64-v8a: $libraries"
size=$(wc -c < "$work/bokbok/jni/arm64-v8a/libbokbok.so" | tr -d ' ')
[ "$size" -lt 2000000 ] || fail "libbokbok.so has $size bytes, and should have less than 2 MB. Is it stripped?"
# The C API and nothing else. Hooks for tests, for example, need a build of their own.
api=$(grep -ohE 'bb_[a-z0-9_]+\(' include/*.h | tr -d '(' | LC_ALL=C sort -u)
shown=$("${readelf%readelf}nm" -D --defined-only "$work/bokbok/jni/arm64-v8a/libbokbok.so" | awk '{ print $NF }' | LC_ALL=C sort)
[ -n "$shown" ] && [ "$shown" = "$api" ] || fail "libbokbok.so should show the functions of the headers in include, and shows: $shown"
for library in "$work"/bokbok/jni/arm64-v8a/*.so; do
    alignments=$("$readelf" -lW "$library" | awk '$1 == "LOAD" { print $NF }' | sort -u)
    [ "$alignments" = 0x4000 ] || fail "${library##*/} is aligned to $alignments, not 0x4000. Phones with 16 KB pages need that"
done

# The builder's name. In the POM, the developer's is in capitals.
for name in "$HOME" /Users/ /home/ "$(id -un)"; do
    if named=$(cd "$work" && grep -rlF -e "$name" --include='*.so' --include='*.pom' --include='*.module' .); then
        fail "$name, from this computer, is in: $named"
    fi
done

cmp "$work/bokbok/res/raw/bokbok_licences.txt" android/bokbok/src/main/res/raw/bokbok_licences.txt ||
    fail "the licences in the AAR are not those of the sources"

# The second package needs the first in the same version.
one_line() { tr -d ' \n' < "$1"; }
one_line "$work/bokbok-download/bokbok-download-$version.pom" | grep -qF \
    "<groupId>io.github.whyisitworking</groupId><artifactId>bokbok</artifactId><version>$version</version><scope>compile</scope>" ||
    fail "the POM of bokbok-download does not depend on bokbok $version"
one_line "$work/bokbok-download/bokbok-download-$version.module" | grep -qF \
    "\"module\":\"bokbok\",\"version\":{\"requires\":\"$version\"}" ||
    fail "the module file of bokbok-download does not depend on bokbok $version"

echo "dist/maven has both Android packages in version $version, checked. libbokbok.so: $size bytes. SHA-256:"
(cd "$group" && shasum -a 256 "bokbok/$version/bokbok-$version.aar" \
    "bokbok-download/$version/bokbok-download-$version.aar")
