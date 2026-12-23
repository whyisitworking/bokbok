#!/bin/sh
# Uses the Swift package as a customer would: a new app with the files of the release, not the source tree. It downloads
# pico (55 MB) from Hugging Face and makes speech, then does the same without the network. Run scripts/release.sh first.
set -eu
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../../.." && pwd)

zip="$root/dist/CKittenOxide.xcframework.zip"
[ -f "$zip" ] || { echo "error: there is no $zip. Run: scripts/release.sh <version>" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/KittenOxide/swift/Artifacts" "$work/app" "$work/home"
cp "$root/Package.swift" "$work/KittenOxide/"
cp -R "$root/swift/Sources" "$work/KittenOxide/swift/"
ditto -x -k "$zip" "$work/KittenOxide/swift/Artifacts"
# Otherwise Package.swift would take the published library, and this would test that one.
library=$(sed -n 's/^let localLibrary = "\(.*\)"$/\1/p' "$root/Package.swift")
[ -n "$library" ] && [ -f "$work/KittenOxide/$library/Info.plist" ] || {
    echo "error: $zip does not contain the library that Package.swift looks for (localLibrary)" >&2; exit 1
}
cp -R "$here/Package.swift" "$here/Sources" "$work/app/"

swift build -c release --package-path "$work/app"
app="$(swift build -c release --package-path "$work/app" --show-bin-path)/Customer"

# Without the attribute @nonexhaustive in the package, this would build, and the next case would break apps.
refused=$(swift build --package-path "$work/app" --scratch-path "$work/closed" -Xswiftc -DCLOSED_SWITCHES 2>&1) || true
for type in KittenModel KittenTTS.Precision KittenError; do
    case $refused in
        *"'$type' may have additional unknown values"*) ;;
        *) echo "error: a switch over $type without a default should not compile. The compiler said:
$refused" >&2; exit 1 ;;
    esac
done

# A home of its own: the model is downloaded even if this Mac has it, and what other apps have there stays.
export CFFIXED_USER_HOME="$work/home"
no_network='(version 1) (allow default) (deny network*)'

echo "With the network:"
"$app"
[ -d "$work/home/Library/Application Support/Customer/kitten-oxide" ] || { # by the name of the process
    echo "error: the model is not in the test's own home. Look in ~/Library/Application Support/Customer" >&2; exit 1
}

echo "Without the network:"
if sandbox-exec -p "$no_network" curl -s -o /dev/null --max-time 10 https://huggingface.co; then
    echo "error: the sandbox lets the network through, so this would prove nothing" >&2; exit 1
fi
sandbox-exec -p "$no_network" "$app" --offline
echo "Both runs made speech."
