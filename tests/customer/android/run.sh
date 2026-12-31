#!/bin/sh
# Uses the Android packages as a customer would: a new app with the files of the release, not the source tree. On an
# emulator, it downloads pico (55 MB) from Hugging Face and speaks, then does the same without the network, and then with
# the model from its own assets. Then it does the first two with Chatterbox Nano, from a server on this computer. Run
# scripts/release.sh first, start an emulator, and name it in ANDROID_SERIAL.
set -eu
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
root=$(CDPATH= cd -- "$here/../../.." && pwd)

fail() {
    echo "error: $*" >&2
    exit 1
}

# This switches the network off, so never on a phone that is only plugged in for something else.
# Android 8 does not let svc switch Wi-Fi off, so the offline run needs a newer emulator.
case ${ANDROID_SERIAL-} in
    emulator-*) ;;
    *) fail "set ANDROID_SERIAL to an emulator, such as emulator-5554. adb devices lists them" ;;
esac
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
device() { "$ANDROID_HOME/platform-tools/adb" -s "$ANDROID_SERIAL" "$@"; }
[ "$(device shell getprop sys.boot_completed)" = 1 ] || fail "$ANDROID_SERIAL is not running"

files="$root/dist/maven"
version=$(ls "$files/io/github/whyisitworking/bokbok" 2> /dev/null | grep -v '^maven-metadata') ||
    fail "there is nothing in $files. Run: scripts/release.sh <version>"
models=${BB_MODELS:-$root/models}
for file in pico.ktw pico_en.ktv en_frontend.ktf; do
    [ -f "$models/$file" ] || fail "the app's assets need $models/$file. Run scripts/fetch-models.sh"
done
for file in chatterbox_nano.ktw chatterbox_nano.cbv; do
    [ -f "$models/$file" ] || fail "there is no $models/$file. Run scripts/fetch-models.sh chatterbox_nano"
done

app=com.example.customer
work=$(mktemp -d)
network() { device shell "svc wifi $1; svc data $1"; }
server=
finish() {
    [ -z "$server" ] || kill "$server" || true
    network enable || true
    device uninstall "$app" > /dev/null 2>&1 || true
    rm -rf "$work"
}
trap finish EXIT

mkdir -p "$work/gradle" "$work/src/main/assets/bokbok"
cp "$here"/*.kts "$work/"
cp -R "$here/src" "$work/"
cp "$root/android/gradlew" "$work/"
cp -R "$root/android/gradle/wrapper" "$work/gradle/"
cp "$models/pico.ktw" "$models/pico_en.ktv" "$models/en_frontend.ktf" "$work/src/main/assets/bokbok/"
(cd "$work" && ./gradlew assembleRelease "-Prelease.files=$files" "-Prelease.version=$version")

device uninstall "$app" > /dev/null 2>&1 || true # a model from an earlier run would skip the download
device install "$work/build/outputs/apk/release/Customer-release.apk"
network enable
device shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard"

# try <mode>: starts the app and waits for its line in the log
try() {
    run="$1-$$"
    device shell "am force-stop $app; am start -n $app/.CustomerActivity --es mode $1 --es run $run --es source http://10.0.2.2:$port/" > /dev/null
    seconds=0
    while [ "$seconds" -lt 600 ]; do
        line=$(device logcat -d -s Customer | grep -F "$run ") && break
        line=
        sleep 2
        seconds=$((seconds + 2))
    done
    echo "$1: ${line#*"$run "}"
    case $line in
        *"$run ok: "*) ;;
        "") fail "the app did not finish. Look for the reason with: adb -s $ANDROID_SERIAL logcat" ;;
        *) fail "the app could not do it" ;;
    esac
}

port=8379
python3 -m http.server "$port" --bind 127.0.0.1 --directory "$models" > /dev/null 2>&1 &
server=$!

try online
network disable
try offline
try assets
network enable
seconds=0
until device shell ping -c 1 -W 2 10.0.2.2 > /dev/null 2>&1; do # it takes a moment
    [ "$seconds" -lt 60 ] || fail "the emulator has no network again after a minute"
    sleep 2
    seconds=$((seconds + 2))
done
try chatterbox-online
network disable
try chatterbox-offline
echo "All five runs made speech."
