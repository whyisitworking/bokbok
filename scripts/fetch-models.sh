#!/bin/sh
# Downloads the nine model files that the tests need into engine/models, in the revision that the packages use, and
# checks them. Files that are there already and right are kept.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
source="$root/android/kitten-oxide-download/src/main/java/io/github/whyisitworking/kittenoxide/download/Download.kt"

list=$(mktemp)
trap 'rm -f "$list"' EXIT
revision=$(sed -n 's/.*REVISION = "\([0-9a-f]*\)"$/\1/p' "$source")
sed -n 's/.*ModelFile("\([a-z_.]*\)", [0-9_]*, "\([0-9a-f]*\)").*/\2  \1/p' "$source" > "$list"
if [ -z "$revision" ] || [ "$(wc -l < "$list")" -ne 9 ]; then
    echo "error: cannot read the revision and the nine files from $source" >&2; exit 1
fi

mkdir -p "$root/engine/models"
cd "$root/engine/models"
while read -r sum file; do
    if [ -f "$file" ] && echo "$sum  $file" | shasum -a 256 --check --status; then continue; fi
    # Under another name first: one that is there may be a link to a file elsewhere.
    curl --fail --silent --show-error --location --retry 3 --output "$file.part" \
        "https://huggingface.co/gareeeb/kitten-oxide/resolve/$revision/tts/$file"
    mv -f "$file.part" "$file"
done < "$list"
shasum -a 256 --check "$list"
