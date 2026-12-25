#!/bin/sh
# Downloads the model files of scripts/models.txt into models, and checks them. Files that are there already and right
# are kept. Without arguments it takes all nine, which the tests need. Or name the models, such as nano.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
files="$root/scripts/models.txt"

for model in "$@"; do
    grep -q " $model\.ktw$" "$files" || { echo "error: there is no model $model in scripts/models.txt" >&2; exit 2; }
done
revision=$(sed -n 's/^revision //p' "$files")
list=$(mktemp)
trap 'rm -f "$list"' EXIT
grep -E '^[0-9a-f]{64} ' "$files" | while read -r sum _ file; do
    model=${file%%[._]*} # en for the file that all models share
    case " ${*:-$model} en " in
        *" $model "*) echo "$sum  $file" ;;
    esac
done > "$list"

mkdir -p "$root/models"
cd "$root/models"
while read -r sum file; do
    if [ -f "$file" ] && echo "$sum  $file" | shasum -a 256 --check --status; then continue; fi
    # Under another name first: one that is there may be a link to a file elsewhere.
    curl --fail --silent --show-error --location --retry 3 --output "$file.part" \
        "https://huggingface.co/gareeeb/bokbok/resolve/$revision/tts/$file"
    mv -f "$file.part" "$file"
done < "$list"
shasum -a 256 --check "$list"
