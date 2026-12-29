#!/bin/sh
# Downloads the model files of scripts/models.txt into models, and checks them. Files that are there already and right
# are kept. Without arguments it takes the nine that the tests need. Or name the models, such as nano. Chatterbox Nano,
# of 494 MB, is chatterbox_nano, and comes only by its name.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
files="$root/scripts/models.txt"

for model in "$@"; do
    grep -q " $model\.ktw$" "$files" || { echo "error: there is no model $model in scripts/models.txt" >&2; exit 2; }
done
revision=$(sed -n 's/^revision //p' "$files")
chatterbox_revision=$(sed -n 's/^chatterbox-revision //p' "$files")
list=$(mktemp)
trap 'rm -f "$list"' EXIT
grep -E '^[0-9a-f]{64} ' "$files" | while read -r sum _ file; do
    case $file in
        chatterbox_*) model=${file%.*} && wanted=" $* " ;;
        en_*) # which all models but Chatterbox Nano share
            [ $# -eq 1 ] && [ "$1" = chatterbox_nano ] && continue
            model=en && wanted=" en " ;;
        *) model=${file%%[._]*} && wanted=" ${*:-$model} " ;;
    esac
    case $wanted in
        *" $model "*) echo "$sum  $file" ;;
    esac
done > "$list"

mkdir -p "$root/models"
cd "$root/models"
while read -r sum file; do
    if [ -f "$file" ] && echo "$sum  $file" | shasum -a 256 --check --status; then continue; fi
    case $file in chatterbox_*) from=$chatterbox_revision ;; *) from=$revision ;; esac
    # Under another name first: one that is there may be a link to a file elsewhere.
    curl --fail --silent --show-error --location --retry 3 --output "$file.part" \
        "https://huggingface.co/gareeeb/bokbok/resolve/$from/tts/$file"
    mv -f "$file.part" "$file"
done < "$list"
shasum -a 256 --check "$list"
