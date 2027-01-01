#!/bin/sh
# Checks that every file of scripts/models.txt can be downloaded from the address that the released packages use, with
# the right size and SHA-256. It asks the server and does not look at the files in models, which can be right while the
# address is wrong. A released version names its address for ever.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
files=${1:-$root/scripts/models.txt}
revision=$(sed -n 's/^revision //p' "$files")
chatterbox_revision=$(sed -n 's/^chatterbox-revision //p' "$files")
turbo_revision=$(sed -n 's/^turbo-revision //p' "$files")
clone_revision=$(sed -n 's/^clone-revision //p' "$files")
if grep -qE '^turbo-revision 0*$' "$files"; then
    echo "error: Chatterbox Turbo has not been uploaded yet: upload its files, then name their revision, sizes and" \
        "sums in $files and the two packages" >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

grep -E '^[0-9a-f]{64} ' "$files" > "$work/list"
[ -s "$work/list" ] || { echo "error: $files names no files" >&2; exit 1; }
failed=
while read -r sum size file; do
    case $file in
        chatterbox_nano_clone.*) from=$clone_revision ;;
        chatterbox_turbo.*) from=$turbo_revision ;;
        chatterbox_*) from=$chatterbox_revision ;;
        *) from=$revision ;;
    esac
    url="https://huggingface.co/gareeeb/bokbok/resolve/$from/tts/$file"
    # The answer before the redirection has the size and the SHA-256 of a large file.
    if ! curl --fail --silent --show-error --retry 3 --head --output "$work/head" "$url"; then
        echo "error: $url cannot be downloaded" >&2
        failed=1
        continue
    fi
    header() { tr -d '\r"' < "$work/head" | awk -v name="$1:" 'tolower($1) == name { print $2 }'; }
    found="$(header x-linked-etag) $(header x-linked-size)"
    case ${found%% *} in
        *[!0-9a-f]* | "" | ????????????????????????????????????????)
            # Small files can be stored without a SHA-256.
            curl --fail --silent --show-error --location --retry 3 --max-filesize 20000000 --output "$work/file" "$url"
            found="$(shasum -a 256 "$work/file" | cut -d ' ' -f 1) $(wc -c < "$work/file" | tr -d ' ')" ;;
    esac
    if [ "$found" = "$sum $size" ]; then
        echo "$file: OK"
    else
        echo "error: $url has the SHA-256 and size $found, not $sum $size" >&2
        failed=1
    fi
done < "$work/list"
[ -z "$failed" ]
