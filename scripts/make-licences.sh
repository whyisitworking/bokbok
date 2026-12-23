#!/bin/sh
# Writes the licence text that the Swift and Android packages ship. With --check, writes nothing and fails if
# either copy is out of date.
set -eu
export LC_ALL=C # the same order of engine/licenses on every machine
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)

case "${1-}" in
    ""|--check) ;;
    *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

text=$(mktemp)
trap 'rm -f "$text"' EXIT
{
    printf '==== kitten-oxide ====\n\n'
    cat "$root/LICENSE"
    for file in "$root/engine/THIRD_PARTY_NOTICES.md" "$root"/engine/licenses/*; do
        printf '\n\n==== %s ====\n\n' "${file##*/}" # some texts do not end with a newline
        cat "$file"
    done
} > "$text"

status=0
for copy in swift/Sources/KittenOxide/Resources/licences.txt \
    android/kitten-oxide/src/main/res/raw/kitten_oxide_licences.txt; do
    if [ "${1-}" = --check ]; then
        cmp -s "$text" "$root/$copy" || { echo "error: $copy is out of date. Run scripts/make-licences.sh" >&2; status=1; }
    else
        mkdir -p "$(dirname "$root/$copy")"
        cat "$text" > "$root/$copy"
    fi
done
exit $status
