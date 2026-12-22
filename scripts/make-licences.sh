#!/bin/sh
# Writes the licence text that the Swift and Android packages ship. With --check, writes nothing and fails if
# either copy is out of date.
set -eu
export LC_ALL=C # the same order of engine/licenses on every machine
root=$(cd "$(dirname "$0")/.." && pwd)

case "${1-}" in
    ""|--check) ;;
    *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

text=$(mktemp)
trap 'rm -f "$text"' EXIT
for file in "$root/LICENSE" "$root/engine/THIRD_PARTY_NOTICES.md" "$root"/engine/licenses/*; do
    printf '==== %s ====\n\n' "${file##*/}"
    cat "$file"
    printf '\n\n' # some texts do not end with a newline
done > "$text"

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
