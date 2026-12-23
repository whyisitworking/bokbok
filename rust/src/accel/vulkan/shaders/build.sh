#!/bin/sh
# Compiles the shaders to the .spv files that the library includes. Run after changing one.
# Needs glslc. The files here come from the one in NDK r29 (shader-tools); others give other bytes:
#   GLSLC=/path/to/glslc ./build.sh            replaces them
#   GLSLC=/path/to/glslc ./build.sh --check    fails if they do not match their sources
#   GLSLC=/path/to/glslc ./build.sh folder     writes them elsewhere
set -e
cd "$(dirname "$0")"
out=${1:-.}
if [ "$out" = --check ]; then
  out=$(mktemp -d)
  trap 'rm -rf "$out"' EXIT
fi
for file in *.comp; do
  grep -q "[ \"]${file%.comp}[ ;.]" "$(basename "$0")" || { echo "$file is not compiled here" >&2; exit 1; }
done
compile() { "${GLSLC:-glslc}" --target-env=vulkan1.1 -O "$@"; }
for name in snake_conv moments affine snake average upsample conv leaky linear scores softmax context layer_norm; do
  compile "$name.comp" -o "$out/$name.spv"
done
compile -DHALF average.comp -o "$out/average_half.spv"
compile -DDOUBLE leaky.comp -o "$out/leaky_double.spv"
compile -DRESIDUAL linear.comp -o "$out/linear_residual.spv"
compile -DSINGLE layer_norm.comp -o "$out/layer_norm_single.spv"
if [ "${1:-}" = --check ]; then
  for file in "$out"/*.spv; do
    cmp "$file" "$(basename "$file")" || { echo "out of date: run build.sh" >&2; exit 1; }
  done
  # None may be left over, either.
  [ "$(ls "$out"/*.spv | wc -l)" -eq "$(ls ./*.spv | wc -l)" ] || { echo "a file without a source" >&2; exit 1; }
fi
