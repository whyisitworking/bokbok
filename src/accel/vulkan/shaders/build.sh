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
mkdir -p "$out/chatterbox"
for file in *.comp chatterbox/*.comp; do
  grep -q "[ \"]${file%.comp}[ ;.]" "$(basename "$0")" || { echo "$file is not compiled here" >&2; exit 1; }
done
compile() { "${GLSLC:-glslc}" --target-env=vulkan1.1 -O "$@"; }
for name in snake_conv moments affine snake average upsample conv leaky linear scores softmax context layer_norm \
  chatterbox/linear chatterbox/causal chatterbox/norm chatterbox/copy chatterbox/scores chatterbox/softmax \
  chatterbox/context chatterbox/upsample chatterbox/loop ; do
  compile "$name.comp" -o "$out/$name.spv"
done
compile -DHALF average.comp -o "$out/average_half.spv"
compile -DDOUBLE leaky.comp -o "$out/leaky_double.spv"
compile -DRESIDUAL linear.comp -o "$out/linear_residual.spv"
compile -DSINGLE layer_norm.comp -o "$out/layer_norm_single.spv"
compile -DADD chatterbox/linear.comp -o "$out/chatterbox/linear_add.spv"
compile -DSINGLE chatterbox/norm.comp -o "$out/chatterbox/norm_single.spv"
compile -DHALF chatterbox/copy.comp -o "$out/chatterbox/copy_half.spv"
compile -DRELATIVE chatterbox/scores.comp -o "$out/chatterbox/scores_relative.spv"
if [ "${1:-}" = --check ]; then
  for file in *.spv chatterbox/*.spv; do
    # Also finds those that are left over.
    cmp "$file" "$out/$file" || { echo "out of date: run build.sh" >&2; exit 1; }
  done
  [ "$(ls "$out"/*.spv "$out"/chatterbox/*.spv | wc -l)" -eq "$(ls ./*.spv chatterbox/*.spv | wc -l)" ] ||
    { echo "a file is missing: run build.sh" >&2; exit 1; }
fi
