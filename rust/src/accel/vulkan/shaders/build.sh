#!/bin/sh
# Compiles the shaders to the .spv files that the library includes. Run after changing one.
# Needs glslc. The files here come from the one in NDK r29 (shader-tools); others give other bytes: GLSLC=/path/to/glslc ./build.sh [output folder]
set -e
cd "$(dirname "$0")"
out=${1:-.}
compile() { "${GLSLC:-glslc}" --target-env=vulkan1.1 -O "$@"; }
for name in snake_conv moments affine snake average upsample conv leaky linear scores softmax context layer_norm; do
  compile "$name.comp" -o "$out/$name.spv"
done
compile -DHALF average.comp -o "$out/average_half.spv"
compile -DDOUBLE leaky.comp -o "$out/leaky_double.spv"
compile -DRESIDUAL linear.comp -o "$out/linear_residual.spv"
compile -DSINGLE layer_norm.comp -o "$out/layer_norm_single.spv"
