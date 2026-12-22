#!/bin/sh
# Compiles the shaders to the .spv files that the library includes. Run after changing one.
# Needs glslc. The files here come from the one in NDK r29 (shader-tools); others give other bytes: GLSLC=/path/to/glslc ./build.sh [output folder]
set -e
cd "$(dirname "$0")"
out=${1:-.}
compile() { "${GLSLC:-glslc}" --target-env=vulkan1.1 -O "$@"; }
for name in snake_conv moments affine snake average upsample conv; do
  compile "$name.comp" -o "$out/$name.spv"
done
compile -DHALF average.comp -o "$out/average_half.spv"
