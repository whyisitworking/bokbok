#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// Tensors of the text model hold four channels per element, [channel / 4][token], without halos. The stride is a
// multiple of four tokens; those past the end of the text are computed but never used. Weights are as in common.glsl.
//
// Invocations are numbered along x only. Shaders that compute several tokens per invocation take them a whole row of
// invocations apart, so that neighbours read neighbouring texels.
layout(local_size_x = 64) in;

layout(push_constant) uniform Push {
  int len;      // tokens
  int stride;   // elements between groups of four channels
  int outputs;  // groups of four channels
  int inputs;   // likewise; for the attention, those of the queries alone
  layout(offset = 44) int heads;
  float scale;  // of the attention's scores
} p;

// Four elements as a matrix, whose columns they are.
f16mat4 columns(samplerBuffer values, int at) {
  return f16mat4(f16vec4(texelFetch(values, at)), f16vec4(texelFetch(values, at + 1)),
                 f16vec4(texelFetch(values, at + 2)), f16vec4(texelFetch(values, at + 3)));
}
