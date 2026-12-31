#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// Of Chatterbox Nano's encoder and decoder. Tensors hold four channels per element, [channel / 4][time], without halos.
// The stride is a multiple of four: shaders compute steps in fours, and also those that fill it up. What these are does
// not matter, as long as it is finite. Weights are [output / 4][input / 4][tap][input % 4], each element for four outputs.
// Products are in half precision, and so are short sums. Long sums are in single precision.
layout(local_size_x = 64) in;
layout(push_constant) uniform Push {
  int len;     // time steps
  int stride;  // elements between the output's groups of four channels
  int outputs;  // groups of four channels
  int inputs;   // likewise; for the attention, those of the queries alone
  int clip;     // steps of the voice's clip whose keys and values are stored, a multiple of four
  int taps;
  int dilation;
  int pad;
  int flag;
  int groups;
  float slope;
  int heads;
  float scale;
} p;

// Every invocation computes this many steps, which lie a fourth of the stride apart. Its neighbours then read
// neighbouring texels, which the texture unit fetches together.
#define STEPS 4

// The attention's shares are stored times this. The smallest are too small for halves, and some drivers make them zero.
#define SHARE 64.0

f16mat4 columns(samplerBuffer values, int at) {
  return f16mat4(f16vec4(texelFetch(values, at)), f16vec4(texelFetch(values, at + 1)),
                 f16vec4(texelFetch(values, at + 2)), f16vec4(texelFetch(values, at + 3)));
}
