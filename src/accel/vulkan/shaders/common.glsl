#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// Tensors hold four channels per element, [channel / 4][HALO + time + HALO], with zeros in the halos of everything
// that is convolved. Weights are [output / 4][input / 4][tap][input % 4], each element for four outputs.
#define HALO 32

// Shaders that compute several time steps per invocation take them a workgroup's width apart. Neighbouring
// invocations then read neighbouring texels, which the texture unit fetches together.
#define STEPS 4
#define WIDTH 64

layout(push_constant) uniform Push {
  int len;           // time steps of the output
  int stride;        // elements between the output's groups of four channels
  int outputs;       // groups of four channels
  int inputs;        // likewise
  int input_stride;  // like stride, for the input
  int taps;
  int dilation;
  int pad;
  int flag;    // residual, mirror
  int groups;  // workgroups along time that left moments
  float slope;
} p;
