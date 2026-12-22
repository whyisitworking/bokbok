#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
// Tensors hold four channels per element: [channel / 4][HALO + time + HALO].
#define HALO 32
layout(constant_id = 0) const int C4 = 12;  // channels / 4
layout(constant_id = 1) const int K = 11;
layout(push_constant) uniform Push { int len, stride, dilation, residual; } p;
