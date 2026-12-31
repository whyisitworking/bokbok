// The kernels of the text model. The library puts `common.metal` and the constants TILE, KEYS, SIMD_WIDTH and
// MAX_TOKENS in front of this file, and behind it an instance of each kernel for the sizes of the model at hand.
//
// Tensors are [token][channel], padded to a multiple of KEYS tokens, with zeros in the input. Those rows are computed like
// the others, but the softmax gives them no weight. They must be finite, or not even that would keep them out. Weights are [input][output].
//
// Each threadgroup is one SIMD group.

// Computes x * weights + bias for TILE tokens and WIDTH outputs, and hands every number to `store`, with its place in
// the output. The bulk of all work. On an M5, tiles of 32 tokens or of 16 to 128 outputs are about as fast.
template <int INPUTS, int OUTPUTS, int WIDTH, typename Store>
static void multiply(device half* x, device half* weights, device const float* bias, uint group, Store store) {
  using Tokens = tensor<device half, extents<int, INPUTS, TILE>, tensor_inline>;
  using Weights = tensor<device half, extents<int, WIDTH, INPUTS>, tensor_inline>;
  constexpr auto descriptor =
      matmul2d_descriptor(TILE, WIDTH, INPUTS, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroup> product;

  const int parts = OUTPUTS / WIDTH, t = int(group) / parts * TILE, c = int(group) % parts * WIDTH;
  Tokens tokens(x + t * INPUTS, extents<int, INPUTS, TILE>(), array<int, 2>{1, INPUTS});
  Weights part(weights + c, extents<int, WIDTH, INPUTS>(), array<int, 2>{1, OUTPUTS});
  auto sum = product.template get_destination_cooperative_tensor<Tokens, Weights, float>();
  product.run(tokens, part, sum);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < sum.get_capacity(); ++i) {
    if (!sum.is_valid_element(i)) continue;
    const auto at = sum.get_multidimensional_index(i);
    store((t + at[1]) * OUTPUTS + c + at[0], sum[i] + bias[c + at[0]]);
  }
}

// y = x * weights + bias, then GELU if wanted.
template <int INPUTS, int OUTPUTS, int WIDTH, bool GELU>
[[kernel]] void linear(device half* x [[buffer(0)]], device half* weights [[buffer(1)]],
                       device const float* bias [[buffer(2)]], device half* y [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]]) {
  multiply<INPUTS, OUTPUTS, WIDTH>(x, weights, bias, group, [&](int at, float v) {
    // tanh may overflow for large arguments.
    if (GELU) v *= 0.5f + 0.5f * tanh(clamp(0.7978846f * (v + 0.044715f * (v * v * v)), -20.0f, 20.0f));
    y[at] = half(v);
  });
}

// y = x * weights + bias + residual, in single precision.
template <int INPUTS, int OUTPUTS, int WIDTH>
[[kernel]] void linear_residual(device half* x [[buffer(0)]], device half* weights [[buffer(1)]],
                                device const float* bias [[buffer(2)]], device const half* residual [[buffer(3)]],
                                device float* y [[buffer(4)]], uint group [[threadgroup_position_in_grid]]) {
  multiply<INPUTS, OUTPUTS, WIDTH>(x, weights, bias, group,
                                   [&](int at, float v) { y[at] = v + float(residual[at]); });
}

// The attention of one head for TILE tokens: y = softmax(scale * queries * keys^T) * values. x holds the queries of all
// heads in the first third of its channels, then the keys, then the values. `scores` is room for in between.
template <int CHANNELS, int FEATURES>
[[kernel]] void attend(device half* x [[buffer(0)]], device float* scores [[buffer(1)]], device half* y [[buffer(2)]],
                       constant Push& p [[buffer(3)]], uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half weights[TILE * MAX_TOKENS];
  using Queries = tensor<device half, extents<int, FEATURES, TILE>, tensor_inline>;
  using Rows = tensor<device half, extents<int, FEATURES, KEYS>, tensor_inline>;
  using Weights = tensor<threadgroup half, extents<int, KEYS, TILE>, tensor_inline>;
  const int heads = CHANNELS / FEATURES, head = int(group) % heads, t = int(group) / heads * TILE, keys = p.stride;
  const array<int, 2> strides{1, 3 * CHANNELS};
  x += head * FEATURES;
  scores += int(group) * TILE * keys;

  constexpr auto scoring =
      matmul2d_descriptor(TILE, KEYS, FEATURES, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<scoring, execution_simdgroup> score;
  Queries queries(x + t * 3 * CHANNELS, extents<int, FEATURES, TILE>(), strides);
  for (int k = 0; k < keys; k += KEYS) {
    Rows some(x + k * 3 * CHANNELS + CHANNELS, extents<int, FEATURES, KEYS>(), strides);
    auto sum = score.template get_destination_cooperative_tensor<Queries, Rows, float>();
    score.run(queries, some, sum);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
      if (!sum.is_valid_element(i)) continue;
      const auto at = sum.get_multidimensional_index(i);
      scores[at[1] * keys + k + at[0]] = sum[i] * p.scale;
    }
  }
  // The invocations read each other's numbers from here on, and after the softmax again. Without these barriers, an M5
  // still gets it right, so no test tells.
  threadgroup_barrier(mem_flags::mem_device);

  // The softmax, over the keys inside the text.
  for (int row = 0; row < TILE; ++row) {
    device const float* from = scores + row * keys;
    float largest = -INFINITY, sum = 0;
    for (int k = int(lane); k < p.len; k += SIMD_WIDTH) largest = max(largest, from[k]);
    largest = simd_max(largest);
    for (int k = int(lane); k < p.len; k += SIMD_WIDTH) sum += exp(from[k] - largest);
    sum = simd_sum(sum);
    for (int k = int(lane); k < keys; k += SIMD_WIDTH) {
      weights[row * keys + k] = k < p.len ? half(exp(from[k] - largest) / sum) : 0.0h;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto averaging =
      matmul2d_descriptor(TILE, FEATURES, KEYS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<averaging, execution_simdgroup> average;
  auto sum = average.template get_destination_cooperative_tensor<Weights, Rows, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < sum.get_capacity(); ++i) {
    if (sum.is_valid_element(i)) sum[i] = 0;
  }
  for (int k = 0; k < keys; k += KEYS) {
    Weights some(weights + k, extents<int, KEYS, TILE>(), array<int, 2>{1, keys});
    Rows values(x + k * 3 * CHANNELS + 2 * CHANNELS, extents<int, FEATURES, KEYS>(), strides);
    average.run(some, values, sum);
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < sum.get_capacity(); ++i) {
    if (!sum.is_valid_element(i)) continue;
    const auto at = sum.get_multidimensional_index(i);
    y[(t + at[1]) * CHANNELS + head * FEATURES + at[0]] = half(sum[i]);
  }
}

// Normalises one token over its channels, then applies the learned gain and offset. Result is half4 or float4.
template <int CHANNELS, typename Result>
[[kernel]] void layer_norm(device const float4* x [[buffer(0)]], device const float4* gain [[buffer(1)]],
                           device const float4* offset [[buffer(2)]], device Result* y [[buffer(3)]],
                           uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int fours = CHANNELS / 4;
  x += int(t) * fours;
  y += int(t) * fours;
  float4 sum = 0;
  for (int c = int(lane); c < fours; c += SIMD_WIDTH) sum += x[c];
  const float mean = simd_sum(dot(sum, 1.0f)) / CHANNELS;
  float squares = 0;
  for (int c = int(lane); c < fours; c += SIMD_WIDTH) {
    const float4 d = x[c] - mean;
    squares += dot(d, d);
  }
  const float scale = rsqrt(simd_sum(squares) / CHANNELS + 1e-12f);
  for (int c = int(lane); c < fours; c += SIMD_WIDTH) y[c] = Result((x[c] - mean) * scale * gain[c] + offset[c]);
}
