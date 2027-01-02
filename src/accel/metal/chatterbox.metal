// The kernels for the sound part of Chatterbox that the other models have no use for. The library puts `common.metal`,
// `vocoder.metal` and the constants KEYS, SIMD_WIDTH, HEADS and HEAD in front of this file, and behind it an instance of
// `linear` for each size in the model.
//
// Tensors are those of `vocoder.metal`: [HALO + time + HALO][channel]. In the decoder, which looks only back, the halo in
// front of a convolution's input holds the end of the voice's clip, or zeros; `transfer` puts them there. All steps up to a
// multiple of KEYS are computed. Those after the end mean nothing, but must be finite.

// x * (1 + erf(x / sqrt 2)) / 2, with the error function of Abramowitz and Stegun, 7.1.26, right to 1.5e-7.
static float gelu(float v) {
  const float z = min(abs(v) * 0.70710678f, 9.0f), t = 1.0f / (1.0f + 0.3275911f * z);
  const float q =
      t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
  return 0.5f * (v + abs(v) * (1.0f - q * exp(-z * z)));
}

// y = act(x * weights + bias), in halves. ACT 1 is the exact GELU, 2 is SiLU.
template <int INPUTS, int OUTPUTS, int WIDTH, int ACT>
[[kernel]] void linear(device half* x [[buffer(0)]], device half* weights [[buffer(1)]],
                       device const float* bias [[buffer(2)]], device half* y [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]]) {
  y += HALO * OUTPUTS;
  multiply<INPUTS, OUTPUTS, WIDTH>(x + HALO * INPUTS, weights, bias, group, [&](int at, float v) {
    if (ACT == 1) v = gelu(v);
    if (ACT == 2) v = v / (1.0f + exp(-clamp(v, -60.0f, 60.0f)));
    y[at] = half(v);
  });
}

// v * tanh(log(1 + exp(v))), without the logarithm.
static float4 mish(float4 v) {
  const float4 e = exp(clamp(v, -60.0f, 30.0f)), q = e * (e + 2.0f);
  return v * (q / (q + 2.0f));
}

// Normalises every step over its p.width channels, with p.scale added to the variance, and applies gain and offset. Then
// Mish, if wanted. Then adds `extra` if p.flag is set, which is the same for all steps. In singles throughout: the sum of
// squares is too large for halves. One SIMD group computes one step.
template <typename Result, bool MISH>
[[kernel]] void normalize(device const float4* x [[buffer(0)]], device const float4* gain [[buffer(1)]],
                          device const float4* offset [[buffer(2)]], device const float4* extra [[buffer(3)]],
                          device Result* y [[buffer(4)]], constant Push& p [[buffer(5)]],
                          uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int fours = p.width / 4;
  x += (HALO + int(t)) * fours;
  y += (HALO + int(t)) * fours;
  float4 sum = 0;
  for (int c = int(lane); c < fours; c += SIMD_WIDTH) sum += x[c];
  const float mean = simd_sum(dot(sum, 1.0f)) / float(p.width);
  float squares = 0;
  for (int c = int(lane); c < fours; c += SIMD_WIDTH) {
    const float4 d = x[c] - mean;
    squares += dot(d, d);
  }
  const float scale = rsqrt(simd_sum(squares) / float(p.width) + p.scale);
  for (int c = int(lane); c < fours; c += SIMD_WIDTH) {
    float4 v = (x[c] - mean) * scale * gain[c] + offset[c];
    if (MISH) v = mish(v);
    if (p.flag != 0) v += extra[c];
    y[c] = Result(v);
  }
}

// Copies p.len steps to halves, and zeros after them up to the height of the grid. The first number comes from p.start and
// goes to p.shift; the rows are p.input_width and p.width apart. What is negative is multiplied by p.scale. With p.flag
// every step comes twice, and p.len counts the copies.
template <typename Four>
[[kernel]] void transfer(device const Four* x [[buffer(0)]], device half4* y [[buffer(1)]], constant Push& p [[buffer(2)]],
                     uint2 id [[thread_position_in_grid]]) {
  const int t = int(id.y), c = int(id.x);
  float4 v = 0;
  if (t < p.len) {
    v = float4(x[(p.start + (p.flag != 0 ? t / 2 : t) * p.input_width) / 4 + c]);
    v = select(v, v * p.scale, v < 0.0f);
  }
  y[(p.shift + t * p.width) / 4 + c] = half4(v);
}

// The attention of one head for TILE steps: y = softmax(p.scale * queries * keys^T) * values.
//
// x holds the queries of all heads in the first third of its channels, then the keys, then the values. The keys are the
// p.start of the clip, which are in `clip` with their values, and then those in x; the first p.len of all count. In
// `scores` and `shares`, which are room for in between, the new ones begin at a multiple of KEYS.
//
// With RELATIVE the scores are p.scale * ((query + u) . key + (query + v) . distance[step of the query - step of the key]).
// The table of the distances goes from p.input_width down to -p.input_width. What a tile of queries needs of it overlaps
// almost entirely, one row further for each query. So this too is a matrix product, whose result lies askew.
template <bool RELATIVE>
[[kernel]] void attend(device half* x [[buffer(0)]], device half* clip [[buffer(1)]],
                       device half* distances [[buffer(2)]], device const float* uv [[buffer(3)]],  // u, then v
                       device float* scores [[buffer(4)]], device half* shares [[buffer(5)]],
                       device half* y [[buffer(6)]], constant Push& p [[buffer(7)]],
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half queries[TILE * HEAD], aimed[TILE * HEAD];
  using Queries = tensor<threadgroup half, extents<int, HEAD, TILE>, tensor_inline>;
  using Rows = tensor<device half, extents<int, HEAD, KEYS>, tensor_inline>;
  using Shares = tensor<device half, extents<int, KEYS, TILE>, tensor_inline>;
  const int CHANNELS = HEADS * HEAD, head = int(group) % HEADS, first = head * HEAD, t = int(group) / HEADS * TILE;
  const int before = (p.start + KEYS - 1) / KEYS * KEYS, keys = before + p.stride;
  x += HALO * 3 * CHANNELS;
  scores += int(group) * TILE * keys;
  shares += int(group) * TILE * keys;
  for (int i = int(lane); i < TILE * HEAD; i += SIMD_WIDTH) {
    const int c = first + i % HEAD;
    const float query = x[(t + i / HEAD) * 3 * CHANNELS + c];
    queries[i] = half(RELATIVE ? query + uv[c] : query);
    if (RELATIVE) aimed[i] = half(query + uv[CHANNELS + c]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto scoring =
      matmul2d_descriptor(TILE, KEYS, HEAD, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<scoring, execution_simdgroup> score;
  const array<int, 2> dense{1, HEAD};
  Queries own(queries, extents<int, HEAD, TILE>(), dense);
  for (int k = 0; k < keys; k += KEYS) {
    device half* from = k < before ? clip + k * 2 * CHANNELS : x + (k - before) * 3 * CHANNELS + CHANNELS;
    Rows some(from + first, extents<int, HEAD, KEYS>(), array<int, 2>{1, (k < before ? 2 : 3) * CHANNELS});
    auto sum = score.template get_destination_cooperative_tensor<Queries, Rows, float>();
    score.run(own, some, sum);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
      if (!sum.is_valid_element(i)) continue;
      const auto at = sum.get_multidimensional_index(i);
      scores[at[1] * keys + k + at[0]] = sum[i] * p.scale;
    }
  }
  // The invocations read each other's numbers from here on, and so after each of the next parts.
  threadgroup_barrier(mem_flags::mem_device);

  if (RELATIVE) {
    Queries aim(aimed, extents<int, HEAD, TILE>(), dense);
    // The distance of the tile's last query to the first key.
    device half* table = distances + (p.input_width - (p.start + t + TILE - 1)) * CHANNELS + first;
    for (int r = 0; r < TILE - 1 + p.len; r += KEYS) {
      Rows some(table + r * CHANNELS, extents<int, HEAD, KEYS>(), array<int, 2>{1, CHANNELS});
      auto sum = score.template get_destination_cooperative_tensor<Queries, Rows, float>();
      score.run(aim, some, sum);
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (!sum.is_valid_element(i)) continue;
        const auto at = sum.get_multidimensional_index(i);
        const int key = r + at[0] - (TILE - 1) + at[1];
        if (key < 0 || key >= p.len) continue;
        scores[at[1] * keys + (key < p.start ? key : key - p.start + before)] += sum[i] * p.scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  const auto counts = [&](int k) { return k < before ? k < p.start : k - before < p.len - p.start; };
  for (int row = 0; row < TILE; ++row) {
    device const float* from = scores + row * keys;
    float largest = -INFINITY, sum = 0;
    for (int k = int(lane); k < keys; k += SIMD_WIDTH) {
      if (counts(k)) largest = max(largest, from[k]);
    }
    largest = simd_max(largest);
    for (int k = int(lane); k < keys; k += SIMD_WIDTH) {
      if (counts(k)) sum += exp(from[k] - largest);
    }
    sum = simd_sum(sum);
    for (int k = int(lane); k < keys; k += SIMD_WIDTH) {
      shares[row * keys + k] = counts(k) ? half(exp(from[k] - largest) / sum) : 0.0h;
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  constexpr auto averaging =
      matmul2d_descriptor(TILE, HEAD, KEYS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<averaging, execution_simdgroup> mean;
  auto sum = mean.template get_destination_cooperative_tensor<Shares, Rows, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < sum.get_capacity(); ++i) {
    if (sum.is_valid_element(i)) sum[i] = 0;
  }
  for (int k = 0; k < keys; k += KEYS) {
    Shares some(shares + k, extents<int, KEYS, TILE>(), array<int, 2>{1, keys});
    device half* from =
        k < before ? clip + k * 2 * CHANNELS + CHANNELS : x + (k - before) * 3 * CHANNELS + 2 * CHANNELS;
    Rows values(from + first, extents<int, HEAD, KEYS>(), array<int, 2>{1, (k < before ? 2 : 3) * CHANNELS});
    mean.run(some, values, sum);
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < sum.get_capacity(); ++i) {
    if (!sum.is_valid_element(i)) continue;
    const auto at = sum.get_multidimensional_index(i);
    y[(HALO + t + at[1]) * CHANNELS + first + at[0]] = half(sum[i]);
  }
}

// y = p.len steps of x, which repeats every p.groups steps and has no halos, from its step p.start on.
kernel void repeat(device const half4* x [[buffer(0)]], device float4* y [[buffer(1)]], constant Push& p [[buffer(2)]],
                   uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const int from = (p.start + int(id.y)) % p.groups;
  y[(HALO + int(id.y)) * int(grid.x) + int(id.x)] = float4(x[from * int(grid.x) + int(id.x)]);
}
