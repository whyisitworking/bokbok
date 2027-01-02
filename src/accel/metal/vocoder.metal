// The kernels of the vocoder core, decoder included. The library puts `common.metal` and the constants HALO, TILE, ROWS
// and STREAMS in front of this file, and behind it one instance of `conv` for each kind of convolution in the model.
//
// Tensors are [HALO + time + HALO][channel], with zeros in the halos of everything that is convolved. That order makes
// a convolution a sum of matrix products, one per tap: a tile of consecutive steps, starting where the tap reads,
// times that tap's weights. Weights are [tap][input][output]. The output may leave room for more channels behind its
// own.

// y = conv(x) + bias [+ y]. The bulk of all work.
//
// Products of half-precision numbers, added up in single precision. Each SIMD group computes TILE steps of WIDTH
// channels. On an M5, 16 steps are 1.5 times faster than 32 for nano and 1.1 times for pico. Of 96 channels, 32 at a
// time are as fast as all; 48 channels are best left together.
//
// With `float` as the NUMBER all of it is in single precision.
template <int INPUTS, int OUTPUTS, int TAPS, int WIDTH, typename Number = half>
[[kernel]] void conv(device Number* x [[buffer(0)]], device Number* weights [[buffer(1)]],
                     device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                     constant Push& p [[buffer(4)]], uint group [[threadgroup_position_in_grid]]) {
  using Steps = tensor<device Number, extents<int, INPUTS, TILE>, tensor_inline>;
  using Weights = tensor<device Number, extents<int, WIDTH, INPUTS>, tensor_inline>;
  using Out = tensor<device float, extents<int, WIDTH, TILE>, tensor_inline>;
  constexpr auto descriptor =
      matmul2d_descriptor(TILE, WIDTH, INPUTS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> product;

  const int parts = OUTPUTS / WIDTH, t = int(group) / parts * TILE, c = int(group) % parts * WIDTH;
  Out out(y + (HALO + p.shift + t * p.stride) * p.width + c, extents<int, WIDTH, TILE>(),
          array<int, 2>{1, p.stride * p.width});
  auto sum = product.template get_destination_cooperative_tensor<Steps, Weights, float>();
  if (p.flag != 0) sum.load(out);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < sum.get_capacity(); ++i) {
    if (!sum.is_valid_element(i)) continue;
    const float b = bias[c + sum.get_multidimensional_index(i)[0]];
    sum[i] = p.flag != 0 ? sum[i] + b : b;
  }
  #pragma clang loop unroll(full)
  for (int k = 0; k < TAPS; ++k) {
    Steps steps(x + (HALO + t - p.pad + k * p.dilation) * INPUTS, extents<int, INPUTS, TILE>(),
                array<int, 2>{1, INPUTS});
    Weights tap(weights + k * INPUTS * OUTPUTS + c, extents<int, WIDTH, INPUTS>(), array<int, 2>{1, OUTPUTS});
    product.run(steps, tap, sum);
  }
  sum.store(out);
}

// The other kernels compute one group of four channels per invocation.

// Sums and sums of squares over ROWS steps each, for `affine` to add up.
kernel void moments(device const float4* y [[buffer(0)]], device float4* moments [[buffer(1)]],
                    constant Push& p [[buffer(2)]], uint2 id [[thread_position_in_grid]],
                    uint2 grid [[threads_per_grid]]) {
  float4 sum = 0, squares = 0;
  const int first = int(id.y) * ROWS, end = min(first + ROWS, p.len);
  for (int t = first; t < end; ++t) {
    const float4 v = y[(HALO + t) * int(grid.x) + int(id.x)];
    sum += v;
    squares += v * v;
  }
  const uint at = 2 * (id.y * grid.x + id.x);
  moments[at] = sum;
  moments[at + 1] = squares;
}

// Folds the moments and the style into one gain and offset per channel.
kernel void affine(device const float4* params [[buffer(0)]],  // bias, alpha, gain, offset
                   device const float4* moments [[buffer(1)]], device float4* affine [[buffer(2)]],
                   constant Push& p [[buffer(3)]], uint2 id [[thread_position_in_grid]],
                   uint2 grid [[threads_per_grid]]) {
  const uint c = id.x, channels = grid.x;
  float4 sum = 0, squares = 0;
  for (uint g = 0; g < uint(p.groups); ++g) {
    sum += moments[2 * (g * channels + c)];
    squares += moments[2 * (g * channels + c) + 1];
  }
  const float4 mean = sum / float(p.len), variance = max(squares / float(p.len) - mean * mean, 0.0f);
  const float4 gain = params[2 * channels + c] * rsqrt(variance + 1e-5f);
  affine[2 * c] = gain;
  affine[2 * c + 1] = params[3 * channels + c] - mean * gain;
}

// sin(a)^2, whose period is pi: a polynomial for one half of the sine, as in the Vulkan shaders.
static float4 sin_squared(float4 a) {
  float4 r = a * 0.318309886f;
  r -= rint(r);
  const float4 z = r * r;
  const float4 s = r * (3.14159265f + z * (-5.16771278f + z * (2.55016404f + z * (-0.59926453f +
                   z * (0.08214589f - z * 0.00737043f)))));
  return s * s;
}

// x = v + sin(alpha v)^2 / alpha with v = gain y + offset, rounded to half precision.
kernel void snake(device const float4* y [[buffer(0)]], device const float4* params [[buffer(1)]],
                  device const float4* affine [[buffer(2)]], device half4* x [[buffer(3)]],
                  constant Push& p [[buffer(4)]], uint2 id [[thread_position_in_grid]],
                  uint2 grid [[threads_per_grid]]) {
  const uint at = id.y * grid.x + id.x;
  const int t = int(id.y) - HALO;
  if (t < 0 || t >= p.len) {
    x[at] = 0;
    return;
  }
  const float4 alpha = params[grid.x + id.x], v = y[at] * affine[2 * id.x] + affine[2 * id.x + 1];
  x[at] = half4(v + sin_squared(alpha * v) / alpha);
}

// v = leaky_relu(gain y + offset) for one step.
static float4 activated(device const float4* y, device const float4* affine, constant Push& p, uint2 at,
                        uint channels) {
  const float4 v = y[at.y * channels + at.x] * affine[2 * at.x] + affine[2 * at.x + 1];
  return select(v, v * p.scale, v < 0.0f);
}

// x = leaky_relu(gain y + offset), rounded to half precision.
kernel void leaky(device const float4* y [[buffer(0)]], device const float4* affine [[buffer(1)]],
                  device half4* x [[buffer(2)]], constant Push& p [[buffer(3)]],
                  uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const int t = int(id.y) - HALO;
  const bool inside = t >= 0 && t < p.len;
  x[id.y * grid.x + id.x] = inside ? half4(activated(y, affine, p, id, grid.x)) : half4(0);
}

// Like `leaky`, and then a transposed convolution with three taps and stride 2, for every channel by itself. It doubles
// the time axis.
kernel void leaky_double(device const float4* y [[buffer(0)]], device const float4* affine [[buffer(1)]],
                         device const float4* weights [[buffer(2)]],  // [channel][three taps and the bias]
                         device half4* x [[buffer(3)]], constant Push& p [[buffer(4)]],
                         uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const uint at = id.y * grid.x + id.x;
  const int t = int(id.y) - HALO;
  if (t < 0 || t >= p.len) {
    x[at] = 0;
    return;
  }
  const uint2 from(id.x, HALO + t / 2);
  device const float4* w = weights + 4 * id.x;
  float4 v = activated(y, affine, p, from, grid.x);
  if (t % 2 == 0) {
    v = w[1] * v;
  } else {
    // The last output looks at the zero after the input.
    const float4 next = t + 1 < p.len ? activated(y, affine, p, from + uint2(0, 1), grid.x) : float4(0);
    v = w[0] * next + w[2] * v;
  }
  x[at] = half4(v + w[3]);
}

// a = b = a + upsampled. With p.flag, the output starts with an extra copy of its second step.
kernel void add(device const float4* upsampled [[buffer(0)]], device float4* a [[buffer(1)]],
                device float4* b [[buffer(2)]], constant Push& p [[buffer(3)]],
                uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const int t = int(id.y), from = p.flag == 0 ? t : t == 0 ? 1 : t - 1;
  const uint at = uint(HALO + t) * grid.x + id.x;
  const float4 v = a[at] + upsampled[uint(HALO + from) * grid.x + id.x];
  a[at] = v;
  b[at] = v;
}

// For the third stream, which `add` has no room for.
kernel void copy(device const float4* a [[buffer(0)]], device float4* b [[buffer(1)]],
                 constant Push& p [[buffer(2)]], uint2 id [[thread_position_in_grid]],
                 uint2 grid [[threads_per_grid]]) {
  const uint at = (uint(HALO) + id.y) * grid.x + id.x;
  b[at] = a[at];
}

// x = leaky_relu of the average of a, b and, if there are three streams, c, rounded to half precision or not.
template <typename Result>
[[kernel]] void average(device const float4* a [[buffer(0)]], device const float4* b [[buffer(1)]],
                    device const float4* c [[buffer(2)]], device Result* x [[buffer(3)]],
                    constant Push& p [[buffer(4)]],
                    uint2 id [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const uint at = id.y * grid.x + id.x;
  const int t = int(id.y) - HALO;
  if (t < 0 || t >= p.len) {
    x[at] = 0;
    return;
  }
  const float4 v = STREAMS == 3 ? (a[at] + b[at] + c[at]) / 3.0f : (a[at] + b[at]) / 2.0f;
  x[at] = Result(select(v, v * p.scale, v < 0.0f));
}
template [[host_name("average")]] [[kernel]] decltype(average<half4>) average<half4>;
template [[host_name("average_singles")]] [[kernel]] decltype(average<float4>) average<float4>;
