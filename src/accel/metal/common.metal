// What `vocoder.metal`, `text.metal` and `chatterbox.metal` start with. The library puts their constants in front.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Push {
  int len;       // time steps of the output, or tokens
  int dilation;
  int pad;
  int stride;    // steps from one row of the output to the next; or tokens with padding
  int shift;     // of the output
  int flag;      // residual, mirror
  int groups;    // rows of moments
  int width;     // channels from one step to the next in the output of `conv`
  float scale;   // slope of a leaky ReLU, or what the attention's scores are multiplied by
  int start;     // for `chatterbox.metal`, which says what these two are
  int input_width;
};

// Which numbers of a matrix product an invocation holds is up to the GPU, and some of its places may hold none. Hence
// `is_valid_element` in front of every access: on an M5 all are valid, but nothing promises that for other GPUs.

// Computes x * weights + bias for TILE tokens, or steps, and WIDTH outputs, and hands every number to `store`, with its place in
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
