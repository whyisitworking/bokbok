// What `vocoder.metal` and `text.metal` start with. The library puts their constants in front.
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
};

// Which numbers of a matrix product an invocation holds is up to the GPU, and some of its places may hold none. Hence
// `is_valid_element` in front of every access: on an M5 all are valid, but nothing promises that for other GPUs.
