// The convolution of block_conv.comp in OpenCL, to compare the two APIs on one phone. Same algorithm: fp16 texel
// buffers in, fp16 sums over the taps, fp32 sums over the channels, fp32 out. No residual or moments.
//   cl_conv_bench BUNDLE.bin [reps] [steps]
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

// The few OpenCL 2.0 declarations needed; the NDK has no OpenCL headers.
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef void* H;
struct ImageFormat { cl_uint order, type; };
struct ImageDesc { cl_uint type; size_t width, height, depth, array, row, slice; cl_uint mips, samples; H buffer; };

static const char* SOURCE = R"(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define HALO 32
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void conv(__read_only image1d_buffer_t x, __read_only image1d_buffer_t w, __global float4* restrict y,
                   __constant float4* bias, int len, int stride, int dilation) {
  int co = get_global_id(1), t = get_global_id(0) * STEPS;
  float4 sum[STEPS];
  for (int j = 0; j < STEPS; ++j) sum[j] = bias[co];
  int wi = co * C4 * K * 4;
  for (int ci = 0; ci < C4; ++ci) {
    half4 a[STEPS];
    for (int j = 0; j < STEPS; ++j) a[j] = (half4)(0);
    int xi = ci * stride + HALO + t - (K - 1) * dilation / 2;
    for (int k = 0; k < K; ++k, wi += 4, xi += dilation) {
      half4 w0 = read_imageh(w, wi), w1 = read_imageh(w, wi + 1), w2 = read_imageh(w, wi + 2), w3 = read_imageh(w, wi + 3);
      for (int j = 0; j < STEPS; ++j) {
        half4 v = read_imageh(x, xi + j);
        a[j] += w0 * v.x + w1 * v.y + w2 * v.z + w3 * v.w;
      }
    }
    for (int j = 0; j < STEPS; ++j) sum[j] += convert_float4(a[j]);
  }
  for (int j = 0; j < STEPS; ++j) if (t + j < len) y[co * stride + HALO + t + j] = sum[j];
}
)";

int main(int argc, char** argv) {
  const int reps = argc > 2 ? std::atoi(argv[2]) : 20, steps = argc > 3 ? std::atoi(argv[3]) : 2;
  void* lib = dlopen("libOpenCL.so", RTLD_NOW);
  if (!lib) lib = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW);
  if (!lib) { std::fprintf(stderr, "%s\n", dlerror()); return 1; }
#define FN(name, ret, ...) auto name = (ret(*)(__VA_ARGS__))dlsym(lib, #name)
  FN(clGetPlatformIDs, cl_int, cl_uint, H*, cl_uint*);
  FN(clGetDeviceIDs, cl_int, H, cl_ulong, cl_uint, H*, cl_uint*);
  FN(clGetDeviceInfo, cl_int, H, cl_uint, size_t, void*, size_t*);
  FN(clCreateContext, H, const intptr_t*, cl_uint, const H*, void*, void*, cl_int*);
  FN(clCreateCommandQueue, H, H, H, cl_ulong, cl_int*);
  FN(clCreateBuffer, H, H, cl_ulong, size_t, void*, cl_int*);
  FN(clCreateImage, H, H, cl_ulong, const ImageFormat*, const ImageDesc*, void*, cl_int*);
  FN(clCreateProgramWithSource, H, H, cl_uint, const char**, const size_t*, cl_int*);
  FN(clBuildProgram, cl_int, H, cl_uint, const H*, const char*, void*, void*);
  FN(clGetProgramBuildInfo, cl_int, H, H, cl_uint, size_t, void*, size_t*);
  FN(clCreateKernel, H, H, const char*, cl_int*);
  FN(clSetKernelArg, cl_int, H, cl_uint, size_t, const void*);
  FN(clEnqueueNDRangeKernel, cl_int, H, H, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const H*, H*);
  FN(clEnqueueReadBuffer, cl_int, H, H, cl_uint, size_t, size_t, void*, cl_uint, const H*, H*);
  FN(clFinish, cl_int, H);
  cl_int e = 0;
  auto ok = [&](const char* what) { if (e) { std::fprintf(stderr, "%s: error %d\n", what, e); std::exit(1); } };

  std::ifstream in(argv[1], std::ios::binary);
  int head[3], dilation;
  in.read((char*)head, 12);
  const int C = head[0], K = head[1], L = head[2], C4 = C / 4, HALO = 32, stride = L + 2 * HALO;
  std::vector<float> x((size_t)C * L), w((size_t)C * C * K), bias(C);
  in.read((char*)x.data(), x.size() * 4).read((char*)&dilation, 4).read((char*)w.data(), w.size() * 4).read((char*)bias.data(), C * 4);
  if (!in) return 1;
  std::vector<__fp16> xh((size_t)C * stride), wh(w.size());
  for (int c = 0; c < C; ++c)
    for (int t = 0; t < L; ++t) xh[((size_t)c / 4 * stride + HALO + t) * 4 + c % 4] = x[(size_t)c * L + t];
  for (int co = 0; co < C; ++co)
    for (int ci = 0; ci < C; ++ci)
      for (int k = 0; k < K; ++k)
        wh[((((size_t)co / 4 * C4 + ci / 4) * K + k) * 4 + ci % 4) * 4 + co % 4] = w[((size_t)co * C + ci) * K + k];

  H platform, device;
  e = clGetPlatformIDs(1, &platform, nullptr); ok("platform");
  e = clGetDeviceIDs(platform, 4 /* GPU */, 1, &device, nullptr); ok("device");
  char version[256] = {};
  clGetDeviceInfo(device, 0x102F, sizeof version, version, nullptr);
  H ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &e); ok("context");
  H queue = clCreateCommandQueue(ctx, device, 0, &e); ok("queue");
  const cl_ulong READ = 4 | 32 /* read only, copy host */;
  H bx = clCreateBuffer(ctx, READ, xh.size() * 2, xh.data(), &e); ok("x");
  H bw = clCreateBuffer(ctx, READ, wh.size() * 2, wh.data(), &e); ok("w");
  H bb = clCreateBuffer(ctx, READ, C * 4, bias.data(), &e); ok("bias");
  H by = clCreateBuffer(ctx, 1, (size_t)C * stride * 4, nullptr, &e); ok("y");
  ImageFormat rgba16f{0x10B5, 0x10DD};
  auto image = [&](H buffer, size_t values) {
    ImageDesc d{};
    d.type = 0x10F6;  // IMAGE1D_BUFFER
    d.width = values / 4;
    d.buffer = buffer;
    H i = clCreateImage(ctx, 4, &rgba16f, &d, nullptr, &e); ok("image");
    return i;
  };
  H ix = image(bx, xh.size()), iw = image(bw, wh.size());
  H program = clCreateProgramWithSource(ctx, 1, &SOURCE, nullptr, &e); ok("program");
  std::string options = "-cl-std=CL2.0 -cl-mad-enable -DC4=" + std::to_string(C4) + " -DK=" + std::to_string(K) + " -DSTEPS=" + std::to_string(steps);
  auto t0 = std::chrono::steady_clock::now();
  if (clBuildProgram(program, 1, &device, options.c_str(), nullptr, nullptr)) {
    std::vector<char> log(1 << 16);
    clGetProgramBuildInfo(program, device, 0x1183, log.size() - 1, log.data(), nullptr);
    std::fprintf(stderr, "%s\n", log.data());
    return 1;
  }
  H kernel = clCreateKernel(program, "conv", &e); ok("kernel");
  auto since = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  double compile = since();
  clSetKernelArg(kernel, 0, sizeof(H), &ix);
  clSetKernelArg(kernel, 1, sizeof(H), &iw);
  clSetKernelArg(kernel, 2, sizeof(H), &by);
  clSetKernelArg(kernel, 3, sizeof(H), &bb);
  clSetKernelArg(kernel, 4, 4, &L);
  clSetKernelArg(kernel, 5, 4, &stride);
  clSetKernelArg(kernel, 6, 4, &dilation);
  size_t local[2] = {64, 1}, global[2] = {(size_t)(L + 64 * steps - 1) / (64 * steps) * 64, (size_t)C4};
  std::vector<double> times;
  for (int r = 0; r <= reps; ++r) {
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 6; ++i) { e = clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr); ok("run"); }
    e = clFinish(queue); ok("finish");
    if (r) times.push_back(since());
  }
  std::vector<float> y((size_t)C * stride);
  e = clEnqueueReadBuffer(queue, by, 1, 0, y.size() * 4, y.data(), 0, nullptr, nullptr); ok("read");
  double err = 0, ref = 0;
  for (int co = 0; co < C; co += 5)
    for (int t = 0; t < L; t += 13) {
      double want = bias[co];
      for (int ci = 0; ci < C; ++ci)
        for (int k = 0; k < K; ++k) {
          int at = t + (k - (K - 1) / 2) * dilation;
          if (at >= 0 && at < L) want += (double)w[((size_t)co * C + ci) * K + k] * x[(size_t)ci * L + at];
        }
      double d = y[((size_t)co / 4 * stride + HALO + t) * 4 + co % 4] - want;
      err += d * d;
      ref += want * want;
    }
  std::sort(times.begin(), times.end());
  double ms = times[times.size() / 2], macs = 6.0 * C * C * K * L;
  std::printf("OpenCL (%s) C=%d K=%d L=%d steps %d compile %.0f ms | six convs median %.2f min %.2f ms (%.0f GMAC/s) | rel err %.1e\n",
              version, C, K, L, steps, compile, ms, times[0], macs / ms / 1e6, std::sqrt(err / ref));
}
