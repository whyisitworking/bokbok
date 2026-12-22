// Feasibility test for a GPU vocoder: a whole residual block (norms, Snake, six convolutions), checked against
// PyTorch's answer.   vk_block_bench SHADER_DIR BUNDLE.bin [reps] [steps]     Bundles: block_bundle.py
#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define VK(x) \
  do { if (VkResult r_ = (x)) { std::fprintf(stderr, "%s failed: %d\n", #x, r_); std::exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties mp;
struct Buf { VkBuffer b; VkDeviceMemory m; void* p; size_t n; VkBufferView view; };

static Buf make(size_t bytes, bool texel = false) {
  Buf b{};
  b.n = bytes;
  VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  ci.size = bytes;
  ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | (texel ? VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT : 0);
  VK(vkCreateBuffer(dev, &ci, nullptr, &b.b));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, b.b, &mr);
  uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, i = 0;
  while (i < mp.memoryTypeCount && !((mr.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & want) == want)) ++i;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, i};
  VK(vkAllocateMemory(dev, &ai, nullptr, &b.m));
  VK(vkBindBufferMemory(dev, b.b, b.m, 0));
  VK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.p));
  std::memset(b.p, 0, bytes);
  if (texel) {
    VkBufferViewCreateInfo vi{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
    vi.buffer = b.b;
    vi.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    vi.range = VK_WHOLE_SIZE;
    VK(vkCreateBufferView(dev, &vi, nullptr, &b.view));
  }
  return b;
}

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  const std::string dir = argv[1];
  const int reps = argc > 3 ? std::atoi(argv[3]) : 20, steps = argc > 4 ? std::atoi(argv[4]) : 4;
  std::ifstream in(argv[2], std::ios::binary);
  auto read = [&](void* p, size_t n) { if (!in.read((char*)p, n)) { std::fprintf(stderr, "short bundle\n"); std::exit(1); } };
  int head[3];
  read(head, 12);
  const int C = head[0], K = head[1], L = head[2], C4 = C / 4, HALO = 32, stride = L + 2 * HALO;
  std::vector<float> x((size_t)C * L), want((size_t)C * L);
  read(x.data(), x.size() * 4);

  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance inst;
  VK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t one = 1;
  VkPhysicalDevice pd;
  vkEnumeratePhysicalDevices(inst, &one, &pd);
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(pd, &props);
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  float prio = 1;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueCount = 1;  // family 0 computes on Adreno
  qci.pQueuePriorities = &prio;
  VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, &s16};
  VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f16};
  vkGetPhysicalDeviceFeatures2(pd, &feats);
  const char* exts[] = {"VK_KHR_shader_float16_int8"};
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feats};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = 1;
  dci.ppEnabledExtensionNames = exts;
  VK(vkCreateDevice(pd, &dci, nullptr, &dev));
  VkQueue queue;
  vkGetDeviceQueue(dev, 0, 0, &queue);

  // 0: activated input (fp16), 1: weights, 2: output, 3: parameters, 4: moments, 5: affine
  const VkDescriptorType T = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, S = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  auto layout = [&](VkDescriptorType t0, VkDescriptorSetLayout& dl, VkPipelineLayout& pl) {
    VkDescriptorSetLayoutBinding b[6];
    for (uint32_t i = 0; i < 6; ++i) b[i] = {i, i == 0 ? t0 : i == 1 ? T : S, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, b};
    VK(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dl));
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dl, 1, &pr};
    VK(vkCreatePipelineLayout(dev, &pi, nullptr, &pl));
  };
  VkDescriptorSetLayout dlT, dlS;
  VkPipelineLayout plT, plS;
  layout(T, dlT, plT);
  layout(S, dlS, plS);
  double compile = 0;
  auto pipeline = [&](const std::string& name, VkPipelineLayout pl) {
    std::ifstream f(dir + "/" + name + ".spv", std::ios::binary);
    std::vector<char> code((std::istreambuf_iterator<char>(f)), {});
    if (code.empty()) { std::fprintf(stderr, "no shader %s\n", name.c_str()); std::exit(1); }
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size(), (uint32_t*)code.data()};
    VkShaderModule sm;
    VK(vkCreateShaderModule(dev, &mi, nullptr, &sm));
    int spec[2] = {C4, K};
    VkSpecializationMapEntry me[2] = {{0, 0, 4}, {1, 4, 4}};
    VkSpecializationInfo si{2, me, 8, spec};
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", &si};
    ci.layout = pl;
    VkPipeline p;
    auto t0 = std::chrono::steady_clock::now();
    VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
    compile += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return p;
  };
  VkPipeline conv = pipeline("block_conv", plT), moments = pipeline("block_moments", plT),
             affine = pipeline("block_affine", plT), snake = pipeline("block_snake", plS);

  const size_t elements = (size_t)C4 * stride;
  const int groups = (L + 64 * steps - 1) / (64 * steps);
  Buf act = make(elements * 8, true), stream = make(elements * 16), middle = make(elements * 16),
      mom = make((size_t)groups * C4 * 32), aff = make(C4 * 32);
  struct Layer { int dilation; Buf w, params; } layers[6];
  for (auto& l : layers) {
    std::vector<float> w((size_t)C * C * K), v(C);
    read(&l.dilation, 4);
    read(w.data(), w.size() * 4);
    l.w = make(w.size() * 2, true);
    l.params = make((size_t)C * 16);
    __fp16* out = (__fp16*)l.w.p;
    for (int co = 0; co < C; ++co)
      for (int ci = 0; ci < C; ++ci)
        for (int k = 0; k < K; ++k)
          out[((((size_t)co / 4 * C4 + ci / 4) * K + k) * 4 + ci % 4) * 4 + co % 4] = w[((size_t)co * C + ci) * K + k];
    read(l.params.p, (size_t)C * 16);  // bias, alpha, gain, offset
  }
  read(want.data(), want.size() * 4);

  VkDescriptorPoolSize sizes[2] = {{T, 64}, {S, 128}};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 24, 2, sizes};
  VkDescriptorPool pool;
  VK(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
  auto bind = [&](VkDescriptorSetLayout dl, bool texel0, Layer& l, Buf& y) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &dl};
    VkDescriptorSet ds;
    VK(vkAllocateDescriptorSets(dev, &ai, &ds));
    Buf* bufs[6] = {&act, &l.w, &y, &l.params, &mom, &aff};
    VkDescriptorBufferInfo bi[6];
    VkWriteDescriptorSet wr[6];
    for (uint32_t i = 0; i < 6; ++i) {
      bi[i] = {bufs[i]->b, 0, VK_WHOLE_SIZE};
      bool tex = i == 1 || (i == 0 && texel0);
      wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0, 1, tex ? T : S, nullptr, &bi[i], tex ? &bufs[i]->view : nullptr};
    }
    vkUpdateDescriptorSets(dev, 6, wr, 0, nullptr);
    return ds;
  };
  struct Sets { VkDescriptorSet fold, snake, conv; } sets[6];
  for (int i = 0; i < 6; ++i) {
    Buf &from = i % 2 ? middle : stream, &to = i % 2 ? stream : middle;
    sets[i] = {bind(dlT, true, layers[i], from), bind(dlS, false, layers[i], from), bind(dlT, true, layers[i], to)};
  }

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  VkCommandPool cp;
  VK(vkCreateCommandPool(dev, &cpi, nullptr, &cp));
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
  VkCommandBuffer cb;
  VK(vkAllocateCommandBuffers(dev, &cai, &cb));
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 32, 0};
  VkQueryPool qp;
  VK(vkCreateQueryPool(dev, &qpi, nullptr, &qp));
  uint32_t stamps = 0;
  auto dispatch = [&](VkPipeline p, VkPipelineLayout pl, VkDescriptorSet ds, int dilation, int residual, uint32_t gx, uint32_t gy) {
    int push[4] = {L, stride, dilation, residual};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, push);
    vkCmdDispatch(cb, gx, gy, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, stamps++);
  };
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  VK(vkBeginCommandBuffer(cb, &bi));
  vkCmdResetQueryPool(cb, qp, 0, 32);
  vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, stamps++);
  dispatch(moments, plT, sets[0].fold, 1, 0, groups, C4);
  for (int i = 0; i < 6; ++i) {
    dispatch(affine, plT, sets[i].fold, 1, groups, (C4 + 63) / 64, 1);
    dispatch(snake, plS, sets[i].snake, 1, 0, (L + 63) / 64, C4);
    dispatch(conv, plT, sets[i].conv, layers[i].dilation, i % 2, groups, C4);
  }
  VK(vkEndCommandBuffer(cb));
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  VK(vkCreateFence(dev, &fi, nullptr, &fence));

  std::vector<double> times;
  double part[3] = {};  // moments and affine, snake, conv
  float* s = (float*)stream.p;
  for (int r = 0; r <= reps; ++r) {
    for (int c = 0; c < C; ++c)
      for (int t = 0; t < L; ++t) s[((size_t)c / 4 * stride + HALO + t) * 4 + c % 4] = x[(size_t)c * L + t];
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    auto t0 = std::chrono::steady_clock::now();
    VK(vkQueueSubmit(queue, 1, &si, fence));
    VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    VK(vkResetFences(dev, 1, &fence));
    if (!r) continue;  // warm-up
    times.push_back(ms);
    uint64_t q[32];
    VK(vkGetQueryPoolResults(dev, qp, 0, stamps, sizeof q, q, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    auto span = [&](int i) { return (q[i] - q[i - 1]) * props.limits.timestampPeriod * 1e-6; };
    part[0] += span(1);
    for (int i = 0; i < 6; ++i) part[0] += span(2 + 3 * i), part[1] += span(3 + 3 * i), part[2] += span(4 + 3 * i);
  }
  double err = 0, ref = 0;
  for (int c = 0; c < C; ++c)
    for (int t = 0; t < L; ++t) {
      double w = want[(size_t)c * L + t], d = s[((size_t)c / 4 * stride + HALO + t) * 4 + c % 4] - w;
      err += d * d;
      ref += w * w;
    }
  std::sort(times.begin(), times.end());
  double ms = times[times.size() / 2], macs = 6.0 * C * C * K * L;
  std::printf("%s C=%d K=%d L=%d compile %.0f ms | block median %.2f min %.2f ms = %.3f ms per audio s (%.0f GMAC/s) | "
              "GPU ms: norm %.2f snake %.2f conv %.2f (%.0f GMAC/s) | rel err %.1e\n",
              props.deviceName, C, K, L, compile, ms, times[0], ms / (L / (C == 48 || C == 32 ? 4800.0 : 800.0)), macs / ms / 1e6,
              part[0] / reps, part[1] / reps, part[2] / reps, macs / (part[2] / reps) / 1e6, std::sqrt(err / ref));
}
