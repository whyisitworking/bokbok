// Feasibility spike for a GPU vocoder (Phase 3, step 5): time the dominant generator convolution on the
// phone's GPU through Vulkan compute, and check it against a CPU reference.
//   vk_conv_bench conv.spv [Cin K dil L reps]
#include <vulkan/vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

#define VK(x)                                                         \
  do {                                                                \
    VkResult r_ = (x);                                                \
    if (r_ != VK_SUCCESS) {                                           \
      std::fprintf(stderr, "%s failed: %d (line %d)\n", #x, r_, __LINE__); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

struct Buf {
  VkBuffer b;
  VkDeviceMemory m;
  void* p;
  size_t n;
};

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s conv.spv [Cin K dil L reps]\n", argv[0]); return 2; }
  const int C = argc > 2 ? std::atoi(argv[2]) : 48, K = argc > 3 ? std::atoi(argv[3]) : 11,
            dil = argc > 4 ? std::atoi(argv[4]) : 5, L = argc > 5 ? std::atoi(argv[5]) : 48000,
            reps = argc > 6 ? std::atoi(argv[6]) : 20;
  const int pad = (K * dil - dil) / 2, padx = 64, ldx = L + 2 * padx;

  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  ai.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &ai;
  VkInstance inst;
  VK(vkCreateInstance(&ici, nullptr, &inst));
  uint32_t nd = 1;
  VkPhysicalDevice pd;
  VK(vkEnumeratePhysicalDevices(inst, &nd, &pd));
  VkPhysicalDeviceProperties props;
  vkGetPhysicalDeviceProperties(pd, &props);
  std::printf("GPU: %s, max shared %u B\n", props.deviceName, props.limits.maxComputeSharedMemorySize);
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
  uint32_t qi = 0;
  while (qi < nq && !(qf[qi].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++qi;
  float prio = 1.f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = qi;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkPhysicalDeviceShaderFloat16Int8Features f16f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  feats.pNext = &f16f;
  vkGetPhysicalDeviceFeatures2(pd, &feats);
  std::printf("shaderFloat16: %u\n", f16f.shaderFloat16);
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &feats;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  VkDevice dev;
  VK(vkCreateDevice(pd, &dci, nullptr, &dev));
  VkQueue q;
  vkGetDeviceQueue(dev, qi, 0, &q);

  VkPhysicalDeviceMemoryProperties mp;
  vkGetPhysicalDeviceMemoryProperties(pd, &mp);
  auto mkbuf = [&](size_t bytes) {
    Buf b{};
    b.n = bytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VK(vkCreateBuffer(dev, &bci, nullptr, &b.b));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.b, &mr);
    uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t ti = 0;
    for (; ti < mp.memoryTypeCount; ++ti)
      if ((mr.memoryTypeBits & (1u << ti)) && (mp.memoryTypes[ti].propertyFlags & want) == want) break;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = ti;
    VK(vkAllocateMemory(dev, &mai, nullptr, &b.m));
    VK(vkBindBufferMemory(dev, b.b, b.m, 0));
    VK(vkMapMemory(dev, b.m, 0, bytes, 0, &b.p));
    return b;
  };
  Buf bx = mkbuf((size_t)C * ldx * 4), bw = mkbuf((size_t)C * C * K * 4), by = mkbuf((size_t)C * L * 4);
  std::mt19937 rng(1);
  std::normal_distribution<float> nd01(0.f, 1.f);
  float* X = (float*)bx.p;
  float* W = (float*)bw.p;
  std::memset(X, 0, bx.n);
  for (int c = 0; c < C; ++c)
    for (int t = 0; t < L; ++t) X[(size_t)c * ldx + padx + t] = nd01(rng);
  for (size_t i = 0; i < (size_t)C * C * K; ++i) W[i] = nd01(rng) / std::sqrt((float)C * K);

  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> spv((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = spv.size();
  smi.pCode = (const uint32_t*)spv.data();
  VkShaderModule sm;
  VK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
  VkDescriptorSetLayoutBinding bnd[3];
  for (int i = 0; i < 3; ++i) bnd[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dli.bindingCount = 3;
  dli.pBindings = bnd;
  VkDescriptorSetLayout dl;
  VK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dl));
  VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 * 4};
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &dl;
  pli.pushConstantRangeCount = 1;
  pli.pPushConstantRanges = &pcr;
  VkPipelineLayout pl;
  VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
  cpi.layout = pl;
  VkPipeline pipe;
  auto tc0 = std::chrono::steady_clock::now();
  VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));
  double compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = 1;
  dpi.poolSizeCount = 1;
  dpi.pPoolSizes = &ps;
  VkDescriptorPool dp;
  VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
  VkDescriptorSetAllocateInfo dsa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  dsa.descriptorPool = dp;
  dsa.descriptorSetCount = 1;
  dsa.pSetLayouts = &dl;
  VkDescriptorSet ds;
  VK(vkAllocateDescriptorSets(dev, &dsa, &ds));
  VkDescriptorBufferInfo dbi[3] = {{bx.b, 0, VK_WHOLE_SIZE}, {bw.b, 0, VK_WHOLE_SIZE}, {by.b, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet wr[3];
  for (int i = 0; i < 3; ++i) {
    wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wr[i].dstSet = ds;
    wr[i].dstBinding = i;
    wr[i].descriptorCount = 1;
    wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr[i].pBufferInfo = &dbi[i];
  }
  vkUpdateDescriptorSets(dev, 3, wr, 0, nullptr);

  VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpci.queueFamilyIndex = qi;
  VkCommandPool cp;
  VK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
  VkCommandBufferAllocateInfo cba{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cba.commandPool = cp;
  cba.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cba.commandBufferCount = 1;
  VkCommandBuffer cb;
  VK(vkAllocateCommandBuffers(dev, &cba, &cb));
  struct { int Cin, Cout, K, dil, pad, L, ldx, padx; } pc{C, C, K, dil, pad, L, ldx, padx};
  auto record = [&](int n) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    for (int i = 0; i < n; ++i) vkCmdDispatch(cb, (L + 255) / 256, C / (std::getenv("WG16") ? 16 : 8), 1);
    VK(vkEndCommandBuffer(cb));
  };
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  VK(vkCreateFence(dev, &fci, nullptr, &fence));
  auto run = [&](int n) {
    record(n);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    auto t0 = std::chrono::steady_clock::now();
    VK(vkQueueSubmit(q, 1, &si, fence));
    VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    VK(vkResetFences(dev, 1, &fence));
    VK(vkResetCommandBuffer(cb, 0));
    return ms;
  };
  run(1);  // warm-up
  double one = run(1);
  double many = run(reps);
  // check against CPU (double) on a few channels
  const float* Y = (const float*)by.p;
  double err = 0, ref = 0;
  for (int co = 0; co < C; co += 7)
    for (int t = 0; t < L; t += 13) {
      double acc = 0;
      for (int ci = 0; ci < C; ++ci)
        for (int k = 0; k < K; ++k) {
          int ti = t + k * dil - pad;
          if (ti >= 0 && ti < L) acc += (double)W[((size_t)co * C + ci) * K + k] * X[(size_t)ci * ldx + padx + ti];
        }
      err += (Y[(size_t)co * L + t] - acc) * (Y[(size_t)co * L + t] - acc);
      ref += acc * acc;
    }
  double macs = (double)C * C * K * L;
  std::printf("conv %dx%d k%d d%d L=%d: pipeline compile %.1f ms, 1 dispatch %.3f ms, %d dispatches %.3f ms -> %.1f GMAC/s, rel err %.1e\n",
              C, C, K, dil, L, compile_ms, one, reps, many, macs * reps / (many / 1e3) / 1e9, std::sqrt(err / ref));
  return 0;
}
