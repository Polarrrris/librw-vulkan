#include "vkframe.h"
#include "vkworld.h"

namespace {
#include "vkpost.inc"

struct Code { const uint32_t *words; size_t bytes; };
#define CODE(name) {name, sizeof(name)}
const Code fragments[RWVK_POST_VARIANTS] = {CODE(spv_present_fs), CODE(spv_present_fxaa_fs), CODE(spv_present_smooth_fs),
                                            CODE(spv_present_smooth_fxaa_fs)};
#undef CODE
}

VkResult rwvkGpuPresentPipeline(RwvkGpu *g, VkPipelineCache cache, VkPipelineLayout layout, VkFormat format,
                                uint32_t flags, VkPipeline *out)
{
    if (!g || flags >= RWVK_POST_VARIANTS) return VK_ERROR_INITIALIZATION_FAILED;
    const VkDevice device = rwvkGpuDevice(g);
    VkShaderModule vertex = VK_NULL_HANDLE, fragment = VK_NULL_HANDLE;
    VkResult r = rwvkModule(device, spv_present_vs, sizeof(spv_present_vs), &vertex);
    if (r == VK_SUCCESS) r = rwvkModule(device, fragments[flags].words, fragments[flags].bytes, &fragment);
    if (r == VK_SUCCESS) r = rwvkGpuPostPipeline(g, cache, layout, format, vertex, fragment, out);
    vkDestroyShaderModule(device, vertex, nullptr);
    vkDestroyShaderModule(device, fragment, nullptr);
    return r;
}
