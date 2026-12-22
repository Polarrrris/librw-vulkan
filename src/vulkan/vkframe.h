#pragma once
#include "vkworld.h"

// Render-queue thread only. The host keeps the instance/device, surface and
// presentation policy. The GPU owns the swapchain and its views. One allocator, command pool and frame timeline per GPU.
struct RwvkGpu;
// A zero refresh disables timing. Previous is scoped to this swapchain.
struct RwvkPacing {
    uint64_t id, previous, refresh, domain;
    uint32_t stage;
    int limit;
    bool wait, lag;
};
struct RwvkPresentPlan { uint64_t waitId, target; uint32_t slots; };
struct RwvkSlot {
    VkCommandBuffer draw, upload;
    VkSemaphore acquire;
    VkFence fence;
};
struct RwvkSlice { VkBuffer buffer; VkDeviceSize offset; void *mapped; };
// One cache per shader and GPU lifetime. Zero-initialize before first use.
struct RwvkUniformSlice { VkDescriptorBufferInfo descriptor; uint32_t frame; };
struct RwvkImage { VkImage image; VkImageView sampled, attachment; };
// Borrowed handles valid until the next display creation attempt or GPU close.
struct RwvkDisplay {
    VkSwapchainKHR chain;
    uint32_t count;
    const VkImage *images;
    const VkImageView *views;
    const VkSemaphore *ready;
};
struct RwvkGpuStats {
    uint64_t buffers, freedBuffers, images, freedImages, samplers, slices, submits, waits, uploads, posts, passes;
    uint64_t swapchains, presents;
};
#define RWVK_GPU __attribute__((visibility("default")))
extern "C" {
RWVK_GPU VkResult rwvkGpuOpen(VkInstance, VkPhysicalDevice, VkDevice, VkQueue, uint32_t family,
                              uint32_t count, RwvkSlot *, RwvkGpu **);
// On final release only, after the queue and all compilation workers are idle.
RWVK_GPU void rwvkGpuClose(RwvkGpu *, RwvkGpuStats *);
RWVK_GPU VkDevice rwvkGpuDevice(const RwvkGpu *);
RWVK_GPU void rwvkGpuCounters(const RwvkGpu *, RwvkGpuStats *);
RWVK_GPU VkResult rwvkGpuLayout(RwvkGpu *, VkDescriptorSetLayout *, VkPipelineLayout *,
                                bool push = true); // Else rwvkWorldSets is to follow.
// The host selects extent, surface, pacing and mode. Replacement needs an idle device.
RWVK_GPU VkResult rwvkGpuDisplay(RwvkGpu *, const VkSwapchainCreateInfoKHR *, RwvkDisplay *);
RWVK_GPU VkResult rwvkGpuAcquire(RwvkGpu *, uint32_t *image);
RWVK_GPU VkResult rwvkGpuPresent(RwvkGpu *, uint32_t image, const void *timing);
RWVK_GPU RwvkPresentPlan rwvkPlanPresent(const RwvkPacing *);
RWVK_GPU VkResult rwvkGpuPresentPaced(RwvkGpu *, uint32_t image, const RwvkPacing *, RwvkPresentPlan *);
RWVK_GPU VkResult rwvkGpuBegin(RwvkGpu *, uint32_t slot);
RWVK_GPU VkResult rwvkGpuUploadBegin(RwvkGpu *);
// Whole color mip from rwvkStageMip. A draw-ordered copy ends active rendering;
// a queued upload leaves it alone and publishes the post-batch layout.
RWVK_GPU VkResult rwvkGpuWriteMip(RwvkGpu *, VkImage, VkBuffer, const VkBufferImageCopy *,
                                  bool usedByDraw, VkImageLayout *layout, bool *rendering);
// Bindings borrow existing images. The color image identifies the target even
// when rendering into a separate multisample surface. Shared depth is not owned.
RWVK_GPU VkResult rwvkGpuSetTarget(RwvkGpu *, VkImage color, VkImage depth, VkImage sharedColor, VkImage multisample);
RWVK_GPU bool rwvkGpuHasDepth(const RwvkGpu *, VkImage color);
RWVK_GPU VkResult rwvkGpuBeginTarget(RwvkGpu *, VkImage color, bool sampled, bool *needsResolve);
// A synchronous split resumes the same frame without invalidating its uniform slices.
RWVK_GPU VkResult rwvkGpuSubmit(RwvkGpu *, VkSemaphore present, bool resume);
RWVK_GPU VkResult rwvkGpuSlice(RwvkGpu *, VkDeviceSize bytes, VkDeviceSize alignment, RwvkSlice *);
RWVK_GPU VkResult rwvkGpuUniform(RwvkGpu *, const void *data, size_t bytes, bool dirty, RwvkUniformSlice *);
RWVK_GPU VkResult rwvkGpuBuffer(RwvkGpu *, VkDeviceSize bytes, VkBufferUsageFlags, bool readback, RwvkSlice *);
RWVK_GPU VkResult rwvkGpuStatic(RwvkGpu *, RwvkWorld *, const void *, VkDeviceSize, VkBufferUsageFlags,
                                VkCommandBuffer upload, VkBuffer *);
RWVK_GPU void rwvkGpuReleaseBuffer(RwvkGpu *, VkBuffer, bool completed);
RWVK_GPU VkResult rwvkGpuImage(RwvkGpu *, const VkImageCreateInfo *, VkImageAspectFlags,
                               const VkComponentMapping *, RwvkImage *);
RWVK_GPU void rwvkGpuReleaseImage(RwvkGpu *, VkImage);
RWVK_GPU VkResult rwvkGpuSampler(RwvkGpu *, uint64_t key, const VkSamplerCreateInfo *, VkSampler *);
RWVK_GPU VkResult rwvkGpuPostPipeline(RwvkGpu *, VkPipelineCache, VkPipelineLayout, VkFormat,
                                      VkShaderModule, VkShaderModule, VkPipeline *);
// The swap's pass over the finished frame: the gamma table, optionally after FXAA, or read at
// 16 bits and dithered. The GPU owns the pipeline.
enum { RWVK_POST_FXAA = 1, RWVK_POST_SMOOTH = 2, RWVK_POST_VARIANTS = 4 };
RWVK_GPU VkResult rwvkGpuPresentPipeline(RwvkGpu *, VkPipelineCache, VkPipelineLayout, VkFormat, uint32_t flags,
                                         VkPipeline *);
RWVK_GPU bool rwvkGpuPost(RwvkGpu *, RwvkWorld *, VkPipelineLayout, PFN_vkCmdPushDescriptorSetKHR,
                          const VkDescriptorImageInfo *);
}
#undef RWVK_GPU
