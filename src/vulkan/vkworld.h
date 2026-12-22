// Render-thread context for hosts with an existing Vulkan 1.3 device.
#pragma once
#include "vkborrow.h"
#include <stddef.h>

struct RwvkWorld;
struct RwvkWorldStats {
    uint32_t modules, programs, pipelines, duplicates;
    uint64_t draws, indexed, quads, descriptors, hits;
    uint64_t vertexBuffers, indexBuffers, staged, uploadBytes;
};
// Host suballocation and optional frame-ring source. The writable pointer
// already includes the offset of the suballocation or staging slice.
struct RwvkStorage {
    VkDeviceMemory memory;
    VkDeviceSize offset;
    void *writable;
    VkCommandBuffer upload;
    VkBuffer source;
    VkDeviceSize sourceOffset;
};
typedef bool (*RwvkReserve)(void *, const VkMemoryRequirements *, RwvkStorage *);
struct RwvkProgram {
    VkShaderModule vertex, fragment;
    uint32_t id;
};
typedef VkShaderModule (*RwvkCompile)(void *context, bool vertex);

#if defined(__GNUC__)
#define RWVK_WORLD __attribute__((visibility("default")))
#else
#define RWVK_WORLD
#endif
extern "C" {
RWVK_WORLD RwvkWorld *rwvkWorldOpen(VkPhysicalDevice gpu, VkDevice device);
// Call only after all pipeline workers and device work have finished.
RWVK_WORLD void rwvkWorldClose(RwvkWorld *world, RwvkWorldStats *stats);
RWVK_WORLD VkDevice rwvkWorldDevice(const RwvkWorld *world);
RWVK_WORLD VkResult rwvkModule(VkDevice device, const uint32_t *code, size_t bytes, VkShaderModule *out);
// Cached by each stage's key bytes. The callback transfers ownership on success.
RWVK_WORLD bool rwvkProgram(RwvkWorld *world, const char *vs, size_t nv, const char *fs, size_t nf,
                            RwvkCompile compile, void *context, RwvkProgram *out);
// The host owns the reservation even on failure. Success transfers the buffer
// to the host for retirement with that allocation after frame completion.
RWVK_WORLD VkResult rwvkWorldStaticBuffer(RwvkWorld *world, const void *data, VkDeviceSize bytes,
                                         VkBufferUsageFlags usage, bool staged, RwvkReserve reserve,
                                         void *context, VkBuffer *out);
// With a valid world a new candidate transfers ownership, even on key rejection.
RWVK_WORLD VkPipeline rwvkWorldPipeline(RwvkWorld *world, const void *key, size_t length, VkPipeline candidate);
// Without VK_KHR_push_descriptor: sets of this layout (rwvkGpuLayout's), a pool of them a frame.
// rwvkWorldFrame once the frame's last use is over. The null push below then takes them.
RWVK_WORLD void rwvkWorldSets(RwvkWorld *, VkDescriptorSetLayout, uint32_t frames);
RWVK_WORLD void rwvkWorldFrame(RwvkWorld *, uint32_t frame);
RWVK_WORLD bool rwvkWorldDescriptors(RwvkWorld *world, VkCommandBuffer cmd, VkPipelineLayout layout,
                                     PFN_vkCmdPushDescriptorSetKHR push, const VkDescriptorBufferInfo *uniform,
                                     const VkDescriptorImageInfo *images, uint32_t mask);
RWVK_WORLD bool rwvkWorldDraw(RwvkWorld *world, VkCommandBuffer cmd, const RwvkStreams *streams, VkBuffer indices,
                              VkDeviceSize offset, uint32_t first, uint32_t count, bool quads);
}
#undef RWVK_WORLD
