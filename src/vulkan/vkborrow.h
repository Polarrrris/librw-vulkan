// Recording into an existing renderer. No engine, window, queue submission or device ownership.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#if defined(__GNUC__)
#define RWVK_API __attribute__((visibility("default")))
#else
#define RWVK_API
#endif

struct RwvkIm2DLayout {
    unsigned stride, color, uv;
};

// A host prepares its own render scope, descriptors and pipeline. The bindings
// and offsets are consumed synchronously; buffers live through GPU completion.
struct RwvkStreams {
    uint32_t slots;
    const VkBuffer *buffers;
    const VkDeviceSize *offsets;
};

// Borrow an aligned frame allocation and the active pass. The callback binds
// the host shader and descriptors after validation, before any draw is recorded.
struct RwvkIm2DBatch {
    uint32_t primitive; // RenderWare line list through triangle fan (1..5)
    const void *vertices;
    uint32_t vertexBytes;
    const void *indices;
    uint32_t indexCount;
    uint32_t indexBytes;
    VkBuffer buffer;
    VkDeviceSize offset, capacity;
    void *mapped;
    VkCommandBuffer (*prepare)(VkPrimitiveTopology, const RwvkIm2DLayout *);
};

// Handles belong to one device. The caller owns cache synchronization and
// retires the returned pipeline after the last frame using it has completed.
struct RwvkPipeline {
    VkPipelineLayout layout;
    VkRenderPass pass;
    const void *next; // dynamic rendering when pass is null
    VkShaderModule vertex, fragment;
    VkPrimitiveTopology topology;
    VkSampleCountFlagBits samples;
    const VkPipelineVertexInputStateCreateInfo *input;
    const VkPipelineRasterizationStateCreateInfo *raster;
    const VkPipelineDepthStencilStateCreateInfo *depth;
    const VkPipelineColorBlendAttachmentState *color;
    const VkPipelineDynamicStateCreateInfo *dynamic;
};

extern "C" {
RWVK_API VkResult rwvkCreatePipeline(VkDevice device, VkPipelineCache cache, const RwvkPipeline *state,
                                    VkPipeline *pipeline);
// D3D9 XYZRHW + ARGB + UV to librw's immediate-mode format, without owning the output.
RWVK_API bool rwvkIm2D(const void *source, void *dest, unsigned count, unsigned stride, RwvkIm2DLayout *layout);
RWVK_API bool rwvkSubmitIm2D(const RwvkIm2DBatch *batch);
RWVK_API void rwvkRecordDraw(VkCommandBuffer cmd, const RwvkStreams *streams, VkBuffer indices,
                             VkDeviceSize offset, uint32_t first, uint32_t count, bool indexed);
}
#undef RWVK_API
