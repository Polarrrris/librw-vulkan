#pragma once
#include "vkframe.h"

struct RwvkRenderState;
struct RwvkPipelineState {
    VkPrimitiveTopology topology;
    bool hasDepth;
    VkSampleCountFlagBits samples;
    VkFormat colorFormat;
    bool blend;
    VkBlendFactor src, dst, srcAlpha, dstAlpha;
    VkColorComponentFlags colorWriteMask;
    VkFormat formats[8];
    uint32_t strides[8];
};
// In-memory key only. Never hash struct padding or disabled inputs.
struct RwvkPipelineKey { uint32_t words[27]; };
struct RwvkDynamic {
    int32_t viewport[4], scissor[4];
    float shift[2]; // Of the viewport, for sampling elsewhere than in a pixel's middle.
    bool clip, bias, depthTest, depthWrite, stencil;
    VkCompareOp depthOp;
    VkStencilOpState ops;
    VkCullModeFlags cull;
    VkFrontFace front;
};
struct RwvkPresent {
    VkImage image;
    VkImageView view;
    VkExtent2D extent, source;
    VkImageView scene, ramp;
    VkSampler nearest, linear;
    bool fxaa;
    VkPipeline pipeline;
    VkPipelineLayout layout;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkBuffer capture;
};
#define RWVK_PASS __attribute__((visibility("default")))
extern "C" {
RWVK_PASS void rwvkPipelineMaterial(RwvkPipelineState *, const RwvkRenderState *, const VkFormat *, const uint32_t *);
RWVK_PASS void rwvkPipelineKey(uint32_t shader, const RwvkPipelineState *, RwvkPipelineKey *);
RWVK_PASS void rwvkPipelineBlend(const RwvkPipelineState *, VkPipelineColorBlendAttachmentState *);
RWVK_PASS void rwvkDynamic(VkCommandBuffer, VkExtent2D, const RwvkDynamic *);
RWVK_PASS void rwvkBeginTarget(VkCommandBuffer, VkExtent2D, VkImageView color, VkImageView depth, bool sampled);
RWVK_PASS void rwvkClearTarget(VkCommandBuffer, VkExtent2D, const int32_t *scissor,
                              const float *rgba, VkImageAspectFlags, float depth, uint32_t stencil);
RWVK_PASS void rwvkResolve(VkCommandBuffer, VkImage source, VkImage dest, VkExtent2D);
RWVK_PASS void rwvkBlit(VkCommandBuffer, VkImage source, VkImage dest, VkImageLayout, const VkImageBlit *);
RWVK_PASS void rwvkTransition(VkCommandBuffer, VkImage, VkImageAspectFlags, VkImageLayout oldLayout, VkImageLayout next);
// The display owns the acquired image, view and semaphore. A null pass ends
// a frame without a surface image (minimized or out of date).
RWVK_PASS VkResult rwvkFinishFrame(RwvkGpu *, RwvkWorld *, const RwvkPresent *);
RWVK_PASS VkResult rwvkReadPixels(RwvkGpu *, VkImage, VkImageLayout, VkFormat, VkExtent2D, VkRect2D, void *);
RWVK_PASS void rwvkInitTarget(VkCommandBuffer, VkImage, bool depthStencil);
RWVK_PASS bool rwvkClipBlit(const int32_t *rect, VkExtent2D source, VkExtent2D dest, VkImageBlit *);
RWVK_PASS bool rwvkPresentPass(RwvkGpu *, RwvkWorld *, VkCommandBuffer, const RwvkPresent *);
}
#undef RWVK_PASS
