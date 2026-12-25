#include "vkpass.h"
#include "vkstream.h"
#include <algorithm>
#include <cmath>
#include <cstring>

void rwvkPipelineMaterial(RwvkPipelineState *st, const RwvkRenderState *state, const VkFormat *formats,
                          const uint32_t *strides)
{
    st->blend = state->blend;
    st->src = state->src;
    st->dst = state->dst;
    st->srcAlpha = state->srcAlpha;
    st->dstAlpha = state->dstAlpha;
    st->colorWriteMask = state->colorWriteMask;
    for (unsigned i = 0; i < 8; ++i) {
        st->formats[i] = formats[i];
        st->strides[i] = formats[i] == VK_FORMAT_UNDEFINED ? 0 : strides[i];
    }
}

void rwvkPipelineKey(uint32_t shader, const RwvkPipelineState *st, RwvkPipelineKey *out)
{
    auto *k = out->words;
    *k++ = shader;
    *k++ = st->topology;
    *k++ = st->hasDepth;
    *k++ = st->samples;
    *k++ = st->colorFormat;
    *k++ = st->colorWriteMask;
    *k++ = st->blend;
    *k++ = st->blend ? uint32_t(st->src) : 0;
    *k++ = st->blend ? uint32_t(st->dst) : 0;
    *k++ = st->blend ? uint32_t(st->srcAlpha) : 0;
    *k++ = st->blend ? uint32_t(st->dstAlpha) : 0;
    for (unsigned i = 0; i < 8; ++i) {
        *k++ = st->formats[i];
        *k++ = st->formats[i] == VK_FORMAT_UNDEFINED ? 0 : st->strides[i];
    }
}

void rwvkPipelineBlend(const RwvkPipelineState *st, VkPipelineColorBlendAttachmentState *out)
{
    *out = {st->blend, st->src, st->dst, VK_BLEND_OP_ADD, st->srcAlpha, st->dstAlpha,
            VK_BLEND_OP_ADD, st->colorWriteMask};
}

namespace {
VkRect2D clipped(VkExtent2D size, const int32_t *rect)
{
    VkRect2D result = {{0, 0}, size};
    if (!rect) return result;
    auto clip = [](int64_t x, uint32_t bound) { return std::max<int64_t>(0, std::min<int64_t>(bound, x)); };
    result.offset.x = int32_t(clip(rect[0], size.width));
    result.offset.y = int32_t(clip(rect[1], size.height));
    result.extent.width = uint32_t(std::max<int64_t>(0, clip(int64_t(rect[0]) + rect[2], size.width) - result.offset.x));
    result.extent.height = uint32_t(std::max<int64_t>(0, clip(int64_t(rect[1]) + rect[3], size.height) - result.offset.y));
    return result;
}
void order(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags writes,
           VkPipelineStageFlags dst, VkAccessFlags access)
{
    VkMemoryBarrier b = {};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = writes;
    b.dstAccessMask = access;
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
}
struct Scope { VkPipelineStageFlags stage; VkAccessFlags writes, reads; };
constexpr auto color = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto shaders = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
constexpr auto surfaceWrites = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
constexpr auto transferAccess = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
Scope scope(VkImageLayout l)
{
    switch (l) {
    case VK_IMAGE_LAYOUT_UNDEFINED: return {VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, 0};
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return {transfer, VK_ACCESS_TRANSFER_WRITE_BIT, 0};
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return {transfer, 0, VK_ACCESS_TRANSFER_READ_BIT};
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: return {shaders, 0, VK_ACCESS_SHADER_READ_BIT};
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return {VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT};
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return {color, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT};
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return {VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0};
    default: return {color | shaders | transfer, surfaceWrites,
                     VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT};
    }
}
void target(VkCommandBuffer cmd, VkExtent2D size, VkImageView view, VkImageView depth, bool display)
{
    VkRenderingAttachmentInfo c = {};
    c.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    c.imageView = view;
    c.imageLayout = display ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    c.loadOp = display ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    c.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    c.clearValue.color.float32[3] = 1.f;
    VkRenderingAttachmentInfo d = c;
    d.imageView = depth;
    d.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkRenderingInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    info.renderArea.extent = size;
    info.layerCount = info.colorAttachmentCount = 1;
    info.pColorAttachments = &c;
    if (depth) info.pDepthAttachment = info.pStencilAttachment = &d;
    vkCmdBeginRendering(cmd, &info);
}
void beforeCopy(VkCommandBuffer cmd) { order(cmd, color | shaders | transfer, surfaceWrites, transfer, transferAccess); }
void afterCopy(VkCommandBuffer cmd)
{
    order(cmd, transfer, transferAccess, color | shaders | transfer,
          VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | surfaceWrites);
}
}

void rwvkDynamic(VkCommandBuffer cmd, VkExtent2D size, const RwvkDynamic *s)
{
    const auto *v = s->viewport;
    VkViewport viewport = {v[0] + s->shift[0], v[1] + s->shift[1], float(v[2]), float(v[3]), 0, 1};
    auto scissor = clipped(size, s->clip ? s->scissor : nullptr);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdSetDepthBiasEnable(cmd, s->bias);
    vkCmdSetDepthBias(cmd, -0.015625f, 0, -0.15625f);
    vkCmdSetDepthTestEnable(cmd, s->depthTest);
    vkCmdSetDepthWriteEnable(cmd, s->depthWrite);
    vkCmdSetDepthCompareOp(cmd, s->depthOp);
    vkCmdSetStencilTestEnable(cmd, s->stencil);
    const auto both = VK_STENCIL_FACE_FRONT_AND_BACK;
    vkCmdSetStencilOp(cmd, both, s->ops.failOp, s->ops.passOp, s->ops.depthFailOp, s->ops.compareOp);
    vkCmdSetStencilCompareMask(cmd, both, s->ops.compareMask);
    vkCmdSetStencilWriteMask(cmd, both, s->ops.writeMask);
    vkCmdSetStencilReference(cmd, both, s->ops.reference);
    vkCmdSetCullMode(cmd, s->cull);
    vkCmdSetFrontFace(cmd, s->front);
}

void rwvkBeginTarget(VkCommandBuffer cmd, VkExtent2D size, VkImageView view, VkImageView depth, bool sampled)
{
    if (sampled) order(cmd, shaders, 0, color, 0);
    target(cmd, size, view, depth, false);
}

void rwvkClearTarget(VkCommandBuffer cmd, VkExtent2D size, const int32_t *scissor, const float *rgba,
                     VkImageAspectFlags aspects, float depth, uint32_t stencil)
{
    VkClearRect rect = {clipped(size, scissor), 0, 1};
    if (!rect.rect.extent.width || !rect.rect.extent.height) return;
    VkClearAttachment attachments[2] = {};
    uint32_t n = 0;
    if (rgba) {
        attachments[n].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        std::memcpy(attachments[n++].clearValue.color.float32, rgba, 4 * sizeof(float));
    }
    if (aspects) {
        attachments[n].aspectMask = aspects;
        attachments[n++].clearValue.depthStencil = {depth, stencil};
    }
    if (n) vkCmdClearAttachments(cmd, n, attachments, 1, &rect);
}

void rwvkTransition(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkImageLayout old, VkImageLayout next)
{
    Scope src = scope(old), dst = scope(next);
    // The acquire semaphore is waited at COLOR_ATTACHMENT_OUTPUT, including the first layout transition.
    if (old == VK_IMAGE_LAYOUT_UNDEFINED && next == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) src.stage = color;
    VkImageMemoryBarrier b = {};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = old;
    b.newLayout = next;
    b.srcAccessMask = src.writes;
    b.dstAccessMask = dst.reads | dst.writes;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
    vkCmdPipelineBarrier(cmd, src.stage, dst.stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void rwvkInitTarget(VkCommandBuffer cmd, VkImage image, bool depthStencil)
{
    const VkImageAspectFlags aspect = depthStencil ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
                                                  : VK_IMAGE_ASPECT_COLOR_BIT;
    const VkImageSubresourceRange range = {aspect, 0, 1, 0, 1};
    const auto layout = depthStencil ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    rwvkTransition(cmd, image, aspect, VK_IMAGE_LAYOUT_UNDEFINED, layout);
    if (depthStencil) {
        const VkClearDepthStencilValue clear = {1.f, 0};
        vkCmdClearDepthStencilImage(cmd, image, layout, &clear, 1, &range);
        rwvkTransition(cmd, image, aspect, layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    } else {
        const VkClearColorValue clear = {};
        vkCmdClearColorImage(cmd, image, layout, &clear, 1, &range);
    }
}

// Clip both ends of each axis in pairs. Clamping the two rectangles
// independently stretches the camera copy after a resolution change.
bool rwvkClipBlit(const int32_t *rect, VkExtent2D source, VkExtent2D dest, VkImageBlit *out)
{
    if (!rect || !out || source.width > INT32_MAX || source.height > INT32_MAX ||
        dest.width > INT32_MAX || dest.height > INT32_MAX) return false;
    auto axis = [](int32_t &a, int32_t &b, int32_t &c, int32_t &d, int32_t limit) {
        if (a == b || c == d) return false;
        const int32_t lo = std::max(0, std::min(limit, a));
        const int32_t hi = std::max(0, std::min(limit, b));
        if (lo == hi) return false;
        // Widen before subtracting: a reversed span can exceed INT32_MAX.
        const double scale = (double(d) - c) / (double(b) - a);
        const int64_t start = c;
        auto map = [&](int32_t x) {
            return int32_t(start + int64_t(std::floor((double(x) - a) * scale + 0.5)));
        };
        c = map(lo);
        d = map(hi);
        a = lo;
        b = hi;
        return c != d;
    };
    VkImageBlit op = {};
    op.srcSubresource = op.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    for (int i = 0; i < 2; ++i) {
        op.srcOffsets[i] = {rect[i * 2], rect[i * 2 + 1], i};
        op.dstOffsets[i] = {rect[i * 2 + 4], rect[i * 2 + 5], i};
    }
    auto &a = op.srcOffsets[0], &b = op.srcOffsets[1];
    auto &c = op.dstOffsets[0], &d = op.dstOffsets[1];
    if (!axis(a.x, b.x, c.x, d.x, source.width) || !axis(c.x, d.x, a.x, b.x, dest.width) ||
        !axis(a.y, b.y, c.y, d.y, source.height) || !axis(c.y, d.y, a.y, b.y, dest.height)) return false;
    *out = op;
    return true;
}

void rwvkResolve(VkCommandBuffer cmd, VkImage source, VkImage dest, VkExtent2D size)
{
    beforeCopy(cmd);
    VkImageResolve r = {};
    r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.extent = {size.width, size.height, 1};
    vkCmdResolveImage(cmd, source, VK_IMAGE_LAYOUT_GENERAL, dest, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    afterCopy(cmd);
}

void rwvkBlit(VkCommandBuffer cmd, VkImage source, VkImage dest, VkImageLayout layout, const VkImageBlit *blit)
{
    beforeCopy(cmd);
    vkCmdBlitImage(cmd, source, VK_IMAGE_LAYOUT_GENERAL, dest, layout, 1, blit, VK_FILTER_NEAREST);
    afterCopy(cmd);
}

bool rwvkPresentPass(RwvkGpu *gpu, RwvkWorld *world, VkCommandBuffer cmd, const RwvkPresent *p)
{
    if (!gpu || !world || !cmd || !p || !p->extent.width || !p->extent.height ||
        !p->source.width || !p->source.height || !p->pipeline) return false;
    order(cmd, color | transfer, surfaceWrites, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rwvkTransition(cmd, p->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    target(cmd, p->extent, p->view, VK_NULL_HANDLE, true);
    uint32_t w = p->extent.width, h = p->extent.height;
    if (uint64_t(w) * p->source.height > uint64_t(h) * p->source.width)
        w = uint32_t(uint64_t(h) * p->source.width / p->source.height);
    else h = uint32_t(uint64_t(w) * p->source.height / p->source.width);
    VkViewport viewport = {float((p->extent.width - w) / 2), float((p->extent.height - h) / 2),
                           float(std::max(1u, w)), float(std::max(1u, h)), 0, 1};
    VkRect2D scissor = {{0, 0}, p->extent};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeline);
    const bool filter = p->fxaa || w != p->source.width || h != p->source.height;
    VkDescriptorImageInfo images[] = {{filter ? p->linear : p->nearest, p->scene, VK_IMAGE_LAYOUT_GENERAL},
                                      {p->nearest, p->ramp, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    bool ok = rwvkGpuPost(gpu, world, p->layout, p->push, images);
    vkCmdEndRendering(cmd);
    VkImageLayout layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    if (p->capture) {
        rwvkTransition(cmd, p->image, VK_IMAGE_ASPECT_COLOR_BIT, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkBufferImageCopy copy = {};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {p->extent.width, p->extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, p->image, layout, p->capture, 1, &copy);
        order(cmd, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }
    rwvkTransition(cmd, p->image, VK_IMAGE_ASPECT_COLOR_BIT, layout, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    return ok;
}
