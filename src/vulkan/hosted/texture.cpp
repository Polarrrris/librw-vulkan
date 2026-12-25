// Textures and render targets.
#include "hosted.h"
#include <algorithm>
#include <stdio.h>
#include <string.h>

// ---- the game's thread ----
static RwvkTarget *selected;

RwvkTexture *rwvkCreateTexture(RwvkTextureFormat format, uint32_t width, uint32_t height, bool mips)
{
    RwvkTexture *t = new RwvkTexture();
    t->format = format;
    t->width = width;
    t->height = height;
    t->mips = mips;
    rwvkSend(RWVK_INIT_TEXTURE, static_cast<void *>(t));
    return t;
}

void rwvkDeleteTexture(RwvkTexture *t)
{
    rwvkSend(RWVK_DELETE_TEXTURE, static_cast<void *>(t));
}

uint32_t rwvkTextureBytes(RwvkTextureFormat format, uint32_t width, uint32_t height)
{
    if (format < RWVK_DXT1) return width * height * 4;
    return (width + 3) / 4 * ((height + 3) / 4) * (format <= RWVK_DXT1A ? 8 : 16);
}

void rwvkUploadMip(RwvkTexture *t, uint32_t level, const void *pixels)
{
    const uint32_t width = t->width >> level, height = t->height >> level;
    const RwvkMip mip = {t, pixels, level, rwvkTextureBytes(t->format, width ? width : 1, height ? height : 1)};
    // A large level need not fit the stream: lend it until the render thread has read it.
    const bool lend = mip.bytes > 64u << 10;
    rwvkSend(lend ? RWVK_BORROW_MIP : RWVK_MIP, mip);
    if (lend) rwvkFlush();
}

void rwvkSelectTexture(RwvkTexture *t, uint32_t slot)
{
    rwvkSend(RWVK_TEXTURE, RwvkTextureBinding{t, slot});
}

void rwvkSetWrap(RwvkTexture *t, bool repeatU, bool repeatV)
{
    if (t->repeatU == repeatU && t->repeatV == repeatV) return;
    t->repeatU = repeatU;
    t->repeatV = repeatV;
    rwvkSend(RWVK_SET_SAMPLER, RwvkSampling{t, RWVK_WRAP, !repeatU, !repeatV});
}

void rwvkSetFilter(RwvkTexture *t, RwvkTextureFilter filter)
{
    if (t->mips) filter = RWVK_LINEAR_LEVELS;
    if (t->filter == filter) return;
    t->filter = filter;
    rwvkSend(RWVK_SET_SAMPLER, RwvkSampling{t, RWVK_FILTER, uint32_t(filter), 0});
}

void rwvkSetAniso(RwvkTexture *t, RwvkTextureAniso aniso)
{
    if (t->aniso == aniso || !rwvk::hosted::features.samplerAnisotropy) return;
    t->aniso = aniso;
    rwvkSend(RWVK_SET_SAMPLER, RwvkSampling{t, RWVK_ANISO, uint32_t(aniso), 0});
}

void rwvkCopyBackBuffer(RwvkTexture *t, const int32_t rect[8])
{
    RwvkBlitRect copy = {t, {}};
    memcpy(copy.rect, rect, sizeof(copy.rect));
    rwvkSend(RWVK_COPY_BACK, copy);
}

RwvkTarget *rwvkCreateTarget(uint32_t width, uint32_t height)
{
    RwvkTarget *t = new RwvkTarget();
    t->color.format = RWVK_TARGET_COLOR;
    t->color.width = width;
    t->color.height = height;
    rwvkSend(RWVK_CREATE_TARGET, static_cast<void *>(t));
    return t;
}

void rwvkDeleteTarget(RwvkTarget *t)
{
    if (selected == t) {
        rwvkSend(RWVK_SELECT_TARGET, static_cast<void *>(NULL));
        selected = NULL;
    }
    rwvkSend(RWVK_DELETE_TARGET, static_cast<void *>(t));
}

RwvkTarget *rwvkSelectedTarget() { return selected; }
void rwvkSelectTarget(RwvkTarget *t, bool force)
{
    if (selected == t && !force) return;
    selected = t;
    rwvkSend(RWVK_SELECT_TARGET, static_cast<void *>(t));
    // Nothing is culled in a square target.
    rwvkState(RWVK_DISABLE_CULL, t && t->color.width == t->color.height);
}

void rwvkSetViewport(int32_t x, int32_t y, uint32_t width, uint32_t height)
{
    rwvkSend(RWVK_VIEWPORT, RwvkViewport{x, y, width, height});
}

void rwvkClear(uint32_t flags, const float color[4], float depth, int32_t stencil, const RwvkClearRect *clip)
{
    RwvkClear clear = {flags, {}, depth, stencil, {}};
    memcpy(clear.color, color, sizeof(clear.color));
    if (clip) {
        const RwvkSettings now = rwvk::hosted::Settings();
        const int32_t width = selected ? selected->color.width : now.width;
        const int32_t height = selected ? selected->color.height : now.height;
        if (clip->x < 0 || clip->y < 0 || clip->x >= width || clip->y >= height || clip->width <= 0 || clip->height <= 0)
            return;
        const int32_t w = clip->width < width - clip->x ? clip->width : width - clip->x;
        const int32_t h = clip->height < height - clip->y ? clip->height : height - clip->y;
        // All zero is the whole target.
        const int32_t rect[4] = {clip->x, height - clip->y - h, w, h};
        if (w != width || h != height) memcpy(clear.rect, rect, sizeof(rect));
    }
    rwvkSend(RWVK_CLEAR, clear);
}

void rwvkReadTarget(int32_t x, int32_t y, int32_t width, int32_t height, void *pixels)
{
    rwvkSend(RWVK_READBACK, RwvkReadback{pixels, uint32_t(x), uint32_t(y), uint32_t(width), uint32_t(height)});
    rwvkFlush();
}

// ---- the render thread ----
namespace rwvk { namespace hosted {
RwvkTarget *currentTarget;
static Image black; // An empty slot.

static VkImageLayout ReadLayout(const RwvkTexture *t)
{
    return t->format == RWVK_TARGET_COLOR ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

Image &TargetColor() { return currentTarget ? currentTarget->color.image : FrameColor(); }

void OpenTextures()
{
    CreateImage(black, 1, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
    Transition(black, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    const VkClearColorValue color = {{0, 0, 0, 1}};
    const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(Cmd(), black.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
    Transition(black, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void BindTexture(const RwvkTextureBinding *b)
{
    Require(rwvkStreamSelectTexture(stream, b->slot, b->texture), "bind texture");
}

void PrepareTextures(uint32_t slots)
{
    for (uint32_t slot = 0; slot < 3; ++slot) {
        RwvkTexture *t = slots >> slot & 1 ? static_cast<RwvkTexture *>(rwvkStreamTexture(stream, slot)) : NULL;
        if (!t || !t->image.image) continue;
        if (t->image.layout != ReadLayout(t)) {
            EndRendering();
            Transition(t->image, ReadLayout(t));
        } else if (t->image.drawnTo) {
            // A target drawn to or copied into, then sampled.
            EndRendering();
            Transition(t->image, t->image.layout);
        }
        t->image.recorded = frameSerial;
        if (t->format == RWVK_TARGET_COLOR) t->image.sampled = true;
    }
}

void TextureDescriptor(uint32_t slot, VkDescriptorImageInfo &out)
{
    RwvkTexture *t = static_cast<RwvkTexture *>(rwvkStreamTexture(stream, slot));
    if (t && (!t->image.image || t->image.layout != ReadLayout(t))) t = NULL;
    uint32_t key;
    VkSamplerCreateInfo info;
    Require(rwvkStreamSamplerInfo(stream, t, features.samplerAnisotropy, properties.limits.maxSamplerAnisotropy, &key, &info),
            "resolve sampler");
    out.sampler = VK_NULL_HANDLE;
    if (rwvkGpuSampler(gpu, key, &info, &out.sampler) != VK_SUCCESS) fprintf(stderr, "rwvk: rejected sampler\n");
    out.imageView = t ? t->image.view : black.view;
    out.imageLayout = t ? t->image.layout : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

uint64_t textureBytes;
uint32_t textureCount;
static uint64_t LevelBytes(const Image &image)
{
    const bool eight = image.format == VK_FORMAT_BC1_RGB_UNORM_BLOCK || image.format == VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    const bool blocks = eight || image.format == VK_FORMAT_BC2_UNORM_BLOCK || image.format == VK_FORMAT_BC3_UNORM_BLOCK ||
                        image.format == VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < image.mips; ++i) {
        const uint64_t w = std::max(1u, image.width >> i), h = std::max(1u, image.height >> i);
        bytes += blocks ? (w + 3) / 4 * ((h + 3) / 4) * (eight ? 8 : 16) : w * h * 4;
    }
    return bytes;
}

void InitTexture(void *handle)
{
    RwvkTexture *t = static_cast<RwvkTexture *>(handle);
    Require(rwvkStreamAdopt(stream, RWVK_IMAGE, t, [](void *h) {
        RwvkTexture *texture = static_cast<RwvkTexture *>(h);
        textureBytes -= LevelBytes(texture->image);
        --textureCount;
        DestroyImage(texture->image);
        delete texture;
    }), "init texture");
    RwvkMaterial material = {};
    Require(rwvkMaterial(physicalDevice, t->format, features.textureCompressionBC, features.textureCompressionASTC_LDR,
                         &material), "texture format");
    t->convert = material.convert;
    uint32_t mips = 1;
    if (t->mips)
        while ((t->width | t->height) >> mips) ++mips;
    CreateImage(t->image, t->width, t->height, mips, material.format,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, &material.swizzle);
    textureBytes += LevelBytes(t->image);
    ++textureCount;
}

void UploadMip(const RwvkMip *m)
{
    RwvkTexture *t = static_cast<RwvkTexture *>(m->texture);
    if (m->level >= t->image.mips) return;
    Cmd(); // The frame begins before its storage is used.
    RwvkSlice slice = {};
    VkBufferImageCopy copy = {};
    const VkResult result = rwvkStageMip(gpu, t->format, {t->width, t->height}, m->level, t->convert, m->data, m->bytes,
                                         &slice, &copy);
    if (result != VK_SUCCESS)
        fprintf(stderr, "rwvk: rejected level %u of a %ux%u texture (%d)\n", m->level, t->width, t->height, int(result));
    else
        WriteMip(t->image, slice.buffer, copy);
}

// In the format of the back buffer, cleared to nothing.
static void MakeColor(RwvkTexture &t)
{
    const VkComponentMapping opaque = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                       VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_ONE};
    CreateImage(t.image, t.width, t.height, 1, ColorFormat(),
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, &opaque);
    EndRendering();
    rwvkInitTarget(Cmd(), t.image.image, false);
    t.image.layout = VK_IMAGE_LAYOUT_GENERAL;
    t.image.recorded = frameSerial;
}

static void DestroyTarget(void *handle)
{
    RwvkTarget *t = static_cast<RwvkTarget *>(handle);
    if (t == currentTarget) {
        EndRendering();
        currentTarget = NULL;
    }
    DestroyImage(t->color.image);
    DestroyImage(t->depth);
    delete t;
}

void CreateTarget(void *handle)
{
    RwvkTarget *t = static_cast<RwvkTarget *>(handle);
    Require(rwvkStreamAdopt(stream, RWVK_TARGET, t, DestroyTarget, &t->color), "create target");
    MakeColor(t->color);
    CreateImage(t->depth, t->color.width, t->color.height, 1, depthFormat,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    Require(rwvkGpuSetTarget(gpu, t->color.image.image, t->depth.image, VK_NULL_HANDLE, VK_NULL_HANDLE) == VK_SUCCESS,
            "configure target");
    rwvkInitTarget(Cmd(), t->depth.image, true);
    t->depth.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    t->depth.recorded = frameSerial;
}

// Only the images change: the handles, and the sampling set for them, stay.
void SetTargetFormat(VkFormat format)
{
    void *const *targets;
    const size_t count = rwvkStreamTargets(stream, &targets);
    for (size_t i = 0; i < count; ++i) {
        RwvkTexture &color = static_cast<RwvkTarget *>(targets[i])->color;
        if (color.image.format == format) continue;
        Image old = color.image;
        color.image = Image();
        MakeColor(color);
        // The new color takes over the old one's depth.
        Require(rwvkGpuSetTarget(gpu, color.image.image, VK_NULL_HANDLE, old.image, VK_NULL_HANDLE) == VK_SUCCESS,
                "replace target");
        DestroyImage(old);
    }
}

void SelectTarget(void *handle)
{
    if (handle != currentTarget) EndRendering();
    currentTarget = static_cast<RwvkTarget *>(handle);
    const Image &color = currentTarget ? currentTarget->color.image : BackBuffer();
    const RwvkViewport whole = {0, 0, color.width, color.height};
    SetViewport(&whole);
}

void CopyBack(const RwvkBlitRect *copy)
{
    RwvkTexture *t = static_cast<RwvkTexture *>(copy->texture);
    if (!t->image.image) return;
    VkFormatProperties support;
    vkGetPhysicalDeviceFormatProperties(physicalDevice, t->image.format, &support);
    if (!(support.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) return;
    ResolveBack();
    const Image &back = FrameColor();
    int32_t rect[8];
    memcpy(rect, copy->rect, sizeof(rect));
    ToFrame(rect, true);
    VkImageBlit blit = {};
    if (!rwvkClipBlit(rect, {back.width, back.height}, {t->image.width, t->image.height}, &blit)) return;
    EndRendering();
    if (t->image.layout != VK_IMAGE_LAYOUT_GENERAL) Transition(t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    rwvkBlit(Cmd(), back.image, t->image.image, t->image.layout, &blit);
    t->image.recorded = frameSerial;
}

// Depth and stencil only as far as their writes are on.
void Clear(const RwvkClear *c)
{
    const Image &color = TargetColor();
    VkImageAspectFlags aspects = 0;
    if (rwvkGpuHasDepth(gpu, color.image)) {
        if (c->flags & RWVK_CLEAR_DEPTH && State().depthWrite) aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
        if (c->flags & RWVK_CLEAR_STENCIL && State().stencilWriteMask) aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    if (!aspects && !(c->flags & RWVK_CLEAR_COLOR)) return;
    BeginRendering();
    int32_t rect[4];
    memcpy(rect, c->rect, sizeof(rect));
    if (!currentTarget) ToFrame(rect, false);
    rwvkClearTarget(Cmd(), {color.width, color.height}, c->rect[2] ? rect : NULL,
                    c->flags & RWVK_CLEAR_COLOR ? c->color : NULL, aspects, c->depth, c->stencil);
}
} } // namespace rwvk::hosted
