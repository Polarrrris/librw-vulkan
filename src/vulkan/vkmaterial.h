#pragma once
#include <vulkan/vulkan.h>
#include <stddef.h>

// Host texture formats: RGBA8, RGB8, 565, 5551, 4444, L8, LA8, BC1 RGB,
// BC1 RGBA, BC2, BC3. A GPU without one takes it as RGBA8, or compressed samples as ASTC 4x4.
enum { RWVK_AS_IS, RWVK_EXPAND, RWVK_ASTC };
struct RwvkMaterial {
    VkFormat format;
    VkComponentMapping swizzle;
    uint32_t convert;
};
struct RwvkGpu;
struct RwvkSlice;
extern "C" {
// Source bytes are consumed before return, including borrowed queue records.
__attribute__((visibility("default"))) VkResult rwvkStageMip(RwvkGpu *, uint32_t format, VkExtent2D base,
    uint32_t level, uint32_t convert, const void *src, size_t bytes, RwvkSlice *, VkBufferImageCopy *);
__attribute__((visibility("default"))) bool rwvkMaterial(VkPhysicalDevice, uint32_t format, bool bc, bool astc,
    RwvkMaterial *);
__attribute__((visibility("default"))) bool rwvkPixels(uint32_t format, uint32_t w, uint32_t h, bool expand,
    const void *src, size_t bytes, void *out, size_t capacity);
// BC blocks as ASTC 4x4 ones, 16 bytes each.
__attribute__((visibility("default"))) bool rwvkAstc(uint32_t format, uint32_t w, uint32_t h,
    const void *src, size_t bytes, void *out, size_t capacity);
}
