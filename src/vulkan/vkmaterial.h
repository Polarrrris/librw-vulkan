#pragma once
#include <vulkan/vulkan.h>
#include <stddef.h>

// Host texture formats: RGBA8, RGB8, 565, 5551, 4444, L8, LA8, BC1 RGB,
// BC1 RGBA, BC2, BC3. Packed and compressed samples may require expansion.
struct RwvkMaterial {
    VkFormat format;
    VkComponentMapping swizzle;
    bool expand;
};
struct RwvkGpu;
struct RwvkSlice;
extern "C" {
// Source bytes are consumed before return, including borrowed queue records.
__attribute__((visibility("default"))) VkResult rwvkStageMip(RwvkGpu *, uint32_t format, VkExtent2D base,
    uint32_t level, bool expand, const void *src, size_t bytes, RwvkSlice *, VkBufferImageCopy *);
__attribute__((visibility("default"))) bool rwvkMaterial(VkPhysicalDevice, uint32_t format, bool bc, RwvkMaterial *);
__attribute__((visibility("default"))) bool rwvkPixels(uint32_t format, uint32_t w, uint32_t h, bool expand,
    const void *src, size_t bytes, void *out, size_t capacity);
}
