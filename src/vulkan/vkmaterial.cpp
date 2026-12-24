#include "vkmaterial.h"
#include "vkframe.h"
#include <algorithm>
#include <cstring>

VkResult rwvkGpuStage(RwvkGpu *, VkDeviceSize bytes, RwvkSlice *); // vkframe.cpp

namespace {
const unsigned bpp[] = {4, 3, 2, 2, 2, 1, 2};
const VkFormat formats[] = {
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R5G6B5_UNORM_PACK16,
    VK_FORMAT_R5G5B5A1_UNORM_PACK16, VK_FORMAT_R4G4B4A4_UNORM_PACK16, VK_FORMAT_R8_UNORM,
    VK_FORMAT_R8G8_UNORM, VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
    VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK
};
unsigned word(const uint8_t *s) { return s[0] | (unsigned(s[1]) << 8); }
uint8_t expandBits(unsigned v, unsigned bits)
{
    unsigned mask = (1u << bits) - 1;
    return uint8_t(((v & mask) * 255 + mask / 2) / mask);
}
void block(uint32_t format, const uint8_t *src, uint8_t *dst, size_t stride)
{
    const bool bc1 = format <= 8;
    const auto *s = src + (bc1 ? 0 : 8);
    const unsigned a = word(s), b = word(s + 2);
    uint8_t palette[4][4] = {};
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned c = i ? b : a;
        palette[i][0] = uint8_t(((c >> 11) << 3) | (c >> 13));
        palette[i][1] = uint8_t((((c >> 5) & 63) << 2) | ((c >> 9) & 3));
        palette[i][2] = uint8_t((c << 3) | ((c & 31) >> 2));
        palette[i][3] = 255;
    }
    for (unsigned ch = 0; ch < 3; ++ch) {
        const unsigned x = palette[0][ch], y = palette[1][ch];
        palette[2][ch] = uint8_t(bc1 && a < b ? (x + y) / 2 : (2 * x + y) / 3);
        palette[3][ch] = uint8_t(bc1 && a < b ? 0 : (x + 2 * y) / 3);
    }
    palette[2][3] = palette[3][3] = 255;
    // The PC fallback keeps the midpoint RGB even for transparent BC1 texels.
    if (bc1 && !(palette[3][0] | palette[3][1] | palette[3][2])) {
        std::memcpy(palette[3], palette[2], 3);
        palette[3][3] = format == 8 ? 0 : 255;
    }
    uint8_t alpha[8] = {src[0], src[1], 0, 0, 0, 0, 0, 255};
    uint64_t indices = 0;
    if (format == 10) {
        unsigned d = src[0] > src[1] ? 7 : 5;
        for (unsigned j = 1; j < d; ++j)
            alpha[1 + j] = uint8_t(((d - j) * src[0] + j * src[1]) / d);
        for (unsigned j = 0; j < 6; ++j) indices |= uint64_t(src[j + 2]) << (8 * j);
    }
    for (unsigned j = 0; j < 16; ++j) {
        auto *p = dst + (j / 4) * stride + (j % 4) * 4;
        std::memcpy(p, palette[(s[4 + j / 4] >> (2 * (j % 4))) & 3], 4);
        if (format == 9) p[3] = uint8_t(((src[j / 2] >> (4 * (j % 2))) & 15) * 17);
        if (format == 10) p[3] = alpha[(indices >> (3 * j)) & 7];
    }
}
}

bool rwvkMaterial(VkPhysicalDevice gpu, uint32_t f, bool bc, bool astc, RwvkMaterial *out)
{
    if (!gpu || f >= 11 || !out) return false;
    *out = {formats[f], {}, f == 1 ? uint32_t(RWVK_EXPAND) : uint32_t(RWVK_AS_IS)};
    if (f == 5 || f == 6) {
        out->swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                        f == 5 ? VK_COMPONENT_SWIZZLE_ONE : VK_COMPONENT_SWIZZLE_G};
    } else if ((f >= 2 && f <= 4) || f >= 7) {
        VkFormatProperties props = {};
        if (f < 7 || bc) vkGetPhysicalDeviceFormatProperties(gpu, formats[f], &props);
        if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
            out->format = VK_FORMAT_R8G8B8A8_UNORM;
            out->convert = RWVK_EXPAND;
            if (f >= 7 && astc) {
                vkGetPhysicalDeviceFormatProperties(gpu, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &props);
                if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) {
                    out->format = VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
                    out->convert = RWVK_ASTC;
                }
            }
        }
    }
    return true;
}

static size_t sourceBytes(uint32_t f, uint32_t w, uint32_t h)
{
    if (f < 7) return size_t(w) * h * bpp[f];
    return size_t((w + 3ull) / 4) * ((h + 3ull) / 4) * (f < 9 ? 8 : 16);
}

VkResult rwvkStageMip(RwvkGpu *gpu, uint32_t f, VkExtent2D base, uint32_t level, uint32_t convert,
                      const void *src, size_t bytes, RwvkSlice *slice, VkBufferImageCopy *copy)
{
    if (!gpu || !base.width || !base.height || level >= 32 || !(std::max(base.width, base.height) >> level) ||
        f >= 11 || !src || !slice || !copy || convert > RWVK_ASTC || (convert == RWVK_ASTC && f < 7) ||
        (convert && (f == 0 || f == 5 || f == 6)))
        return VK_ERROR_INITIALIZATION_FAILED;
    const auto w = std::max(1u, base.width >> level), h = std::max(1u, base.height >> level);
    const bool expand = convert == RWVK_EXPAND;
    // A decoded edge block still occupies four rows and columns in the ring.
    // The image copy covers only the actual extent of this level.
    const bool blocks = expand && f >= 7;
    if (blocks && (w > UINT32_MAX - 3 || h > UINT32_MAX - 3)) return VK_ERROR_INITIALIZATION_FAILED;
    const auto stride = blocks ? (w + 3u) & ~3u : w;
    const auto rows = blocks ? (h + 3u) & ~3u : h;
    if (uint64_t(stride) * rows > SIZE_MAX / 4 || bytes != sourceBytes(f, stride, rows))
        return VK_ERROR_INITIALIZATION_FAILED;
    const size_t size = expand ? size_t(stride) * rows * 4
                      : convert == RWVK_ASTC ? size_t((w + 3ull) / 4) * ((h + 3ull) / 4) * 16 : bytes;
    RwvkSlice dst = {};
    const VkResult result = rwvkGpuStage(gpu, size, &dst);
    if (result != VK_SUCCESS) return result;
    if (!(convert == RWVK_ASTC ? rwvkAstc(f, w, h, src, bytes, dst.mapped, size)
                               : rwvkPixels(f, stride, rows, expand, src, bytes, dst.mapped, size))) return VK_ERROR_INITIALIZATION_FAILED;
    *slice = dst;
    *copy = {};
    copy->bufferOffset = dst.offset;
    copy->bufferRowLength = stride == w ? 0 : stride;
    copy->bufferImageHeight = rows == h ? 0 : rows;
    copy->imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
    copy->imageExtent = {w, h, 1};
    return VK_SUCCESS;
}

bool rwvkPixels(uint32_t f, uint32_t w, uint32_t h, bool expand, const void *src, size_t bytes,
                void *out, size_t capacity)
{
    if (!w || !h || !src || !out || f >= 11 || uint64_t(w) * h > SIZE_MAX / 4) return false;
    size_t count = size_t(w) * h;
    const size_t expected = sourceBytes(f, w, h);
    if (expected != bytes || capacity < (expand ? count * 4 : expected)) return false;
    if (!expand) {
        std::memcpy(out, src, expected);
        return true;
    }
    const auto *s = static_cast<const uint8_t *>(src);
    auto *d = static_cast<uint8_t *>(out);
    if (f >= 7) {
        if ((w | h) & 3) return false;
        for (size_t y = 0; y < h; y += 4)
            for (size_t x = 0; x < w; x += 4, s += f < 9 ? 8 : 16)
                block(f, s, d + 4 * (y * w + x), 4ull * w);
        return true;
    }
    if (!f || f > 4) return false;
    for (size_t i = 0; i < count; ++i, s += bpp[f], d += 4) {
        const unsigned v = word(s);
        if (f == 1) {
            std::memcpy(d, s, 3);
            d[3] = 255;
        } else if (f == 4) {
            for (unsigned c = 0; c < 4; ++c) d[c] = expandBits(v >> (12 - c * 4), 4);
        } else {
            d[0] = expandBits(v >> 11, 5);
            d[1] = expandBits(v >> (f == 2 ? 5 : 6), f == 2 ? 6 : 5);
            d[2] = expandBits(v >> (f == 2 ? 0 : 1), 5);
            d[3] = f == 2 || (v & 1) ? 255 : 0;
        }
    }
    return true;
}
