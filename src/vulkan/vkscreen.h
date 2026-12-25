// Self-contained 2D draws for a host with an existing Vulkan 1.3 device.
#pragma once
#include "vkworld.h"

enum {
    RWVK_SCREEN_TEXTURED = 1, RWVK_SCREEN_ALPHA_TEST = 2,
    RWVK_SCREEN_GS = 4, // With the PlayStation 2's whole-number maths.
    RWVK_SCREEN_VARIANTS = 8
};

// The std140 block at binding 0. Texture zero is binding 1. A position maps
// to clip space as xyz*scale + offset, with depth 0..1 and W one. Fog alpha
// is the constant blend amount. Below alphaRef a tested pixel is dropped.
struct RwvkScreenBlock {
    float scale[4], offset[4], fog[4];
    float alphaRef, pad[3];
};
static_assert(sizeof(RwvkScreenBlock) == 64, "Screen uniform layout");

// PC XYZRHW, ARGB and UV vertices (28 bytes) with optional 16-bit indices.
// Enqueue copies both arrays; dispatch lends the copies for one callback.
struct RwvkScreen {
    uint32_t primitive; // RenderWare line list through triangle fan (1..5)
    uint32_t flags, vertexCount, indexCount;
    const void *vertices;
    const void *indices;
    RwvkScreenBlock block;
};
constexpr uint32_t RWVK_SCREEN_VERTEX = 28;

extern "C" {
// Embedded SPIR-V, no runtime compiler or cache file. The world owns the modules.
__attribute__((visibility("default"))) bool rwvkWorldScreen(RwvkWorld *world, uint32_t flags, RwvkProgram *out);
}
