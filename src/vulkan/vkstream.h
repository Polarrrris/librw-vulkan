#pragma once
#include <stdint.h>
#include <stddef.h>
#include <vulkan/vulkan_core.h>
#include "vkmesh.h"
#include "vkscreen.h"

// One producer, one consumer. The release store publishes each complete record.
// Every draw is self-contained: it carries its vertices or names a stored geometry. Resource
// handles survive until their release; borrowed transfers are fenced.
struct RwvkStream;
struct RwvkStreamRef { uint32_t offset, epoch; };
struct RwvkStreamStats {
    uint64_t queued, resets, screens, screenBytes;
    uint64_t meshes, meshBytes, meshRows, palettes, prepares, geometries, geometryReleases, geometryBytes;
    uint64_t textures, states, textureCreates, textureReleases, samplers, mips, borrowedMips, mipBytes;
    uint64_t targetCreates, targetReleases, targetBinds, copies, views, clears, swaps, readbacks;
    uint32_t peak;
};
enum RwvkStreamResult { RWVK_STREAM_OK, RWVK_STREAM_FULL, RWVK_STREAM_INVALID };
enum RwvkOp : uint32_t {
    RWVK_SCREEN = 1, RWVK_MESH, RWVK_PREPARE_MESH, RWVK_GEOMETRY, RWVK_RELEASE_GEOMETRY,
    RWVK_TEXTURE, RWVK_STATE, RWVK_SET_SAMPLER,
    RWVK_INIT_TEXTURE, RWVK_DELETE_TEXTURE, RWVK_MIP, RWVK_BORROW_MIP, RWVK_COPY_BACK,
    RWVK_CREATE_TARGET, RWVK_DELETE_TARGET, RWVK_SELECT_TARGET, RWVK_VIEWPORT, RWVK_CLEAR,
    RWVK_PRESENT, RWVK_READBACK, RWVK_PICTURE, RWVK_CONSOLE_PASS
};
enum RwvkSamplerKey : uint32_t { RWVK_WRAP, RWVK_FILTER, RWVK_ANISO };
struct RwvkSampling { void *texture; RwvkSamplerKey key; uint32_t a, b; };
// MIP copies the bytes. BORROW_MIP and READBACK require a blocking drain
// before the producer can touch the source or destination again.
struct RwvkMip { void *texture; const void *data; uint32_t level, bytes; };
struct RwvkBlitRect { void *texture; int32_t rect[8]; };
struct RwvkViewport { int32_t x, y; uint32_t width, height; };
// Bottom-origin target pixels, copied with the clear. All zero means the full target.
struct RwvkClear { uint32_t flags; float color[4], depth; int32_t stencil; int32_t rect[4]; };
struct RwvkReadback { void *pixels; uint32_t x, y, width, height; };
// What the PS2 version of San Andreas does with the finished scene, one record a pass (hosted/console.cpp). In the
// console's 640x448 pixels from the top left, and its scale for colours: 128 is 1.0.
enum RwvkConsoleKind : uint32_t { RWVK_CONSOLE_FILTER, RWVK_CONSOLE_GLOW, RWVK_CONSOLE_HAZE, RWVK_CONSOLE_KINDS };
constexpr uint32_t RWVK_CONSOLE_SPRITES = 180;
constexpr int32_t RWVK_CONSOLE_WIDTH = 640, RWVK_CONSOLE_HEIGHT = 448;
struct RwvkConsolePass {
    RwvkConsoleKind kind;
    int32_t color1[3], color2[3]; // The filter's: scene*color1 + scene*color2*strength.
    int32_t limit;                // The glow's: twice the scene less this much, times strength.
    int32_t strength;             // Of color2, of the glow, or of the haze.
    int32_t size[4];              // The haze's sprites, and the piece of the scene that each shows. In pixels.
    uint32_t count;
    int16_t sprites[RWVK_CONSOLE_SPRITES][4]; // Left and top of both.
};
// The consumer adopts host wrappers with their concrete destructors. Target
// colour is a non-owning sampler alias and dies with its parent, never alone.
enum RwvkOwner : uint32_t { RWVK_IMAGE, RWVK_TARGET, RWVK_OWNER_COUNT };
using RwvkDestroy = void (*)(void *);
struct RwvkLifetime { uint64_t adopted, released, retired, pending; };
struct RwvkLifetimeStats { RwvkLifetime kind[RWVK_OWNER_COUNT]; };
// Compare and stencil operations follow Vulkan's 0..7 order. Blend factors
// put source/destination alpha before destination colour. Cull is a face mask.
enum RwvkStateKey : uint32_t {
    RWVK_DEPTH_TEST, RWVK_DEPTH_WRITE, RWVK_BLEND, RWVK_BLEND_FUNC, RWVK_DEPTH_FUNC,
    RWVK_STENCIL, RWVK_STENCIL_FUNC, RWVK_STENCIL_OP, RWVK_STENCIL_WRITE_MASK,
    RWVK_CULL, RWVK_DISABLE_CULL, RWVK_ALPHA_TEST, RWVK_DEPTH_BIAS, RWVK_WINDING, RWVK_COLOR_MASK
};
struct RwvkStateChange { RwvkStateKey key; uint32_t a, b, c; };
// Consumer-owned. Viewport and scissor still belong to the current target.
struct RwvkRenderState {
    bool blend = false;
    VkBlendFactor src = VK_BLEND_FACTOR_ONE, dst = VK_BLEND_FACTOR_ZERO;
    VkBlendFactor srcAlpha = VK_BLEND_FACTOR_ONE, dstAlpha = VK_BLEND_FACTOR_ZERO;
    VkColorComponentFlags colorWriteMask = 0xf;
    bool depthTest = false, depthWrite = true;
    VkCompareOp depthOp = VK_COMPARE_OP_LESS;
    bool stencil = false;
    VkCompareOp stencilOp = VK_COMPARE_OP_ALWAYS;
    uint32_t stencilRef = 0, stencilMask = ~0u, stencilWriteMask = ~0u;
    VkStencilOp fail = VK_STENCIL_OP_KEEP, depthFail = VK_STENCIL_OP_KEEP, pass = VK_STENCIL_OP_KEEP;
    bool cullDisabled = false, depthBias = false;
    uint32_t cullMode = 0, winding = 0;
};
// Resource handles remain host-owned until their ordered delete command.
struct RwvkTextureBinding { void *texture; uint32_t slot; };
struct RwvkDispatch {
    // The host invalidates dynamic state only when requested.
    RwvkRenderState *(*state)(bool dynamic);
    void (*texture)(const RwvkTextureBinding *);
    // Uses the state commands and texture slot zero that precede it in the stream.
    void (*screen)(const RwvkScreen *);
    // The same with texture slots zero and one. The block is the stream's own copy and
    // the whole bone palette follows it in memory. Changed: RwvkMeshChange.
    void (*mesh)(const RwvkMesh *, uint32_t changed);
    // Build the variant for these flags ahead of its first draw.
    void (*prepareMesh)(uint32_t flags);
    // Replace the handle's arrays, or fail and leave the record unread. A released handle
    // may still be used by draws of a frame in flight.
    bool (*geometry)(const RwvkGeometry *);
    void (*releaseGeometry)(void *handle);
    void (*initTexture)(void *);
    void (*mip)(const RwvkMip *);
    void (*copyBack)(const RwvkBlitRect *);
    void (*createTarget)(void *);
    void (*selectTarget)(void *);
    void (*viewport)(const RwvkViewport *);
    void (*clear)(const RwvkClear *);
    void (*present)();
    void (*readback)(const RwvkReadback *);
    void (*picture)(uint32_t begin); // 1: the picture begins, 0: it ends.
    void (*consolePass)(const RwvkConsolePass *);
};
enum RwvkMeshChange { RWVK_MESH_BLOCK_CHANGED = 1, RWVK_MESH_BONES_CHANGED = 2 };
#define RWVK_STREAM_API __attribute__((visibility("default")))
extern "C" {
// The number names the interface: a mismatched pair fails to link.
RWVK_STREAM_API RwvkStream *rwvkStreamOpenV8(uint32_t capacity);
static inline RwvkStream *rwvkStreamOpen(uint32_t capacity) { return rwvkStreamOpenV8(capacity); }
// Consumer-only, also usable on the context thread after the worker joins.
RWVK_STREAM_API bool rwvkStreamAdopt(RwvkStream *, RwvkOwner, void *object, RwvkDestroy destroy,
                                    void *colour = nullptr);
RWVK_STREAM_API bool rwvkStreamRelease(RwvkStream *, RwvkOwner, void *object);
// Consumer-only view in creation order. A target adoption, release or stream
// teardown invalidates the array. Colour aliases are not separate targets.
RWVK_STREAM_API size_t rwvkStreamTargets(const RwvkStream *, void *const **targets);
// Consumer bindings survive a flush, never a resource release. Only the colour alias is sampleable.
RWVK_STREAM_API bool rwvkStreamSelectTexture(RwvkStream *, uint32_t slot, void *texture);
RWVK_STREAM_API void *rwvkStreamTexture(const RwvkStream *, uint32_t slot);
RWVK_STREAM_API bool rwvkStreamSampling(RwvkStream *, const RwvkSampling *);
RWVK_STREAM_API bool rwvkStreamSamplerInfo(const RwvkStream *, const void *texture, bool anisotropy,
                                          float limit, uint32_t *key, VkSamplerCreateInfo *info);
// Final device teardown only. Never retire resources at an ordinary flush or reopen.
RWVK_STREAM_API bool rwvkStreamRetire(RwvkStream *, RwvkLifetimeStats *);
RWVK_STREAM_API RwvkStreamResult rwvkStreamEnqueue(RwvkStream *, RwvkOp, const void *, uint32_t bytes,
                                                  RwvkStreamRef *);
RWVK_STREAM_API bool rwvkStreamDispatch(RwvkStream *, RwvkStreamRef, const RwvkDispatch *);
// Consumer only. Drain never resets the storage.
RWVK_STREAM_API bool rwvkStreamPending(const RwvkStream *);
RWVK_STREAM_API bool rwvkStreamDrain(RwvkStream *, const RwvkDispatch *);
// Only while the producer is stopped at a barrier.
RWVK_STREAM_API bool rwvkStreamReset(RwvkStream *);
RWVK_STREAM_API void rwvkStreamClose(RwvkStream *, RwvkStreamStats *);
}
#undef RWVK_STREAM_API
