#pragma once
#include <stdint.h>
#include <stddef.h>
#include <vulkan/vulkan_core.h>
#include "vkmesh.h"
#include "vkscreen.h"

// One producer, one consumer. The release store publishes each complete record.
// Either dispatch references in order or let the consumer drain the FIFO directly.
// Client bytes are copied. Resource handles survive until release; borrowed
// transfers are fenced. Views stay valid until the next drained reset.
struct RwvkStream;
struct RwvkStreamPart { const void *data; uint32_t bytes; };
struct RwvkStreamRef { uint32_t offset, epoch; };
struct RwvkStreamStats {
    uint64_t vertices, indices, bytes, consumed, resets, packed;
    uint64_t queued, layouts, draws, indexed, textures, shaders, boneSets;
    uint64_t states, bindings, releases;
    uint64_t vertexUploads, indexUploads, uploadBytes;
    uint64_t screens, screenBytes;
    uint64_t meshes, meshBytes, meshRows, palettes, prepares, geometries, geometryReleases;
    uint64_t builds, shaderReleases, textureCreates, textureReleases, samplers, mips, borrowedMips, mipBytes;
    uint64_t targetCreates, targetReleases, targetBinds, copies, views, clears, starts, swaps, readbacks;
    uint32_t peak;
};
enum RwvkStreamResult { RWVK_STREAM_OK, RWVK_STREAM_FULL, RWVK_STREAM_INVALID };
// Typed commands share FIFO order and retirement with the client geometry.
// Modes: triangles, strip, fan, quads, lines, line strip, then five Im2D modes.
enum RwvkOp : uint32_t {
    RWVK_LAYOUT = 2, RWVK_DRAW, RWVK_INDEXED, RWVK_TEXTURE, RWVK_SHADER, RWVK_STATE,
    RWVK_BIND_VERTEX, RWVK_BIND_INDEX, RWVK_RELEASE_VERTEX, RWVK_RELEASE_INDEX,
    RWVK_UPLOAD_VERTEX, RWVK_UPLOAD_INDEX, RWVK_SCREEN,
    RWVK_MESH, RWVK_PREPARE_MESH, RWVK_GEOMETRY, RWVK_RELEASE_GEOMETRY,
    RWVK_BUILD, RWVK_DELETE_PROGRAM, RWVK_INIT_TEXTURE, RWVK_DELETE_TEXTURE,
    RWVK_SET_SAMPLER, RWVK_MIP, RWVK_BORROW_MIP, RWVK_COPY_BACK,
    RWVK_CREATE_TARGET, RWVK_DELETE_TARGET, RWVK_SELECT_TARGET, RWVK_VIEWPORT, RWVK_CLEAR,
    RWVK_START, RWVK_PRESENT, RWVK_READBACK
};
struct RwvkBuild { void *program; const char *pixel, *vertex; uint32_t flags; };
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
// The consumer adopts host wrappers with their concrete destructors. Target
// colour is a non-owning sampler alias and dies with its parent, never alone.
enum RwvkOwner : uint32_t { RWVK_PROGRAM, RWVK_IMAGE, RWVK_TARGET, RWVK_OWNER_COUNT };
using RwvkDestroy = void (*)(void *);
struct RwvkLifetime { uint64_t adopted, released, retired, pending; };
struct RwvkLifetimeStats { RwvkLifetime kind[RWVK_OWNER_COUNT]; uint64_t failedBuilds; };
struct RwvkResourceDispatch {
    void (*build)(const RwvkBuild *);
    void (*initTexture)(void *);
    void (*mip)(const RwvkMip *);
    void (*copyBack)(const RwvkBlitRect *);
    void (*createTarget)(void *);
    void (*selectTarget)(void *);
    void (*viewport)(const RwvkViewport *);
    void (*clear)(const RwvkClear *);
    void (*start)();
    void (*present)();
    void (*readback)(const RwvkReadback *);
};
// Only the destination handle survives enqueue. The caller supplies the exact
// byte count; the stream zero-pads the last word of an index upload.
struct RwvkUpload { void *handle; const void *data; uint32_t bytes; };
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
struct RwvkElement { uint32_t type, components, stride, offset, normalized; };
struct RwvkLayout { uint32_t enabled, force; RwvkElement attributes[8]; };
// Indexed offsets are bytes. Non-indexed offsets are first-vertex numbers.
struct RwvkDraw { uint64_t offset; uint32_t count, mode; };
// Resource handles remain host-owned until their ordered delete command.
struct RwvkTextureBinding { void *texture; uint32_t slot; };
// Selection snapshots the values, not the caller's pointers. Shapes 1..4 are
// vectors, 9/16 are matrices sourced from a 4x4, and 0 is the current colour.
constexpr uint32_t RWVK_MAX_CHANGES = 64;
struct RwvkChange { uint32_t index, shape; const float *values; };
struct RwvkSelection {
    void *shader;
    const RwvkChange *changes;
    uint32_t count, boneRows;
    const float *bones;
};
struct RwvkUniformMap { const int *offsets, *sizes; uint32_t count; };
// All offsets, capacities and destination memory belong to the render thread.
struct RwvkBlock {
    unsigned char *data;
    uint32_t bytes;
    bool *dirty;
    float *color;
    RwvkUniformMap vectors, matrices;
    int bonesOffset;
    uint32_t bonesCapacity;
};
struct RwvkDispatch {
    void (*layout)(const RwvkLayout *, uint32_t changed);
    void (*draw)(const RwvkDraw *, bool indexed);
    void (*texture)(const RwvkTextureBinding *);
    void (*shader)(void *handle, RwvkBlock *out);
    // The host invalidates dynamic state only when requested. Client views
    // borrow the stream storage; bind accepts null, release requires a handle.
    RwvkRenderState *(*state)(bool dynamic);
    void (*client)(const void *data, uint32_t bytes, bool index);
    void (*bind)(void *handle, bool index);
    void (*release)(void *handle, bool index);
    // Copy the payload before returning. Failure leaves the record unread.
    bool (*upload)(void *handle, const void *data, uint32_t bytes, bool index);
    const RwvkResourceDispatch *resources;
    // Independent of the client buffers, layout and selected shader. It uses
    // the state commands and texture slot zero that precede it in the stream.
    void (*screen)(const RwvkScreen *);
    // As independent as screen, with texture slots zero and one. The block is the stream's
    // own copy and the whole bone palette follows it in memory. Changed: RwvkMeshChange.
    void (*mesh)(const RwvkMesh *, uint32_t changed);
    // Build the variant for these flags ahead of its first draw.
    void (*prepareMesh)(uint32_t flags);
    // Replace the handle's arrays, or fail and leave the record unread. A released handle
    // may still be used by draws of a frame in flight.
    bool (*geometry)(const RwvkGeometry *);
    void (*releaseGeometry)(void *handle);
};
enum RwvkMeshChange { RWVK_MESH_BLOCK_CHANGED = 1, RWVK_MESH_BONES_CHANGED = 2 };
#define RWVK_STREAM_API __attribute__((visibility("default")))
extern "C" {
// V5 adds the self-contained mesh draw and its geometry. Reject mixed pairs at link/load.
RWVK_STREAM_API RwvkStream *rwvkStreamOpenV5(uint32_t capacity);
static inline RwvkStream *rwvkStreamOpen(uint32_t capacity) { return rwvkStreamOpenV5(capacity); }
// Consumer-only, also usable on the context thread after the worker joins.
RWVK_STREAM_API bool rwvkStreamAdopt(RwvkStream *, RwvkOwner, void *object, RwvkDestroy destroy,
                                    void *colour = nullptr, bool built = true);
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
RWVK_STREAM_API RwvkStreamResult rwvkStreamWrite(RwvkStream *, bool index, const void *, uint32_t bytes,
                                                RwvkStreamRef *);
// Concatenate up to four arrays at the original attribute offsets, padding only the final snapshot.
// (nullptr, 0) explicitly binds an empty array with a non-null, stable marker.
// Each supplied part must still have a non-null pointer and positive size.
RWVK_STREAM_API RwvkStreamResult rwvkStreamWriteParts(RwvkStream *, bool index, const RwvkStreamPart *,
                                                     uint32_t count, RwvkStreamRef *);
RWVK_STREAM_API const void *rwvkStreamRead(RwvkStream *, bool index, RwvkStreamRef, uint32_t *bytes);
RWVK_STREAM_API RwvkStreamResult rwvkStreamEnqueue(RwvkStream *, RwvkOp, const void *, uint32_t bytes,
                                                  RwvkStreamRef *);
// Dispatch consumes either one typed command or one geometry record. Geometry
// consumed this way counts toward consumed, not the queued command total.
RWVK_STREAM_API bool rwvkStreamDispatch(RwvkStream *, RwvkStreamRef, const RwvkDispatch *);
// Consumer only. Drain never resets the storage or invalidates bound views.
RWVK_STREAM_API bool rwvkStreamPending(const RwvkStream *);
RWVK_STREAM_API bool rwvkStreamDrain(RwvkStream *, const RwvkDispatch *);
// Only after the producer is stopped at a barrier and all bound views are safe.
RWVK_STREAM_API bool rwvkStreamReset(RwvkStream *);
RWVK_STREAM_API void rwvkStreamClose(RwvkStream *, RwvkStreamStats *);
}
#undef RWVK_STREAM_API
