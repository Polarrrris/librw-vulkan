// Self-contained 3D draws for a host with an existing Vulkan 1.3 device: world models, skinned
// characters, vehicle and building effects, and immediate 3D share one uniform block and one shader.
#pragma once
#include "vkworld.h"

// A variant is any combination of these. Light count is 0..7 directional lights.
enum : uint32_t {
    RWVK_MESH_TEXTURED = 1u << 0,
    RWVK_MESH_ALPHA_TEST = 1u << 1,     // Drop pixels below alphaRef.
    RWVK_MESH_FOG = 1u << 2,            // Linear in eye depth, clamped per pixel.
    RWVK_MESH_LIT = 1u << 3,            // D3D9 vertex lighting. Alpha is the material's.
    RWVK_MESH_COLOR_EMISSIVE = 1u << 4, // Lit: the colour replaces the emissive term
    RWVK_MESH_COLOR_AMBIENT = 1u << 5,  // or the material's ambient term.
    RWVK_MESH_VERTEX_COLOR = 1u << 6,   // Per vertex, else globalColor.
    RWVK_MESH_MATERIAL_COLOR = 1u << 7, // D3D9's TFACTOR times stage 0.
    RWVK_MESH_TEXTURE_MATRIX = 1u << 8,
    RWVK_MESH_ENV_NORMAL = 1u << 9,     // Stage 1 at the camera-space normal
    RWVK_MESH_ENV_TEXCOORD = 1u << 10,  // or at the second texture coordinates.
    RWVK_MESH_SPECULAR = 1u << 11,
    RWVK_MESH_SKIN3 = 1u << 12,         // Bone weights per vertex. At most one of the two.
    RWVK_MESH_SKIN4 = 1u << 13,
    RWVK_MESH_LIGHT_SHIFT = 14,
    RWVK_MESH_LIGHTS = 7u << RWVK_MESH_LIGHT_SHIFT,
    RWVK_MESH_GS = 1u << 17,            // The PlayStation 2's Graphics Synthesizer: its whole-number maths, with
                                        // colour and fog linear on the screen, and its alpha test.
    RWVK_MESH_FLAGS = (1u << 18) - 1,
    RWVK_MESH_ENV = RWVK_MESH_ENV_NORMAL | RWVK_MESH_ENV_TEXCOORD,
    RWVK_MESH_SKIN = RWVK_MESH_SKIN3 | RWVK_MESH_SKIN4
};
// How stage 1 joins stage 0: env.combine.w
enum RwvkMeshStage {
    RWVK_STAGE_ENV,         // mix by combine.z, plus map*(combine.x + combine.y*diffuse)
    RWVK_STAGE_ENV_ALPHA,   // plus map*map.a*combine.x
    RWVK_STAGE_ENV_PASS,    // map*combine.x alone, with its own alpha
    RWVK_STAGE_MODULATE, RWVK_STAGE_MODULATE2X, RWVK_STAGE_MODULATE_ALPHA,
    RWVK_STAGE_BLEND_ALPHA, // mix(texture, map, map.a)*diffuse
    RWVK_STAGE_MODULATE_PASS, // map*diffuse alone
    RWVK_STAGE_BUMP,        // (texture*(1 - texture.a) + map*map.a)*diffuse
    RWVK_STAGE_CONSOLE_PASS // With both RWVK_MESH_ENV flags: the map alone, nearest, to be added; combine.x the
                            // colour (1: 128), combine.y 1 at the reflection of the light that shines along
                            // specularDirection, and the second coordinates come in by env.w's x and y.
};

// The std140 block at binding 0. Matrices are column major. Texture n is binding n+1.
// Clip space is OpenGL's; the shader maps its depth to 0..1.
struct RwvkMeshBlock {
    float projection[16], view[16], world[16];
    float ambientLight[3], alphaRef;
    float emissive[4], ambient[4], diffuse[4];
    float lightDirection[7][4], lightColor[7][4]; // Towards the light, in world space.
    float fogStart, fogScale, pad[2];             // (eye depth - start)*scale
    float fogColor[4], materialColor[4], globalColor[4];
    float textureU[4], textureV[4];               // Rows applied to (u, v, 1).
    struct { float u[4], v[4], w[4], combine[4]; } env;
    float specularDirection[3], specularAmbient;  // Towards the light.
    float specularColor[3], specularDiffuse;
    float specularPower, pad2[3];
};
constexpr uint32_t RWVK_MESH_ROWS = 43, RWVK_MESH_BONES = 128, RWVK_MESH_BONE_ROWS = RWVK_MESH_BONES * 3;
static_assert(sizeof(RwvkMeshBlock) == RWVK_MESH_ROWS * 16, "Mesh uniform layout");
// A skinned variant's block continues with three rows of the 3x4 matrix per bone.
constexpr uint32_t RWVK_MESH_SKIN_BLOCK = sizeof(RwvkMeshBlock) + RWVK_MESH_BONE_ROWS * 16;

// Shader inputs by location. Every variant declares its whole mask, so the host
// binds a constant (0, 0, 0, 1) where the vertices have none.
enum RwvkMeshInput {
    RWVK_IN_POSITION, RWVK_IN_TEXCOORD0, RWVK_IN_NORMAL, RWVK_IN_COLOR, RWVK_IN_WEIGHTS, RWVK_IN_BONES,
    RWVK_IN_TEXCOORD1 = 7, RWVK_IN_COUNT
};
constexpr uint32_t RWVK_MESH_INPUTS = 0x8f, RWVK_MESH_SKIN_INPUTS = 0xbf;
struct RwvkMeshLayout {
    uint32_t stride, mask;
    struct { uint16_t format, offset; } inputs[RWVK_IN_COUNT]; // A core VkFormat.
};

// One draw. Stored geometry holds both arrays; otherwise the pointers are copied into the stream.
struct RwvkMesh {
    uint32_t primitive; // RenderWare line list through triangle fan (1..5)
    uint32_t flags;
    uint32_t vertexCount, indexCount; // No indices: draw every vertex in order.
    void *geometry;
    const void *vertices;
    const uint16_t *indices;
    RwvkMeshLayout layout;
    const RwvkMeshBlock *block; // Only the rows that differ from the previous draw are sent.
    const float *bones;         // Read when paletteSerial changes.
    uint32_t boneRows, paletteSerial;
};
// The host's handle, with 16-bit indices after the vertices. No indices: indexBytes 0.
struct RwvkGeometry {
    void *handle;
    const void *vertices, *indices;
    uint32_t vertexBytes, indexBytes;
};

extern "C" {
// False for flags no variant has.
__attribute__((visibility("default"))) bool rwvkMeshFlagsValid(uint32_t flags);
// Embedded SPIR-V specialized for the flags. The world owns the modules, shared between
// variants that differ only in the other stage.
__attribute__((visibility("default"))) bool rwvkWorldMesh(RwvkWorld *world, uint32_t flags, RwvkProgram *out);
}
