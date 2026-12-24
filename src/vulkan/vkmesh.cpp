#include "vkmesh.h"
#include <cstdio>
#include <vector>

namespace {
#include "vkmesh.inc"

struct Code { const uint32_t *words; size_t bytes; };
#define CODE(name) {name, sizeof(name)}
const Code vertexCode[] = {CODE(spv_mesh_vs), CODE(spv_mesh_skin_vs), CODE(spv_mesh_gs_vs), CODE(spv_mesh_skin_gs_vs)};
const Code fragmentCode[] = {CODE(spv_mesh_fs), CODE(spv_mesh_tex_fs), CODE(spv_mesh_env_fs), CODE(spv_mesh_tex_env_fs),
                             CODE(spv_mesh_gs_fs), CODE(spv_mesh_tex_gs_fs), CODE(spv_mesh_env_gs_fs),
                             CODE(spv_mesh_tex_env_gs_fs)};
#undef CODE
struct Request { VkDevice device; uint32_t vertex, fragment; };

// The flags as each stage reads them, so variants share whatever is equal.
uint32_t vertexFlags(uint32_t flags)
{
    return flags & ~uint32_t(RWVK_MESH_TEXTURED | RWVK_MESH_ALPHA_TEST | RWVK_MESH_MATERIAL_COLOR);
}

uint32_t fragmentFlags(uint32_t flags)
{
    const uint32_t used = flags & (RWVK_MESH_TEXTURED | RWVK_MESH_ALPHA_TEST | RWVK_MESH_MATERIAL_COLOR |
                                   RWVK_MESH_FOG | RWVK_MESH_SPECULAR | RWVK_MESH_GS);
    return used | (flags & RWVK_MESH_ENV ? uint32_t(RWVK_MESH_ENV_NORMAL) : 0);
}

// Writes the flags over the default of the module's one specialization constant.
bool specialize(std::vector<uint32_t> &code, uint32_t flags)
{
    enum { OpSpecConstant = 50, OpDecorate = 71, SpecId = 1 };
    uint32_t id = 0;
    for (size_t at = 5; at < code.size();) {
        const uint32_t op = code[at] & 0xffff, words = code[at] >> 16;
        if (!words || words > code.size() - at) return false;
        if (op == OpDecorate && words == 4 && code[at + 2] == SpecId && code[at + 3] == 0) id = code[at + 1];
        if (op == OpSpecConstant && words == 4 && id && code[at + 2] == id) {
            code[at + 3] = flags;
            return true;
        }
        at += words;
    }
    return false;
}

VkShaderModule load(void *context, bool vertex)
{
    const auto &r = *static_cast<Request *>(context);
    const uint32_t flags = vertex ? r.vertex : r.fragment;
    const Code &code = vertex ? vertexCode[(flags & RWVK_MESH_SKIN ? 1 : 0) + (flags & RWVK_MESH_GS ? 2 : 0)] :
        fragmentCode[(flags & RWVK_MESH_TEXTURED ? 1 : 0) + (flags & RWVK_MESH_ENV ? 2 : 0) +
                     (flags & RWVK_MESH_GS ? 4 : 0)];
    std::vector<uint32_t> words(code.words, code.words + code.bytes/4);
    VkShaderModule module = VK_NULL_HANDLE;
    if (!specialize(words, flags)) return VK_NULL_HANDLE;
    return rwvkModule(r.device, words.data(), code.bytes, &module) == VK_SUCCESS ? module : VK_NULL_HANDLE;
}
}

bool rwvkMeshFlagsValid(uint32_t flags)
{
    const auto both = [flags](uint32_t pair) { return (flags & pair) == pair; };
    if (flags & ~uint32_t(RWVK_MESH_FLAGS) || both(RWVK_MESH_SKIN) || (both(RWVK_MESH_ENV) && flags & RWVK_MESH_LIT) ||
        both(RWVK_MESH_COLOR_EMISSIVE | RWVK_MESH_COLOR_AMBIENT)) return false;
    return flags & RWVK_MESH_LIT ||
           !(flags & (RWVK_MESH_COLOR_EMISSIVE | RWVK_MESH_COLOR_AMBIENT | RWVK_MESH_LIGHTS));
}

bool rwvkWorldMesh(RwvkWorld *world, uint32_t flags, RwvkProgram *out)
{
    if (!world || !out || !rwvkMeshFlagsValid(flags)) return false;
    Request request = {rwvkWorldDevice(world), vertexFlags(flags), fragmentFlags(flags)};
    char names[2][24];
    const int v = snprintf(names[0], sizeof(names[0]), "mesh vertex %05x", request.vertex);
    const int f = snprintf(names[1], sizeof(names[1]), "mesh fragment %05x", request.fragment);
    return rwvkProgram(world, names[0], size_t(v), names[1], size_t(f), load, &request, out);
}
