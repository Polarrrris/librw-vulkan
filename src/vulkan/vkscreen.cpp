#include "vkscreen.h"

namespace {
#include "vkscreen.inc"

struct Code { const uint32_t *words; size_t bytes; };
#define CODE(name) {name, sizeof(name)}
const Code stages[2][RWVK_SCREEN_VARIANTS] = {
    {CODE(spv_screen_vs), CODE(spv_screen_tex_vs), CODE(spv_screen_vs), CODE(spv_screen_tex_vs),
     CODE(spv_screen_vs), CODE(spv_screen_tex_vs), CODE(spv_screen_vs), CODE(spv_screen_tex_vs)},
    {CODE(spv_screen_fs), CODE(spv_screen_tex_fs), CODE(spv_screen_at_fs), CODE(spv_screen_tex_at_fs),
     CODE(spv_screen_gs_fs), CODE(spv_screen_tex_gs_fs), CODE(spv_screen_at_gs_fs), CODE(spv_screen_tex_at_gs_fs)}};
#undef CODE
struct Request { VkDevice device; uint32_t flags; };

VkShaderModule load(void *context, bool vertex)
{
    const auto &r = *static_cast<Request *>(context);
    const Code &code = stages[vertex ? 0 : 1][r.flags];
    VkShaderModule module = VK_NULL_HANDLE;
    return rwvkModule(r.device, code.words, code.bytes, &module) == VK_SUCCESS ? module : VK_NULL_HANDLE;
}
}

bool rwvkWorldScreen(RwvkWorld *world, uint32_t flags, RwvkProgram *out)
{
    if (!world || !out || flags >= RWVK_SCREEN_VARIANTS) return false;
    // The code itself is the key, so variants share their vertex stage.
    const Code &v = stages[0][flags], &f = stages[1][flags];
    Request request = {rwvkWorldDevice(world), flags};
    return rwvkProgram(world, reinterpret_cast<const char *>(v.words), v.bytes,
                       reinterpret_cast<const char *>(f.words), f.bytes, load, &request, out);
}
