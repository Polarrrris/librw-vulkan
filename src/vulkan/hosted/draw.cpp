// Records the self-contained 2D and 3D draws. The world (vkworld.h) owns the programs' modules.
#include "hosted.h"
#include <map>
#include <set>
#include <stdio.h>
#include <string.h>

namespace rwvk { namespace hosted {
namespace {
struct Geometry { VkBuffer buffer; VkDeviceSize indices; };

std::map<uint32_t, Program> meshPrograms;
Program screenPrograms[RWVK_SCREEN_VARIANTS];
RwvkUniformSlice meshBlocks[2]; // The block alone, and with the bones after it.
bool changedBlocks[2] = {true, true};
RwvkSlice missing;
uint32_t missingFrame;

std::string Name(const char *format, uint32_t flags)
{
    char name[32];
    snprintf(name, sizeof(name), format, flags);
    return name;
}

const Program *MeshProgram(uint32_t flags, bool warm = true)
{
    const auto found = meshPrograms.find(flags);
    if (found != meshPrograms.end()) return &found->second;
    RwvkProgram built = {};
    if (!rwvkWorldMesh(World(), flags, &built)) return NULL;
    // Change the name with the shader's inputs.
    const Program program = {built.vertex, built.fragment, built.id,
                             flags & RWVK_MESH_SKIN ? RWVK_MESH_SKIN_INPUTS : RWVK_MESH_INPUTS,
                             uint32_t(flags & RWVK_MESH_TEXTURED ? 1 : 0) | (flags & RWVK_MESH_ENV ? 2 : 0),
                             Name("mesh1-%05x", flags)};
    const Program *result = &meshPrograms.insert(std::make_pair(flags, program)).first->second;
    if (warm) WarmPipelines({result});
    return result;
}

const Program *ScreenProgram(uint32_t flags, bool warm = true)
{
    Program &program = screenPrograms[flags];
    if (program.vertex) return &program;
    RwvkProgram built = {};
    if (!rwvkWorldScreen(World(), flags, &built)) return NULL;
    const bool textured = flags & RWVK_SCREEN_TEXTURED;
    program = {built.vertex, built.fragment, built.id,
               1u << RWVK_IN_POSITION | 1u << RWVK_IN_COLOR | uint32_t(textured) << RWVK_IN_TEXCOORD0, textured,
               Name("screen1-%u", flags)};
    if (warm) WarmPipelines({&program});
    return &program;
}

// What a vertex shader reads of an input the vertices lack.
const RwvkSlice &Missing()
{
    if (missingFrame != frameSerial) {
        static const float value[4] = {0, 0, 0, 1};
        missing = Allocate(sizeof(value), 16);
        memcpy(missing.mapped, value, sizeof(value));
        missingFrame = frameSerial;
    }
    return missing;
}

const Program *screenProgram;
VkDescriptorBufferInfo screenBlock;
VkCommandBuffer PrepareScreen(VkPrimitiveTopology topology, const RwvkIm2DLayout *layout)
{
    PrepareTextures(screenProgram->samplers);
    BeginRendering();
    uint32_t strides[RWVK_IN_COUNT] = {};
    VkFormat formats[RWVK_IN_COUNT] = {};
    formats[RWVK_IN_POSITION] = VK_FORMAT_R32G32B32_SFLOAT;
    formats[RWVK_IN_COLOR] = VK_FORMAT_R8G8B8A8_UNORM;
    if (screenProgram->samplers) formats[RWVK_IN_TEXCOORD0] = VK_FORMAT_R32G32_SFLOAT;
    for (uint32_t i = 0; i < RWVK_IN_COUNT; ++i) strides[i] = formats[i] ? layout->stride : 0;
    return PrepareDraw(*screenProgram, topology, strides, formats, screenBlock) ? Cmd() : VK_NULL_HANDLE;
}
} // namespace

void WarmPrograms()
{
    std::set<std::string> names;
    for (const std::string &line : ListedPipelines()) names.insert(line.substr(0, line.find(' ')));
    std::vector<const Program *> programs;
    for (uint32_t flags = 0; flags < RWVK_SCREEN_VARIANTS; ++flags) // The menus come first.
        if (names.count(Name("screen1-%u", flags)))
            if (const Program *program = ScreenProgram(flags, false)) programs.push_back(program);
    for (const std::string &name : names) {
        uint32_t flags;
        if (sscanf(name.c_str(), "mesh1-%x", &flags) == 1 && Name("mesh1-%05x", flags) == name)
            if (const Program *program = MeshProgram(flags, false)) programs.push_back(program);
    }
    WarmPipelines(programs);
}

void DrawScreen(const RwvkScreen *draw)
{
    screenProgram = ScreenProgram(draw->flags | (ConsoleMath() ? uint32_t(RWVK_SCREEN_GS) : 0));
    ConsoleViewport(false); // 2D is Direct3D 9's, whose pixels are where the console has them.
    const uint32_t vertices = draw->vertexCount * RWVK_SCREEN_VERTEX, indices = draw->indexCount * 2;
    const RwvkSlice block = Allocate(sizeof(draw->block), properties.limits.minUniformBufferOffsetAlignment);
    memcpy(block.mapped, &draw->block, sizeof(draw->block));
    screenBlock = {block.buffer, block.offset, sizeof(draw->block)};
    const RwvkSlice slice = Allocate(VkDeviceSize(vertices) + indices, 16);
    const RwvkIm2DBatch batch = {draw->primitive, draw->vertices, vertices, draw->indices, draw->indexCount, indices,
                                 slice.buffer, slice.offset, VkDeviceSize(vertices) + indices, slice.mapped, PrepareScreen};
    if (!screenProgram || !rwvkSubmitIm2D(&batch))
        fprintf(stderr, "rwvk: rejected 2D draw (primitive %u, %u vertices)\n", draw->primitive, draw->vertexCount);
}

void DrawMesh(const RwvkMesh *draw, uint32_t changed)
{
    static const VkPrimitiveTopology topology[] = {
        VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN};
    if (changed & RWVK_MESH_BLOCK_CHANGED) changedBlocks[0] = changedBlocks[1] = true;
    if (changed & RWVK_MESH_BONES_CHANGED) changedBlocks[1] = true;
    // The console tests every model's alpha. Without depth to write there's no test with the player's setting off
    // either: the shader's reference is the console's, not the game's, and would cut a headlight's faint beam short.
    const RwvkRenderState &now = State();
    uint32_t flags = draw->flags;
    GsTest test = GS_GAMES_OWN;
    if (ConsoleMath()) {
        const bool writesDepth = now.depthTest && now.depthWrite;
        flags |= RWVK_MESH_GS;
        test = gsAlphaTest(ConsoleAlphaTest() || !writesDepth, now.blend, writesDepth, now.stencil);
        if (test == GS_SPLIT) flags |= RWVK_MESH_ALPHA_TEST;
        if (test == GS_WHOLE) flags &= ~uint32_t(RWVK_MESH_ALPHA_TEST);
    }
    const Program *program = MeshProgram(flags);
    ConsoleViewport(ConsoleMath());
    const Geometry *stored = static_cast<const Geometry *>(draw->geometry);
    if (!program || (stored && !stored->buffer)) {
        fprintf(stderr, "rwvk: rejected mesh draw %05x\n", draw->flags);
        return;
    }
    PrepareTextures(program->samplers);
    BeginRendering();

    VkBuffer source;
    VkDeviceSize base, indices;
    if (stored) {
        source = stored->buffer;
        base = 0;
        indices = stored->indices;
    } else {
        const VkDeviceSize bytes = VkDeviceSize(draw->vertexCount) * draw->layout.stride;
        indices = (bytes + 3) & ~VkDeviceSize(3);
        const RwvkSlice slice = Allocate(indices + VkDeviceSize(draw->indexCount) * 2, 16);
        memcpy(slice.mapped, draw->vertices, size_t(bytes));
        if (draw->indexCount)
            memcpy(static_cast<char *>(slice.mapped) + indices, draw->indices, size_t(draw->indexCount) * 2);
        source = slice.buffer;
        base = slice.offset;
        indices += base;
    }
    uint32_t strides[RWVK_IN_COUNT] = {};
    VkFormat formats[RWVK_IN_COUNT] = {};
    VkBuffer buffers[RWVK_IN_COUNT] = {};
    VkDeviceSize offsets[RWVK_IN_COUNT] = {};
    for (uint32_t i = 0; i < RWVK_IN_COUNT; ++i) {
        if (!(program->inputs >> i & 1)) continue;
        if (draw->layout.mask >> i & 1) {
            formats[i] = VkFormat(draw->layout.inputs[i].format);
            strides[i] = draw->layout.stride;
            buffers[i] = source;
            offsets[i] = base + draw->layout.inputs[i].offset;
        } else {
            formats[i] = VK_FORMAT_R32G32B32A32_SFLOAT;
            buffers[i] = Missing().buffer;
            offsets[i] = Missing().offset;
        }
    }
    // The stream keeps the block, with the palette behind it.
    const bool skin = draw->flags & RWVK_MESH_SKIN;
    const VkResult uploaded = rwvkGpuUniform(gpu, draw->block, skin ? size_t(RWVK_MESH_SKIN_BLOCK) : sizeof(*draw->block),
                                             changedBlocks[skin], &meshBlocks[skin]);
    if (uploaded != VK_SUCCESS) {
        fprintf(stderr, "rwvk: uniform upload failed (%d)\n", int(uploaded));
        return;
    }
    changedBlocks[skin] = false;
    const VkPrimitiveTopology primitive = topology[draw->primitive - 1];
    if (!PrepareDraw(*program, primitive, strides, formats, meshBlocks[skin].descriptor)) return;
    const RwvkStreams bindings = {RWVK_IN_COUNT, buffers, offsets};
    const bool indexed = draw->indexCount != 0;
    if (!rwvkWorldDraw(World(), Cmd(), &bindings, indexed ? source : VkBuffer(VK_NULL_HANDLE), indexed ? indices : 0, 0,
                       indexed ? draw->indexCount : draw->vertexCount, false))
        fprintf(stderr, "rwvk: rejected mesh draw\n");

    // The pixels that fail. Those that passed have written their depth just now, so nearer than it is what they left out.
    const RwvkRenderState before = State();
    if (test != GS_SPLIT || (before.depthOp != VK_COMPARE_OP_LESS_OR_EQUAL && before.depthOp != VK_COMPARE_OP_LESS))
        return;
    const Program *rest = MeshProgram(flags & ~uint32_t(RWVK_MESH_ALPHA_TEST));
    if (!rest) return;
    RwvkRenderState *state = RenderState(true);
    state->depthWrite = false;
    state->depthOp = VK_COMPARE_OP_LESS;
    if (PrepareDraw(*rest, primitive, strides, formats, meshBlocks[skin].descriptor))
        rwvkWorldDraw(World(), Cmd(), &bindings, indexed ? source : VkBuffer(VK_NULL_HANDLE), indexed ? indices : 0, 0,
                      indexed ? draw->indexCount : draw->vertexCount, false);
    *RenderState(true) = before;
}

void PrepareMesh(uint32_t flags)
{
    MeshProgram(flags);
    if (Settings().ps2.enabled) MeshProgram(flags | RWVK_MESH_GS);
}

void *NewGeometry() { return new Geometry(); }

bool UploadGeometry(const RwvkGeometry *g)
{
    // One buffer: the indices follow the vertices.
    static std::vector<unsigned char> joined;
    const VkDeviceSize indices = (VkDeviceSize(g->vertexBytes) + 3) & ~VkDeviceSize(3);
    const void *data = g->vertices;
    if (g->indexBytes) {
        joined.resize(size_t(indices) + g->indexBytes);
        memcpy(&joined[0], g->vertices, g->vertexBytes);
        memcpy(&joined[size_t(indices)], g->indices, g->indexBytes);
        data = &joined[0];
    }
    VkBuffer buffer;
    if (!CreateStaticBuffer(&buffer, data, g->indexBytes ? indices + g->indexBytes : g->vertexBytes,
                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | (g->indexBytes ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT : 0)))
        return false;
    Geometry *stored = static_cast<Geometry *>(g->handle);
    if (stored->buffer) DestroyBuffer(stored->buffer);
    stored->buffer = buffer;
    stored->indices = indices;
    return true;
}

void ReleaseGeometry(void *handle)
{
    Geometry *stored = static_cast<Geometry *>(handle);
    if (stored->buffer) DestroyBuffer(stored->buffer);
    delete stored;
}

void CloseDraws()
{
    meshPrograms.clear();
    for (Program &program : screenPrograms) program = Program();
}
} } // namespace rwvk::hosted

void *rwvkNewGeometry() { return rwvk::hosted::NewGeometry(); }
void rwvkReleaseGeometry(void *handle) { rwvk::hosted::ReleaseGeometry(handle); }
