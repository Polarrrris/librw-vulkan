// Render states, and the pipelines made from them. A pipeline is one program, vertex layout, topology, blend and
// target; everything else is dynamic state.
#include "hosted.h"
#include <map>
#include <set>
#include <stdio.h>
#include <string.h>

namespace rwvk { namespace hosted {
rwvk::Warmer warmer;

namespace {
enum { INPUTS = RWVK_IN_COUNT };
RwvkRenderState state;
int32_t viewport[4] = {0, 0, 640, 480};
bool dynamicChanged = true, consoleViewport;
VkPipeline current;

std::string Key(uint32_t program, const RwvkPipelineState &st)
{
    RwvkPipelineKey key;
    rwvkPipelineKey(program, &st, &key);
    return std::string(reinterpret_cast<const char *>(key.words), sizeof(key.words));
}

// Reads only the device's handles, so the warm-up thread makes them too.
VkPipeline Make(VkShaderModule vertex, VkShaderModule fragment, const RwvkPipelineState &st)
{
    // Each input has a binding of its own; the draw gives its buffer and offset.
    VkVertexInputBindingDescription bindings[INPUTS];
    VkVertexInputAttributeDescription attributes[INPUTS];
    VkPipelineVertexInputStateCreateInfo input = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    uint32_t count = 0;
    for (uint32_t i = 0; i < INPUTS; ++i) {
        if (st.formats[i] == VK_FORMAT_UNDEFINED) continue;
        bindings[count] = {i, st.strides[i], VK_VERTEX_INPUT_RATE_VERTEX};
        attributes[count++] = {i, i, st.formats[i], 0};
    }
    input.vertexBindingDescriptionCount = input.vertexAttributeDescriptionCount = count;
    input.pVertexBindingDescriptions = bindings;
    input.pVertexAttributeDescriptions = attributes;
    VkPipelineRasterizationStateCreateInfo raster = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.lineWidth = 1;
    const VkPipelineDepthStencilStateCreateInfo depth = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState blend = {};
    rwvkPipelineBlend(&st, &blend);
    static const VkDynamicState states[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP};
    VkPipelineDynamicStateCreateInfo dynamic = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = sizeof(states) / sizeof(*states);
    dynamic.pDynamicStates = states;
    VkPipelineRenderingCreateInfo target = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    target.colorAttachmentCount = 1;
    target.pColorAttachmentFormats = &st.colorFormat;
    target.depthAttachmentFormat = target.stencilAttachmentFormat = st.hasDepth ? depthFormat : VK_FORMAT_UNDEFINED;
    const RwvkPipeline info = {pipelineLayout, VK_NULL_HANDLE, &target, vertex, fragment, st.topology, st.samples, &input,
                               &raster, &depth, &blend, &dynamic};
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result = rwvkCreatePipeline(device, pipelineCache.cache, &info, &pipeline);
    if (result != VK_SUCCESS) fprintf(stderr, "rwvk: a pipeline doesn't build (%d)\n", int(result));
    return pipeline;
}

// ---- Pipelines made before play ----
// One made at its first draw stalls that frame. So each is noted in a list on disk, and the warmer makes the listed
// ones: all of them for the back buffer's format and samples, and a program's when it's met.
std::set<std::string> queued;

// The formats the draws give their inputs.
bool KnownFormat(int format)
{
    switch (format) {
    case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32B32_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT:
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R16G16B16A16_UNORM: return true;
    default: return false;
    }
}

// "program topology depth samples blend src dst src-alpha dst-alpha mask", then "format:stride" per input.
// The color format isn't in it: the settings choose that at each start.
std::string EntryText(const Program &program, const RwvkPipelineState &st)
{
    char text[512];
    int at = snprintf(text, sizeof(text), "%s %u %u %u %u %u %u %u %u %u", program.name.c_str(), unsigned(st.topology),
                      unsigned(st.hasDepth), unsigned(st.samples), unsigned(st.blend), unsigned(st.src), unsigned(st.dst),
                      unsigned(st.srcAlpha), unsigned(st.dstAlpha), unsigned(st.colorWriteMask));
    for (uint32_t i = 0; i < INPUTS; ++i)
        at += snprintf(text + at, sizeof(text) - at, " %d:%u", int(st.formats[i]), st.formats[i] ? st.strides[i] : 0u);
    return text;
}

// Only what EntryText writes: the values go to the driver.
bool ParseEntry(const char *line, std::string &name, RwvkPipelineState &st)
{
    char program[32];
    unsigned topology, depth, samples, blend, factors[4], mask;
    int used = 0;
    if (sscanf(line, "%31s %u %u %u %u %u %u %u %u %u%n", program, &topology, &depth, &samples, &blend, factors, factors + 1,
               factors + 2, factors + 3, &mask, &used) != 10)
        return false;
    if (topology < VK_PRIMITIVE_TOPOLOGY_LINE_LIST || topology > VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN || depth > 1 || blend > 1 ||
        samples < 1 || samples > 64 || samples & (samples - 1) || mask > 15)
        return false;
    for (unsigned factor : factors)
        if (factor > VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA) return false;
    name = program;
    st = {VkPrimitiveTopology(topology), depth != 0, VkSampleCountFlagBits(samples), VK_FORMAT_UNDEFINED, blend != 0,
          VkBlendFactor(factors[0]), VkBlendFactor(factors[1]), VkBlendFactor(factors[2]), VkBlendFactor(factors[3]), mask,
          {}, {}};
    line += used;
    for (uint32_t i = 0; i < INPUTS; ++i, line += used) {
        int format;
        unsigned stride;
        if (sscanf(line, " %d:%u%n", &format, &stride, &used) != 2) return false;
        if (format ? !KnownFormat(format) || stride > 256 : stride != 0) return false;
        st.formats[i] = VkFormat(format);
        st.strides[i] = stride;
    }
    return !*line;
}

void SetDynamicState(VkCommandBuffer cmd)
{
    RwvkDynamic d = {};
    memcpy(d.viewport, viewport, sizeof(viewport));
    if (!currentTarget) ToFrame(d.viewport, false);
    d.bias = state.depthBias;
    d.depthTest = state.depthTest;
    d.depthWrite = state.depthWrite;
    d.stencil = state.stencil;
    d.depthOp = state.depthOp;
    d.ops = {state.fail, state.pass, state.depthFail, state.stencilOp, state.stencilMask, state.stencilWriteMask,
             state.stencilRef};
    if (consoleViewport) {
        d.shift[0] = 0.5f;
        d.shift[1] = -0.5f;
    }
    // The console draws both sides of everything.
    d.cull = state.cullDisabled || ConsoleMath() ? 0 : VkCullModeFlags(state.cullMode);
    d.front = state.winding ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    const Image &color = TargetColor();
    rwvkDynamic(cmd, {color.width, color.height}, &d);
}
} // namespace

const RwvkRenderState &State() { return state; }
RwvkRenderState *RenderState(bool dynamic)
{
    dynamicChanged |= dynamic;
    return &state;
}
void SetViewport(const RwvkViewport *v)
{
    const int32_t next[4] = {v->x, v->y, int32_t(v->width), int32_t(v->height)};
    memcpy(viewport, next, sizeof(viewport));
    dynamicChanged = true;
}
void ConsoleViewport(bool on)
{
    dynamicChanged |= on != consoleViewport;
    consoleViewport = on;
}
void InvalidateState()
{
    dynamicChanged = true;
    current = VK_NULL_HANDLE;
}

bool PipelineEntryValid(const char *line)
{
    std::string name;
    RwvkPipelineState st;
    return ParseEntry(line, name, st);
}

void WarmPipelines(const std::vector<const Program *> &programs)
{
    typedef std::multimap<std::string, RwvkPipelineState> Entries;
    static Entries entries;
    static bool read;
    if (!read) {
        std::string name;
        RwvkPipelineState st;
        for (const std::string &line : ListedPipelines())
            if (ParseEntry(line.c_str(), name, st)) entries.insert(std::make_pair(name, st));
        read = true;
    }
    std::vector<rwvk::Warmer::Job> jobs;
    for (const Program *program : programs) {
        const std::pair<Entries::iterator, Entries::iterator> found = entries.equal_range(program->name);
        for (Entries::iterator at = found.first; at != found.second; ++at) {
            RwvkPipelineState st = at->second;
            // Several samples are the back buffer's, whose setting may have been another then.
            if (st.samples != VK_SAMPLE_COUNT_1_BIT) st.samples = BackSamples();
            uint32_t inputs = 0;
            for (uint32_t i = 0; i < INPUTS; ++i) inputs |= uint32_t(st.formats[i] != VK_FORMAT_UNDEFINED) << i;
            if (inputs != program->inputs) continue;
            st.colorFormat = ColorFormat();
            const std::string key = Key(program->id, st);
            if (rwvkWorldPipeline(World(), key.data(), key.size(), VK_NULL_HANDLE) || !queued.insert(key).second) continue;
            const VkShaderModule vertex = program->vertex, fragment = program->fragment;
            jobs.push_back(std::make_pair(key, [vertex, fragment, st] { return Make(vertex, fragment, st); }));
        }
    }
    warmer.queue(jobs, true);
}

void WarmDrain()
{
    for (const auto &m : warmer.take()) {
        rwvkWorldPipeline(World(), m.first.data(), m.first.size(), m.second);
        CacheGrew();
    }
}

void WarmStop()
{
    warmer.stop();
    WarmDrain();
}

bool PrepareDraw(const Program &program, VkPrimitiveTopology topology, const uint32_t *strides, const VkFormat *formats,
                 const VkDescriptorBufferInfo &block)
{
    if (viewport[2] <= 0 || viewport[3] <= 0) return false;
    VkCommandBuffer cmd = Cmd();
    RwvkPipelineState st = {};
    st.topology = topology;
    st.hasDepth = rwvkGpuHasDepth(gpu, TargetColor().image);
    st.samples = currentTarget ? VK_SAMPLE_COUNT_1_BIT : BackSamples();
    st.colorFormat = ColorFormat();
    rwvkPipelineMaterial(&st, &state, formats, strides);
    const std::string key = Key(program.id, st);
    VkPipeline pipeline = rwvkWorldPipeline(World(), key.data(), key.size(), VK_NULL_HANDLE);
    if (!pipeline) {
        const unsigned long long start = Nanoseconds();
        warmer.settle(key);
        WarmDrain();
        pipeline = rwvkWorldPipeline(World(), key.data(), key.size(), VK_NULL_HANDLE);
        const bool made = pipeline != VK_NULL_HANDLE;
        if (!made) pipeline = Make(program.vertex, program.fragment, st);
        const unsigned long long took = Nanoseconds() - start;
        host.waited(RWVK_WAIT_PIPELINE, took);
        if (host.trace) fprintf(stderr, "rwvk: a draw waited %.1f ms for %s%s\n", took / 1e6, EntryText(program, st).c_str(), made ? " (underway)" : "");
        if (!pipeline) return false;
        if (!made) {
            pipeline = rwvkWorldPipeline(World(), key.data(), key.size(), pipeline);
            NotePipeline(EntryText(program, st));
        }
    }
    if (pipeline != current) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        current = pipeline;
    }
    if (dynamicChanged) {
        SetDynamicState(cmd);
        dynamicChanged = false;
    }
    VkDescriptorImageInfo images[3];
    for (uint32_t slot = 0; slot < 3; ++slot)
        if (program.samplers >> slot & 1) TextureDescriptor(slot, images[slot]);
    return rwvkWorldDescriptors(World(), cmd, pipelineLayout, pushDescriptors, &block, images, program.samplers);
}
} } // namespace rwvk::hosted
