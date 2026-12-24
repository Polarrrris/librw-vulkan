// What the PS2 version of San Andreas does with the finished scene, before the HUD: its colour filter, its glow and its
// heat haze, as in its own GS commands. Each reads a copy of the scene and draws over it (shaders/console.frag).
#include "hosted.h"
#include "../vkborrow.h"
#include <algorithm>
#include <stdio.h>
#include <string.h>

namespace rwvk { namespace hosted {
namespace {
#include "../vkconsole.inc"

enum Step { FILTER, HALF, QUARTER, GLOW, HAZE, STEPS };
struct Code { const uint32_t *words; size_t bytes; };
#define CODE(name) {name, sizeof(name)}
const Code fragments[STEPS] = {CODE(spv_console_filter_fs), CODE(spv_console_half_fs), CODE(spv_console_quarter_fs),
                               CODE(spv_console_glow_fs), CODE(spv_console_haze_fs)};
const Code vertices[2] = {CODE(spv_console_vs), CODE(spv_console_haze_vs)};
#undef CODE

struct Block { // shaders/console.glsl's
    float size[4];
    int32_t color1[4], color2[4], level[4], haze[4], sprites[RWVK_CONSOLE_SPRITES][4];
};

Image before, half, quarter; // The scene as it was, and the glow's two small ones. Those have the top row first.

VkPipeline Pipeline(Step step)
{
    char key[32];
    const int length = snprintf(key, sizeof(key), "console %d %d", int(step), int(ColorFormat()));
    VkPipeline pipeline = rwvkWorldPipeline(World(), key, size_t(length), VK_NULL_HANDLE);
    if (pipeline) return pipeline;
    const Code &v = vertices[step == HAZE], &f = fragments[step];
    VkShaderModule vertex = VK_NULL_HANDLE, fragment = VK_NULL_HANDLE;
    VkResult result = rwvkModule(device, v.words, v.bytes, &vertex);
    if (result == VK_SUCCESS) result = rwvkModule(device, f.words, f.bytes, &fragment);
    if (result == VK_SUCCESS) {
        const VkFormat format = ColorFormat();
        VkPipelineRenderingCreateInfo target = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        target.colorAttachmentCount = 1;
        target.pColorAttachmentFormats = &format;
        if (step != HALF && step != QUARTER) target.depthAttachmentFormat = target.stencilAttachmentFormat = depthFormat;
        const VkPipelineVertexInputStateCreateInfo input = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineRasterizationStateCreateInfo raster = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.lineWidth = 1;
        const VkPipelineDepthStencilStateCreateInfo depth = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState color = {};
        color.colorWriteMask = 15;
        if (step == HAZE) {
            color.blendEnable = VK_TRUE;
            color.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            color.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            color.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            color.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        }
        static const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = states;
        const RwvkPipeline info = {pipelineLayout, VK_NULL_HANDLE, &target, vertex, fragment,
                                   step == HAZE ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                                   VK_SAMPLE_COUNT_1_BIT, &input, &raster, &depth, &color, &dynamic};
        result = rwvkCreatePipeline(device, pipelineCache.cache, &info, &pipeline);
    }
    vkDestroyShaderModule(device, vertex, NULL);
    vkDestroyShaderModule(device, fragment, NULL);
    if (result != VK_SUCCESS) {
        fprintf(stderr, "rwvk: a pipeline of the console's picture doesn't build (%d)\n", int(result));
        return VK_NULL_HANDLE;
    }
    return rwvkWorldPipeline(World(), key, size_t(length), pipeline);
}

bool Make(Image &image, uint32_t width, uint32_t height)
{
    if (image.width == width && image.height == height && image.format == ColorFormat()) return true;
    EndRendering();
    DestroyImage(image);
    if (!CreateImage(image, width, height, 1, ColorFormat(),
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT) ||
        rwvkGpuSetTarget(gpu, image.image, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE) != VK_SUCCESS) {
        DestroyImage(image);
        return false;
    }
    rwvkInitTarget(Cmd(), image.image, false);
    image.layout = VK_IMAGE_LAYOUT_GENERAL;
    image.recorded = frameSerial;
    return true;
}

// The scene (NULL) or one of the small ones
bool Draw(Step step, Image *target, Image &from, Image *second, const RwvkSlice &block, uint32_t instances = 1)
{
    const VkPipeline pipeline = Pipeline(step);
    if (!pipeline) return false;
    EndRendering();
    Image *const sampled[2] = {&from, second};
    VkDescriptorImageInfo images[2];
    for (int i = 0; i < 2; ++i) {
        if (!sampled[i]) continue;
        if (sampled[i]->drawnTo) Transition(*sampled[i], VK_IMAGE_LAYOUT_GENERAL);
        images[i] = {PictureSampler(), sampled[i]->view, VK_IMAGE_LAYOUT_GENERAL};
    }
    DrawPictureTo(target);
    BeginRendering();
    const Image &to = FrameColor();
    const VkViewport viewport = {0, 0, float(to.width), float(to.height), 0, 1};
    const VkRect2D scissor = {{0, 0}, {to.width, to.height}};
    vkCmdSetViewport(Cmd(), 0, 1, &viewport);
    vkCmdSetScissor(Cmd(), 0, 1, &scissor);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    const VkDescriptorBufferInfo uniform = {block.buffer, block.offset, sizeof(Block)};
    const bool bound = rwvkWorldDescriptors(World(), Cmd(), pipelineLayout, pushDescriptors, &uniform, images, second ? 3 : 1);
    if (bound) vkCmdDraw(Cmd(), step == HAZE ? 4 : 3, instances, 0, 0);
    EndRendering();
    for (Image *image : sampled)
        if (image) {
            image->sampled = true;
            image->recorded = frameSerial;
        }
    DrawPictureTo(NULL);
    return bound;
}

bool Copy(Image &scene)
{
    if (!Make(before, scene.width, scene.height)) return false;
    EndRendering();
    VkImageBlit blit = {};
    blit.srcSubresource = blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = blit.dstOffsets[1] = {int32_t(scene.width), int32_t(scene.height), 1};
    rwvkBlit(Cmd(), scene.image, before.image, VK_IMAGE_LAYOUT_GENERAL, &blit);
    before.recorded = scene.recorded = frameSerial;
    return true;
}
} // namespace

void ConsolePass(const RwvkConsolePass *pass)
{
    if (!InPicture() || currentTarget) return;
    Image &scene = FrameColor();
    if (!Copy(scene)) return;
    const RwvkSlice slice = Allocate(sizeof(Block), properties.limits.minUniformBufferOffsetAlignment);
    static Block block;
    memset(&block, 0, sizeof(block));
    block.size[0] = float(scene.width);
    block.size[1] = float(scene.height);
    block.size[2] = float(RWVK_CONSOLE_WIDTH) / scene.width;
    block.size[3] = float(RWVK_CONSOLE_HEIGHT) / scene.height;
    memcpy(block.color1, pass->color1, sizeof(pass->color1));
    memcpy(block.color2, pass->color2, sizeof(pass->color2));
    block.color2[3] = pass->strength;
    block.level[0] = pass->limit;
    block.level[1] = block.level[2] = pass->strength;
    memcpy(block.haze, pass->size, sizeof(pass->size));
    for (uint32_t i = 0; i < pass->count; ++i)
        for (int k = 0; k < 4; ++k) block.sprites[i][k] = pass->sprites[i][k];
    memcpy(slice.mapped, &block, sizeof(block));

    switch (pass->kind) {
    case RWVK_CONSOLE_FILTER: Draw(FILTER, NULL, before, NULL, slice); break;
    case RWVK_CONSOLE_GLOW:
        if (Make(half, 321, 225) && Make(quarter, 161, 113) && Draw(HALF, &half, before, NULL, slice) &&
            Draw(QUARTER, &quarter, half, NULL, slice))
            Draw(GLOW, NULL, before, &quarter, slice);
        break;
    case RWVK_CONSOLE_HAZE:
        if (pass->count) Draw(HAZE, NULL, before, NULL, slice, pass->count);
        break;
    }
    InvalidateState();
}
} } // namespace rwvk::hosted

void rwvkConsolePass(const RwvkConsolePass &pass) { rwvkSend(RWVK_CONSOLE_PASS, pass); }
