// The PS2 picture: the game's 3D scene drawn at the console's size, and put on the back buffer as its video output
// would. The game goes on in the back buffer's coordinates; what it draws after the picture's end is untouched by it.
#include "hosted.h"
#include "../vkborrow.h"
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <string.h>

namespace rwvk { namespace hosted {
namespace {
#include "../vkps2.inc"

enum { FLICKER = 1, COLORS16 = 2, HARD = 4, VARIANTS = 8 };
struct Code { const uint32_t *words; size_t bytes; };
#define CODE(name) {name, sizeof(name)}
const Code fragments[VARIANTS] = {CODE(spv_ps2_0_fs), CODE(spv_ps2_1_fs), CODE(spv_ps2_2_fs), CODE(spv_ps2_3_fs),
                                  CODE(spv_ps2_4_fs), CODE(spv_ps2_5_fs), CODE(spv_ps2_6_fs), CODE(spv_ps2_7_fs)};
#undef CODE

Image scene, sceneDepth;
RwvkPs2 options;    // As they were when the picture began.
bool open, inScene; // Without memory for a scene the picture is drawn on the back buffer at once, with PC's maths.
VkSampler samplers[2];

VkSampler Sampler(VkFilter filter)
{
    VkSampler &sampler = samplers[filter == VK_FILTER_LINEAR];
    if (!sampler) sampler = MakeSampler(filter);
    return sampler;
}

// Compatible with the back buffer's rendering, so that what follows the picture is in the same pass.
VkPipeline Output(uint32_t flags)
{
    char key[32];
    const int length = snprintf(key, sizeof(key), "ps2 picture %u %d", flags, int(ColorFormat()));
    VkPipeline pipeline = rwvkWorldPipeline(World(), key, size_t(length), VK_NULL_HANDLE);
    if (pipeline) return pipeline;
    VkShaderModule vertex = VK_NULL_HANDLE, fragment = VK_NULL_HANDLE;
    VkResult result = rwvkModule(device, spv_picture_vs, sizeof(spv_picture_vs), &vertex);
    if (result == VK_SUCCESS) result = rwvkModule(device, fragments[flags].words, fragments[flags].bytes, &fragment);
    if (result == VK_SUCCESS) {
        const VkFormat format = ColorFormat();
        VkPipelineRenderingCreateInfo target = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        target.colorAttachmentCount = 1;
        target.pColorAttachmentFormats = &format;
        target.depthAttachmentFormat = target.stencilAttachmentFormat = depthFormat;
        const VkPipelineVertexInputStateCreateInfo input = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineRasterizationStateCreateInfo raster = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.lineWidth = 1;
        const VkPipelineDepthStencilStateCreateInfo depth = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState color = {};
        color.colorWriteMask = 15;
        static const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = states;
        const RwvkPipeline info = {pipelineLayout, VK_NULL_HANDLE, &target, vertex, fragment,
                                   VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_SAMPLE_COUNT_1_BIT, &input, &raster, &depth,
                                   &color, &dynamic};
        result = rwvkCreatePipeline(device, pipelineCache.cache, &info, &pipeline);
    }
    vkDestroyShaderModule(device, vertex, NULL);
    vkDestroyShaderModule(device, fragment, NULL);
    if (result != VK_SUCCESS) {
        fprintf(stderr, "rwvk: the PS2 picture's pipeline doesn't build (%d)\n", int(result));
        return VK_NULL_HANDLE;
    }
    return rwvkWorldPipeline(World(), key, size_t(length), pipeline);
}

bool MakeScene(uint32_t width, uint32_t height)
{
    if (scene.width == width && scene.height == height && scene.format == ColorFormat()) return true;
    EndRendering();
    DestroyImage(scene);
    DestroyImage(sceneDepth);
    if (!CreateImage(scene, width, height, 1, ColorFormat(),
                     VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT) ||
        !CreateImage(sceneDepth, width, height, 1, depthFormat,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ||
        rwvkGpuSetTarget(gpu, scene.image, sceneDepth.image, VK_NULL_HANDLE, VK_NULL_HANDLE) != VK_SUCCESS) {
        DestroyImage(scene);
        DestroyImage(sceneDepth);
        return false;
    }
    rwvkInitTarget(Cmd(), scene.image, false);
    rwvkInitTarget(Cmd(), sceneDepth.image, true);
    scene.layout = VK_IMAGE_LAYOUT_GENERAL;
    sceneDepth.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    scene.recorded = sceneDepth.recorded = frameSerial;
    if (host.trace) fprintf(stderr, "renderer: PS2 picture, scene %ux%u\n", width, height);
    return true;
}
} // namespace

static Image *instead;
void DrawPictureTo(Image *image) { instead = image; }
Image &FrameColor() { return instead ? *instead : inScene ? scene : BackBuffer(); }
bool InPicture() { return inScene; }
bool ConsoleMath() { return inScene && !currentTarget; }
VkSampler PictureSampler() { return Sampler(VK_FILTER_LINEAR); }
bool ConsoleAlphaTest() { return open && !currentTarget && options.alphaTest; }

void ToFrame(int32_t *rect, bool corners)
{
    if (!inScene) return;
    const Image &back = BackBuffer();
    // Both edges are scaled, so that neighbouring rectangles stay neighbours.
    for (int i = 0; i < 2; ++i) {
        const double scale = i ? double(scene.height) / back.height : double(scene.width) / back.width;
        const int32_t from = rect[i], to = corners ? rect[i + 2] : rect[i] + rect[i + 2];
        const int32_t a = int32_t(floor(from * scale + 0.5)), b = int32_t(floor(to * scale + 0.5));
        rect[i] = a;
        rect[i + 2] = corners ? b : b - a;
    }
}

static void Begin()
{
    options = Settings().ps2;
    if (!options.enabled) return;
    open = true;
    const Image &back = BackBuffer();
    const uint32_t most = properties.limits.maxImageDimension2D;
    const uint32_t width = options.width && options.height ? std::min(options.width, most) : back.width;
    const uint32_t height = options.width && options.height ? std::min(options.height, most) : back.height;
    if (!MakeScene(width, height)) return;
    EndRendering();
    inScene = true;
    InvalidateState();
}

void EndPicture()
{
    open = false;
    if (!inScene) return;
    inScene = false;
    RwvkTarget *const selected = currentTarget;
    currentTarget = NULL;
    EndRendering();
    Transition(scene, VK_IMAGE_LAYOUT_GENERAL); // Drawn to, now sampled.
    BeginRendering();
    const Image &back = BackBuffer();
    float width = float(back.width), height = float(back.height);
    if (options.aspect > 0) {
        if (width > height * options.aspect) width = floorf(height * options.aspect + 0.5f);
        else height = floorf(width / options.aspect + 0.5f);
    }
    // The depth is the last frame's.
    const float black[4] = {0, 0, 0, 1};
    rwvkClearTarget(Cmd(), {back.width, back.height}, NULL, black, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 1, 0);
    const uint32_t flags = (options.flicker ? FLICKER : 0) | (options.colors16 ? COLORS16 : 0) | (options.hard ? HARD : 0);
    if (const VkPipeline pipeline = Output(flags)) {
        const VkViewport viewport = {floorf((back.width - width) / 2), floorf((back.height - height) / 2), width, height, 0, 1};
        const VkRect2D scissor = {{0, 0}, {back.width, back.height}};
        vkCmdSetViewport(Cmd(), 0, 1, &viewport);
        vkCmdSetScissor(Cmd(), 0, 1, &scissor);
        vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        const VkDescriptorImageInfo image = {Sampler(options.hard ? VK_FILTER_NEAREST : VK_FILTER_LINEAR), scene.view,
                                             VK_IMAGE_LAYOUT_GENERAL};
        if (rwvkWorldDescriptors(World(), Cmd(), pipelineLayout, pushDescriptors, NULL, &image, 1)) vkCmdDraw(Cmd(), 3, 1, 0, 0);
    }
    scene.sampled = true;
    scene.recorded = frameSerial;
    if (selected) EndRendering();
    currentTarget = selected;
    InvalidateState();
}

void Picture(uint32_t begin)
{
    if (begin && !open) Begin();
    else if (!begin) EndPicture();
}
} } // namespace rwvk::hosted

void rwvkBeginPicture() { rwvkSend(RWVK_PICTURE, uint32_t(1)); }
void rwvkEndPicture() { rwvkSend(RWVK_PICTURE, uint32_t(0)); }
