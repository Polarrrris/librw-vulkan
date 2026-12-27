// Inside vkrenderer.h's renderer: one device and window, two frames in flight. The units above it own the memory,
// frames, swapchain and modules; this picks the device and keeps what the game's commands need.
//
// Images keep OpenGL's row order, so counter-clockwise front faces are Vulkan's clockwise ones. Only the swap turns
// the picture over.
#pragma once
#include "../vkgsrules.h"
#include "../vkmaterial.h"
#include "../vkpass.h"
#include "../vkrenderer.h"
#include "../vkwarm.h"
#include <string>
#include <vector>

namespace rwvk { namespace hosted {
typedef RwvkTrackedImage Image;
struct Program {
    VkShaderModule vertex, fragment;
    uint32_t id, inputs, samplers; // Masks of input locations and texture slots.
    std::string name;              // Finds its pipelines in the list on disk.
};

extern VkPhysicalDevice physicalDevice;
extern VkDevice device;
extern VkPhysicalDeviceProperties properties;
extern VkPhysicalDeviceFeatures features;
extern VkFormat depthFormat;
extern VkPipelineLayout pipelineLayout;
extern rwvk::PipelineCache pipelineCache;
extern rwvk::Warmer warmer; // Makes pipelines ahead and writes the cache.
extern PFN_vkCmdPushDescriptorSetKHR pushDescriptors;
extern RwvkGpu *gpu;
extern RwvkStream *stream; // From the queue's opening to the device's end.
extern uint32_t frameSerial;
extern RwvkHost host;

inline RwvkSettings Settings()
{
    RwvkSettings now = {};
    host.settings(&now);
    return now;
}
RwvkWorld *World();
unsigned long long Nanoseconds();
void Require(bool valid, const char *operation);

// queue.cpp
bool OpenQueue();

// device.cpp
bool Open();                    // Or says why not, through the host's failed.
VkCommandBuffer Cmd();          // Begins the frame at its first command.
void BeginRendering();          // On the selected target.
void EndRendering();            // For transfers and barriers.
RwvkSlice Allocate(VkDeviceSize bytes, VkDeviceSize alignment); // For this frame's commands.
void Transition(Image &, VkImageLayout);
bool CreateImage(Image &, uint32_t width, uint32_t height, uint32_t mips, VkFormat, VkImageUsageFlags, VkImageAspectFlags,
                 const VkComponentMapping *swizzle = NULL, VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);
void DestroyImage(Image &);     // After the frames that use it.
void WriteMip(Image &, VkBuffer, const VkBufferImageCopy &);
bool CreateStaticBuffer(VkBuffer *, const void *, VkDeviceSize, VkBufferUsageFlags);
void DestroyBuffer(VkBuffer);
Image &BackBuffer();            // Its resolve, up to date after ResolveBack.
void ResolveBack();
VkSampler MakeSampler(VkFilter);
VkSampleCountFlagBits BackSamples();
VkFormat ColorFormat();         // The back buffer's and the targets', for every pipeline.

// texture.cpp
extern RwvkTarget *currentTarget; // NULL: the back buffer.
extern uint64_t textureBytes;     // What the textures' levels take, for the trace.
extern uint32_t textureCount;
Image &TargetColor();
void OpenTextures();
void PrepareTextures(uint32_t slots); // Before the rendering that samples them.
void TextureDescriptor(uint32_t slot, VkDescriptorImageInfo &);
void SetTargetFormat(VkFormat);

// picture.cpp
void Picture(uint32_t begin);
void EndPicture();
Image &FrameColor();            // What the game takes for the back buffer: the picture's scene, or the back buffer.
void ToFrame(int32_t *rect, bool corners); // From the back buffer's pixels: x, y, width, height, or two corners.
bool ConsoleAlphaTest();
bool InPicture();               // Between its begin and its end, and it has a scene.
bool ConsoleMath();             // What's drawn now goes into the scene: with the GS's maths.
VkSampler PictureSampler();     // Linear.
void DrawPictureTo(Image *);    // In place of the scene, until NULL gives it back. Outside a rendering.

// console.cpp
void ConsolePass(const RwvkConsolePass *);

// pipelines.cpp
void InvalidateState();         // A new command buffer.
void ConsoleViewport(bool on);  // 3D as the GS has it: pixels are sampled at their top left corner.
const RwvkRenderState &State();
// Binds the pipeline for the target, the dynamic state, the block and the textures.
bool PrepareDraw(const Program &, VkPrimitiveTopology, const uint32_t *strides, const VkFormat *formats,
                 const VkDescriptorBufferInfo &block);
// Has the programs' listed pipelines made ahead, in this order and before what's queued.
void WarmPipelines(const std::vector<const Program *> &);
void WarmDrain();
void WarmStop();
bool PipelineEntryValid(const char *line);

// cache.cpp: the pipeline cache and the pipelines' list, in the host's cache folder.
void OpenCache();
void SaveCache(int frame);
void CloseCache();
void CacheGrew();
void NotePipeline(const std::string &entry);
const std::vector<std::string> &ListedPipelines();

// draw.cpp
void WarmPrograms(); // The list's, for the back buffer as it is now.
void CloseDraws(); // Before the world closes.

// What the stream calls.
RwvkRenderState *RenderState(bool dynamic);
void BindTexture(const RwvkTextureBinding *);
void DrawScreen(const RwvkScreen *);
void DrawMesh(const RwvkMesh *, uint32_t changed);
void PrepareMesh(uint32_t flags);
bool UploadGeometry(const RwvkGeometry *);
void ReleaseGeometry(void *);
void *NewGeometry(); // Either thread: an empty handle.
void InitTexture(void *);
void UploadMip(const RwvkMip *);
void CopyBack(const RwvkBlitRect *);
void CreateTarget(void *);
void SelectTarget(void *);
void SetViewport(const RwvkViewport *);
void Clear(const RwvkClear *);
void Present();
void Readback(const RwvkReadback *);
} } // namespace rwvk::hosted
