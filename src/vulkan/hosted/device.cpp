// The window's Vulkan device: opening it, the swapchain, the frames, the back buffer and the swap.
#include "hosted.h"
#include <algorithm>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

namespace rwvk { namespace hosted {
VkPhysicalDevice physicalDevice;
VkDevice device;
VkPhysicalDeviceProperties properties;
VkPhysicalDeviceFeatures features;
VkFormat depthFormat;
VkPipelineLayout pipelineLayout;
PFN_vkCmdPushDescriptorSetKHR pushDescriptors;
RwvkGpu *gpu;
uint32_t frameSerial;
RwvkHost host;

namespace {
enum { FRAMES = 2 };
VkInstance instance;
VkQueue queue;
uint32_t queueFamily;
VkSurfaceKHR surface;
RwvkWorld *world;
RwvkSlot slots[FRAMES];
uint32_t frameIndex;
bool recording, rendering;

VkSwapchainKHR swapchain;
VkFormat swapFormat;
VkExtent2D swapExtent;
bool swapStale, swapVsync, swapMailbox;

// Frame Pacing: the device was opened with VK_KHR_present_id and VK_KHR_present_wait; each present's id (one
// count for every swapchain, so it only grows), and the paced presents in a row whose wait timed out
bool presentWait;
PFN_vkWaitForPresentKHR waitForPresent;
uint64_t presentId;
unsigned presentWaitTimeouts;
uint64_t swapchainLastId;  // the last present's id on this swapchain, 0 none yet (Frame Pacing's lag 1 waits for it)
// Frame Pacing below the refresh: the instance has VK_KHR_get_surface_capabilities2 (to ask the surface), the
// device was opened with VK_EXT_present_timing and its relative times, which the window's surface takes too, and the
// latest present stage the surface reports, which the target times are for. A paced swap with a frame limit of the
// refresh over a whole number then asks for its frame to be shown that many refreshes after the one before, and the
// render thread holds the main thread's next frame back until it can just make its slot: it starts that long before
// the slot that the slowest of the last frames (timedWork: from a frame's start to its present) still makes it, with
// half a refresh to spare. Vulkan headers older than the extension (Ubuntu 24.04's 1.3.275) build without it:
// such a build leaves the frame limit to the timer
bool surfaceCapabilities2;
bool presentTiming;
bool swapTimed;  // the swapchain was made for timed presents
bool presentsSeen;  // a paced present's wait has come back on this window
#if defined(VK_EXT_present_timing)
VkPresentStageFlagsEXT presentTimingStage;
PFN_vkGetSwapchainTimingPropertiesEXT getSwapchainTiming;
#endif
uint64_t presentTimingDomain;
unsigned long long timedStart;  // when the main thread was let go to start the frame now presented; 0 unknown
unsigned long long timedWork[16];
unsigned timedWorkIndex;
bool windowExtension;  // the device was opened with the window's extension (the host's deviceExtension)
bool sharedBuffers;    // The device's memory is the host's: static buffers are written in place.

// With antialiasing the back buffer is drawn in backMultisampled, and backColor is its resolve, made when
// something reads it: the camera's copies, a read of its pixels, the swap.
Image backColor, backDepth, backMultisampled;
VkSampleCountFlagBits backSamples = VK_SAMPLE_COUNT_1_BIT;
bool backUnresolved;

// The swap's passes (RWVK_POST_*), and the tables they read: 256 entries, or both bytes of 256 for Smooth Gradients.
VkPipeline postPipelines[RWVK_POST_VARIANTS];
bool postFailed[RWVK_POST_VARIANTS];
Image gammaTable, smoothTable;
unsigned gammaSeen = ~0u, smoothSeen = ~0u;
VkSampler nearestSampler, linearSampler;
int frameNumber;

// Smooth Gradients: whether the device has 16-bit targets, their sample counts, and what the swap does now.
bool highPrecisionSupported, smooth, highPrecision;
VkSampleCountFlags highPrecisionSampleCounts = VK_SAMPLE_COUNT_1_BIT;

const char *ResultName(VkResult result)
{
    switch (result)
    {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_INCOMPLETE: return "VK_INCOMPLETE";
    case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
    case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
    case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR: return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
    case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
    case VK_ERROR_INCOMPATIBLE_DISPLAY_KHR: return "VK_ERROR_INCOMPATIBLE_DISPLAY_KHR";
    default: return "an error";
    }
}

// while Open runs: a failed call is kept as the reason the backend didn't start, and Open gives up, so the
// game reports it and ends rather than aborting; once it runs, the game can't go on without it
bool opening;
char openFailure[256];

bool Check(VkResult result, const char *what)
{
    if (result == VK_SUCCESS)
        return true;
    if (opening)
    {
        if (!openFailure[0])
            snprintf(openFailure, sizeof(openFailure), "%s failed (%s, %d)", what, ResultName(result), (int)result);
        return false;
    }
    fprintf(stderr,
            "renderer: Vulkan: %s failed (%s, %d): the Vulkan driver failed while the game ran\n",
            what, ResultName(result), (int)result);
    abort();
    return false;
}

} // namespace

VkSampler MakeSampler(VkFilter filter)
{
    VkSamplerCreateInfo info = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = filter;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    // Above every key of the textures'.
    Check(rwvkGpuSampler(gpu, 1ull << 32 | uint32_t(filter), &info, &sampler), "rwvkGpuSampler");
    return sampler;
}

namespace {
// the count of samples the back buffer takes: PC's Antialiasing's, or with Smooth Gradients' 16-bit back buffer
// the largest it has that isn't more
VkSampleCountFlagBits WantedSamples()
{
    const RwvkSettings now = Settings();
    unsigned samples = now.ps2.enabled ? 1 : now.samples;
    while (highPrecision && samples > 1 && !(highPrecisionSampleCounts & samples))
        samples >>= 1;
    return (VkSampleCountFlagBits)samples;
}

// Smooth Gradients: the row's state as the swap takes it (as the device opens, then at each present): its
// pass, and the 16-bit targets where the device has them, the render targets' images made again when that changes
// (the back buffer by MakeBackBuffer, after)
void TakeSmoothGradients()
{
    const RwvkSettings now = Settings();
    bool wanted = now.smoothGradients && !now.ps2.enabled;
    bool wantedHigh = wanted && highPrecisionSupported;
    if (wanted != smooth && host.trace)
    {
        if (!wanted)
            fprintf(stderr, "renderer: smooth gradients off: 8-bit targets, no dither\n");
        else if (wantedHigh)
            fprintf(stderr, "renderer: smooth gradients on: 16-bit targets (R16G16B16A16_UNORM), the swap dithered\n");
        else
            fprintf(stderr, "renderer: smooth gradients on: dither only, no 16-bit targets\n");
    }
    smooth = wanted;
    if (wantedHigh != highPrecision)
    {
        highPrecision = wantedHigh;
        SetTargetFormat(ColorFormat());
    }
}

// The game's video mode: color, sampled by the swap, copied from by the cameras and read back, and D24S8.
void MakeBackBuffer()
{
    const RwvkSettings now = Settings();
    const uint32_t width = now.width, height = now.height;
    const VkSampleCountFlagBits samples = WantedSamples();
    if (backColor.width == width && backColor.height == height && backSamples == samples && backColor.format == ColorFormat())
        return;
    EndRendering();
    DestroyImage(backColor);
    DestroyImage(backDepth);
    DestroyImage(backMultisampled);
    backSamples = samples;
    backUnresolved = false;
    const VkImageUsageFlags target = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    CreateImage(backColor, width, height, 1, ColorFormat(), target | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    CreateImage(backDepth, width, height, 1, depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, NULL, samples);
    const bool multisampled = samples > VK_SAMPLE_COUNT_1_BIT;
    if (multisampled)
        CreateImage(backMultisampled, width, height, 1, ColorFormat(), target, VK_IMAGE_ASPECT_COLOR_BIT, NULL, samples);
    if (!Check(rwvkGpuSetTarget(gpu, backColor.image, backDepth.image, VK_NULL_HANDLE, backMultisampled.image),
               "rwvkGpuSetTarget (back)"))
        return;
    Transition(backDepth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    const float black[4] = {0, 0, 0, 1};
    Image *const images[] = {&backColor, multisampled ? &backMultisampled : NULL};
    for (Image *image : images) {
        if (!image) continue;
        const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkClearColorValue color;
        memcpy(color.float32, black, sizeof(black));
        Transition(*image, VK_IMAGE_LAYOUT_GENERAL);
        vkCmdClearColorImage(Cmd(), image->image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &range);
        Transition(*image, VK_IMAGE_LAYOUT_GENERAL); // The clear, before any use.
    }
    const unsigned long long start = Nanoseconds();
    WarmPrograms();
    if (host.trace) fprintf(stderr, "rwvk: listed pipelines queued in %.1f ms\n", (Nanoseconds() - start) / 1e6);
    if (host.trace)
        fprintf(stderr, "renderer: back buffer %ux%u, %u sample%s%s\n", width, height, unsigned(samples), multisampled ? "s" : "",
                highPrecision ? ", R16G16B16A16 (smooth gradients)" : "");
}

// The sample counts a color format and the depth can both have as the back buffer.
VkSampleCountFlags SampleCounts(VkFormat format)
{
    VkSampleCountFlags counts = properties.limits.framebufferColorSampleCounts &
                                properties.limits.framebufferDepthSampleCounts &
                                properties.limits.framebufferStencilSampleCounts;
    VkImageFormatProperties formatProperties;
    if (vkGetPhysicalDeviceImageFormatProperties(physicalDevice, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                 0, &formatProperties) == VK_SUCCESS)
        counts &= formatProperties.sampleCounts;
    if (vkGetPhysicalDeviceImageFormatProperties(physicalDevice, depthFormat, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
                                                 &formatProperties) == VK_SUCCESS)
        counts &= formatProperties.sampleCounts;
    return counts;
}

// Smooth Gradients: whether the device draws to, blends into, samples (filtered), blits and copies
// R16G16B16A16_UNORM images, as the back buffer and the render targets are with it; else its dither alone
void FindHighPrecision()
{
    VkFormatProperties formatProperties;
    vkGetPhysicalDeviceFormatProperties(physicalDevice, VK_FORMAT_R16G16B16A16_UNORM, &formatProperties);
    const VkFormatFeatureFlags needed =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    highPrecisionSupported = (formatProperties.optimalTilingFeatures & needed) == needed;
    highPrecisionSampleCounts = highPrecisionSupported ? SampleCounts(VK_FORMAT_R16G16B16A16_UNORM) | 1 : 1;
    host.smoothGradients(highPrecisionSupported,
                         "the device has no R16G16B16A16_UNORM targets that blend and filter");
}

bool MakeSwapchain()
{
    vkDeviceWaitIdle(device);
    VkSurfaceCapabilitiesKHR caps;
    if (!Check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, &caps), "surface capabilities"))
        return false;
    int width, height;
    host.windowSize(&width, &height);
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == 0xffffffff)
    {
        extent.width = width;
        extent.height = height;
    }
    if (extent.width == 0 || extent.height == 0)
        return false;  // minimised
    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount && count > caps.maxImageCount)
        count = caps.maxImageCount;
    // Vsync waits for the refresh: FIFO (FIFO_RELAXED when it's there, as GL's adaptive interval), or MAILBOX where
    // it's there and wanted (a frame limit above the refresh, or none: no tearing, and no wait for the refresh).
    // Without vsync, IMMEDIATE, else MAILBOX (the least latency without it), else FIFO_RELAXED (a late frame isn't
    // held for the next refresh), else FIFO (Vulkan's one mode every driver has)
    uint32_t numModes = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &numModes, NULL);
    std::vector<VkPresentModeKHR> modes(numModes);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &numModes, modes.data());
    bool relaxed = false, mailbox = false, immediate = false;
    for (size_t i = 0; i < modes.size(); i++)
    {
        relaxed |= modes[i] == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        mailbox |= modes[i] == VK_PRESENT_MODE_MAILBOX_KHR;
        immediate |= modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR;
    }
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if (swapVsync && swapMailbox && mailbox)
        mode = VK_PRESENT_MODE_MAILBOX_KHR;
    else if (swapVsync && relaxed)
        mode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    else if (!swapVsync && immediate)
        mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
    else if (!swapVsync && mailbox)
        mode = VK_PRESENT_MODE_MAILBOX_KHR;
    else if (!swapVsync && relaxed)
        mode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    if (host.trace)
    {
        static const char *const names[] = {"IMMEDIATE", "MAILBOX", "FIFO", "FIFO_RELAXED"};
        fprintf(stderr, "renderer: present mode %s (the flip: %s; the driver's: %s%s%sFIFO)\n", names[mode],
                swapMailbox ? "vsync, mailbox" : swapVsync ? "vsync" : "no vsync", immediate ? "IMMEDIATE, " : "",
                mailbox ? "MAILBOX, " : "", relaxed ? "FIFO_RELAXED, " : "");
    }
    VkSwapchainCreateInfoKHR info = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = surface;
    info.minImageCount = count;
    info.imageFormat = swapFormat;
    info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    info.imageExtent = extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR))
        info.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    info.presentMode = mode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = swapchain;
    // Frame Pacing below the refresh: a swapchain that waits for the refresh in a queue can take target times
    bool timed = presentTiming && (mode == VK_PRESENT_MODE_FIFO_KHR || mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR);
    // once the window's presents have been seen on screen: Mesa 26.2's X11 swapchain made for target times divides
    // by its display's RandR refresh as it's made, which Xvfb gives as 0 (SIGFPE in
    // x11_update_present_timing_xrandr_estimate), and there no present wait ever comes back
    timed = timed && presentsSeen;
    swapTimed = false;
#if defined(VK_EXT_present_timing)
    if (timed)
        info.flags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
#endif
    if (windowExtension)
        info.pNext = host.swapchainNext();
    // vkframe.h keeps the images, their views and semaphores.
    RwvkDisplay display = {};
    const VkResult result = rwvkGpuDisplay(gpu, &info, &display);
    if (result != VK_SUCCESS)
    {
        swapchain = VK_NULL_HANDLE;
        swapStale = true;
        if (result != VK_ERROR_OUT_OF_DATE_KHR)
            Check(result, "rwvkGpuDisplay");
        return false;
    }
    swapchain = display.chain;
    swapExtent = extent;
    // a new swapchain's presents are waited for again, after waits that didn't come back on the last one
    presentWaitTimeouts = 0;
    swapchainLastId = 0;
    if (presentWait)
        host.presentWait(true);
    // and its timed presents start their count again, in its first time domain (relative times are only durations,
    // but each target names one)
    swapTimed = timed;
    timedStart = 0;
    memset(timedWork, 0, sizeof(timedWork));
    presentTimingDomain = 0;
#if defined(VK_EXT_present_timing)
    if (timed)
    {
        PFN_vkGetSwapchainTimeDomainPropertiesEXT getDomains = (PFN_vkGetSwapchainTimeDomainPropertiesEXT)
            vkGetDeviceProcAddr(device, "vkGetSwapchainTimeDomainPropertiesEXT");
        VkTimeDomainKHR domain;
        VkSwapchainTimeDomainPropertiesEXT domains = {VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT};
        domains.timeDomainCount = 1;
        domains.pTimeDomains = &domain;
        domains.pTimeDomainIds = &presentTimingDomain;
        uint64_t counter;
        if (getDomains)
            getDomains(device, swapchain, &domains, &counter);
    }
#endif
    swapStale = false;
    if (host.trace)
        fprintf(stderr, "renderer: Vulkan swapchain %ux%u, %u images, present mode %d\n", extent.width, extent.height,
                display.count, (int)mode);
    return true;
}

VkPipeline PostPipeline(uint32_t flags)
{
    if (!postPipelines[flags] && !postFailed[flags]) {
        postFailed[flags] = !Check(rwvkGpuPresentPipeline(gpu, pipelineCache.cache, pipelineLayout, swapFormat, flags,
                                                          &postPipelines[flags]), "the swap's pass");
    }
    return postPipelines[flags];
}

// Texels into a table's image.
void WriteTable(Image &image, const void *texels, uint32_t height)
{
    if (!image.image)
        CreateImage(image, 256, height, 1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT);
    const uint32_t bytes = 256 * height * 4;
    const RwvkSlice slice = Allocate(bytes, 4);
    memcpy(slice.mapped, texels, bytes);
    EndRendering();
    Transition(image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy copy = {};
    copy.bufferOffset = slice.offset;
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {256, height, 1};
    vkCmdCopyBufferToImage(Cmd(), slice.buffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    Transition(image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

// The gamma ramp, when it has changed.
void UpdateGammaTable()
{
    unsigned char table[256 * 3], texels[256 * 4];
    bool identity;
    const unsigned version = host.gammaRamp(table, &identity);
    if (version == gammaSeen) return;
    gammaSeen = version;
    for (int i = 0; i < 256; ++i) {
        for (int c = 0; c < 3; ++c) texels[i * 4 + c] = identity ? i : table[i * 3 + c];
        texels[i * 4 + 3] = 255;
    }
    WriteTable(gammaTable, texels, 1);
}

void UpdateSmoothTable()
{
    unsigned char texels[256 * 2 * 4];
    const unsigned version = host.gammaRamp16(texels);
    if (version == smoothSeen) return;
    smoothSeen = version;
    WriteTable(smoothTable, texels, 2);
}

// RGBA8, the first row first.
void ReadBack(Image &image, int32_t x, int32_t y, uint32_t width, uint32_t height, void *pixels)
{
    if (!width || !height) return;
    EndRendering();
    Cmd();
    Check(rwvkReadPixels(gpu, image.image, image.layout, image.format, {image.width, image.height}, {{x, y}, {width, height}},
                         pixels), "rwvkReadPixels");
    InvalidateState();
}

void SubmitAndWait()
{
    if (!recording) return;
    EndRendering();
    Check(rwvkGpuSubmit(gpu, VK_NULL_HANDLE, true), "rwvkGpuSubmit (split)");
    InvalidateState();
}
} // namespace

void Require(bool valid, const char *operation)
{
    if (valid) return;
    fprintf(stderr, "rwvk: rejected resource operation: %s\n", operation);
    abort();
}

RwvkWorld *World()
{
    if (!world) world = rwvkWorldOpen(physicalDevice, device);
    return world;
}

VkCommandBuffer Cmd()
{
    if (!recording) {
        host.waiting("the GPU: a frame's fence");
        Check(rwvkGpuBegin(gpu, frameIndex), "rwvkGpuBegin");
        rwvkWorldFrame(World(), frameIndex);
        host.waiting(NULL);
        recording = true;
        rendering = false;
        ++frameSerial;
        InvalidateState();
    }
    return slots[frameIndex].draw;
}

void BeginRendering()
{
    Cmd();
    if (rendering) return;
    Image *color = &TargetColor();
    bool resolve = false;
    if (!Check(rwvkGpuBeginTarget(gpu, color->image, color->sampled, &resolve), "rwvkGpuBeginTarget")) return;
    if (resolve) {
        color = &backMultisampled;
        backUnresolved = true;
    }
    color->sampled = false;
    color->recorded = frameSerial;
    rendering = color->drawnTo = true;
}

void EndRendering()
{
    if (rendering) vkCmdEndRendering(slots[frameIndex].draw);
    rendering = false;
}

void Transition(Image &image, VkImageLayout layout)
{
    rwvkTransition(Cmd(), image.image, image.aspect, image.layout, layout);
    image.recorded = frameSerial;
    image.layout = layout;
    image.drawnTo = image.sampled = false;
}

RwvkSlice Allocate(VkDeviceSize bytes, VkDeviceSize alignment)
{
    Cmd();
    RwvkSlice slice = {};
    if (!Check(rwvkGpuSlice(gpu, bytes, alignment, &slice), "rwvkGpuSlice")) abort();
    return slice;
}

bool CreateImage(Image &image, uint32_t width, uint32_t height, uint32_t mips, VkFormat format, VkImageUsageFlags usage,
                 VkImageAspectFlags aspect, const VkComponentMapping *swizzle, VkSampleCountFlagBits samples)
{
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = mips;
    info.arrayLayers = 1;
    info.samples = samples;
    info.usage = usage;
    RwvkImage made = {};
    if (!Check(rwvkGpuImage(gpu, &info, aspect, swizzle, &made), "rwvkGpuImage")) return false;
    image = {made.image, made.sampled, format, aspect, VK_IMAGE_LAYOUT_UNDEFINED, width, height, mips, false, false, 0};
    return true;
}

void DestroyImage(Image &image)
{
    if (image.image) rwvkGpuReleaseImage(gpu, image.image);
    image = Image();
}

// Ahead of the frame's commands, unless one of them already uses the image.
void WriteMip(Image &image, VkBuffer buffer, const VkBufferImageCopy &copy)
{
    const bool used = image.recorded == frameSerial;
    if (!Check(rwvkGpuWriteMip(gpu, image.image, buffer, &copy, used, &image.layout, &rendering), "rwvkGpuWriteMip")) return;
    image.drawnTo = image.sampled = false;
    if (image.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) image.recorded = frameSerial;
}

bool CreateStaticBuffer(VkBuffer *out, const void *data, VkDeviceSize bytes, VkBufferUsageFlags usage)
{
    VkCommandBuffer upload = VK_NULL_HANDLE;
    if (!sharedBuffers) {
        Cmd();
        Check(rwvkGpuUploadBegin(gpu), "rwvkGpuUploadBegin");
        upload = slots[frameIndex].upload;
    }
    const VkResult result = rwvkGpuStatic(gpu, World(), data, bytes, usage, upload, out);
    if (result != VK_SUCCESS) fprintf(stderr, "rwvk: rejected static buffer (%d)\n", int(result));
    return result == VK_SUCCESS;
}
void DestroyBuffer(VkBuffer buffer) { rwvkGpuReleaseBuffer(gpu, buffer, false); }

VkFormat ColorFormat() { return highPrecision ? VK_FORMAT_R16G16B16A16_UNORM : VK_FORMAT_R8G8B8A8_UNORM; }
VkSampleCountFlagBits BackSamples() { return backSamples; }
Image &BackBuffer() { return backColor; }

void ResolveBack()
{
    if (!backUnresolved) return;
    backUnresolved = false;
    EndRendering();
    rwvkResolve(Cmd(), backMultisampled.image, backColor.image, {backColor.width, backColor.height});
    backColor.recorded = backMultisampled.recorded = frameSerial;
    backColor.sampled = false;
}

void Readback(const RwvkReadback *r)
{
    if (!currentTarget) {
        EndPicture();
        ResolveBack();
    }
    ReadBack(TargetColor(), r->x, r->y, r->width, r->height, r->pixels);
}

void Present()
{
    if (host.trace && frameNumber % 600 == 0)
        fprintf(stderr, "renderer: %.1f MB in %u textures\n", textureBytes / 1048576.0, textureCount);
    Cmd();
    EndPicture();
    EndRendering();
    ResolveBack();
    // The host's screenshot: the back buffer as the game drew it, or the window's image as it's presented, scaled and
    // through the gamma ramp.
    char windowShot[1024] = "";
    int shotFrame = frameNumber;
    {
        char name[1024];
        if (!host.screenshotName(frameNumber, name, sizeof(name)))
            ;
        else if (host.windowScreenshots)
            snprintf(windowShot, sizeof(windowShot), "%s", name);
        else
        {
            std::vector<unsigned char> pixels((size_t)backColor.width * backColor.height * 4);
            ReadBack(backColor, 0, 0, backColor.width, backColor.height, pixels.data());
            host.writeScreenshot(name, frameNumber, "back buffer", backColor.width, backColor.height, pixels.data());
        }
    }
    WarmDrain(); // So the save has their pipelines too.
    SaveCache(frameNumber);
    frameNumber++;
    UpdateGammaTable();
    // They stay as they are until this swap is done: the game's thread waits for it before the next one's.
    const RwvkSettings now = Settings();
    uint32_t post = (now.fxaa && !now.ps2.enabled ? uint32_t(RWVK_POST_FXAA) : 0) | (smooth ? uint32_t(RWVK_POST_SMOOTH) : 0);
    if (!PostPipeline(post)) post = 0;
    if (post & RWVK_POST_SMOOTH)
        UpdateSmoothTable();

    if (swapVsync != now.vsync || swapMailbox != now.mailbox)
    {
        swapVsync = now.vsync;
        swapMailbox = now.mailbox;
        swapStale = true;
    }
    int windowWidth, windowHeight;
    host.windowSize(&windowWidth, &windowHeight);
    if (swapStale || (unsigned)windowWidth != swapExtent.width || (unsigned)windowHeight != swapExtent.height)
    {
        // what's recorded goes first: the swapchain's made after the device is idle
        SubmitAndWait();
        MakeSwapchain();
    }
    uint32_t imageIndex = 0;
    host.waiting("the swapchain's next image (vkAcquireNextImageKHR)");
    const VkResult acquired = rwvkGpuAcquire(gpu, &imageIndex);
    host.waiting(NULL);
    const bool present = acquired == VK_SUCCESS || acquired == VK_SUBOPTIMAL_KHR;
    if (acquired == VK_SUBOPTIMAL_KHR || acquired == VK_ERROR_OUT_OF_DATE_KHR)
        swapStale = true;
    else if (!present)
        Check(acquired, "rwvkGpuAcquire");

    Cmd();
    RwvkSlice shot = {};
    if (!present)
        Check(rwvkFinishFrame(gpu, NULL, NULL), "rwvkFinishFrame (no image)");
    else
    {
        if (windowShot[0] && rwvkGpuBuffer(gpu, (VkDeviceSize)swapExtent.width * swapExtent.height * 4,
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &shot) != VK_SUCCESS)
            shot = RwvkSlice();
        const RwvkPresent pass = {VK_NULL_HANDLE, VK_NULL_HANDLE, {}, {backColor.width, backColor.height}, backColor.view,
                                  post & RWVK_POST_SMOOTH ? smoothTable.view : gammaTable.view, nearestSampler, linearSampler,
                                  (post & RWVK_POST_FXAA) != 0, postPipelines[post], pipelineLayout, pushDescriptors, shot.buffer};
        Check(rwvkFinishFrame(gpu, World(), &pass), "rwvkFinishFrame");
        InvalidateState();
        // The next frame's first draw waits for this pass's reads of the back buffer.
        backColor.sampled = true;
    }
    recording = false;
    bool seen = false;  // a paced swap's frame was on screen (Frame Pacing, below)
    unsigned long long seenAt = 0;
    unsigned refreshes = 0;  // a timed present's refreshes per frame for the limit, and the refresh (Frame Pacing, below)
    uint64_t refresh = 0;
    uint64_t timedTarget = 0;  // a timed present's target (Frame Pacing, below); 0 untimed
    if (present)
    {
        uint64_t id = ++presentId;
        // Frame Pacing below the refresh (VK_EXT_present_timing): a paced swap whose frame limit is the
        // refresh over a whole number (30 at 60 Hz, 60 at 120) is shown that many refreshes after the frame before
        // (NEAREST: on the refresh nearest that time), so its frames land evenly on the display's own clock rather
        // than the CPU timer's: every 2nd refresh at 30 on 60 Hz, and on 59.94 Hz too (at 29.97 fps). Within 2% is
        // near enough (a display's refresh is a little off 60 Hz, or not quite known: Xwayland's is RandR's). The
        // refresh is the swapchain's (vkGetSwapchainTimingPropertiesEXT). A limit that isn't a whole number of
        // refreshes (25 or 45 at 60 Hz) can't be even on the display; it's paced as before, with the timer keeping
        // the limit, as is a swap with no refresh known or a variable one the driver reports (VRR)
        int limit = now.limit;
        const bool lag = now.lag;
        uint64_t waitId;
        uint64_t workEnd = 0;
#if defined(VK_EXT_present_timing)
        if (now.paced && swapTimed && limit > 0)
        {
            VkSwapchainTimingPropertiesEXT properties = {VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT};
            uint64_t counter;
            if (getSwapchainTiming(device, swapchain, &properties, &counter) == VK_SUCCESS &&
                properties.refreshInterval != UINT64_MAX)
                refresh = properties.refreshDuration;
        }
        if (timedStart)
            workEnd = Nanoseconds();
#endif
        host.waiting("the present (vkQueuePresentKHR)");
        RwvkPacing pacing = {id, swapchainLastId, refresh, presentTimingDomain, 0, limit, presentWait, lag};
#ifdef VK_EXT_present_timing
        pacing.stage = presentTimingStage;
#endif
        RwvkPresentPlan plan = {};
        const VkResult presented = rwvkGpuPresentPaced(gpu, imageIndex, &pacing, &plan);
        waitId = plan.waitId;
        timedTarget = plan.target;
        refreshes = plan.slots;
        host.waiting(NULL);
        if (refreshes && timedStart)
            timedWork[timedWorkIndex++ % 16] = workEnd - timedStart;
        timedStart = 0;
        if (presented == VK_SUBOPTIMAL_KHR || presented == VK_ERROR_OUT_OF_DATE_KHR)
            swapStale = true;
        else
            Check(presented, "vkQueuePresentKHR");
        // Frame Pacing: a paced swap (FIFO or FIFO_RELAXED, the setting on) waits here until this frame is on
        // screen, so the main thread's next frame (after presentShown) starts as it's shown, with no frames
        // queued ahead of the display: PC's own flip waited for the refresh (D3DPRESENT_INTERVAL_ONE) with D3D9's
        // queue of frames ahead of it. A wait gives up after 100 ms; three in a row (a window system that never says)
        // turn the pacing off until the next swapchain. A wait that fails (Mesa's software path on Xvfb answers
        // VK_ERROR_DEVICE_LOST, with the device itself fine) turns it off for good: the device's real faults are
        // still the submits' and presents' to report
        // At lag 1 (for a machine whose frames miss their refresh at lag 0) it waits
        // for this swapchain's present before this one instead, which stays queued while the next frame is drawn; a
        // timed present (above) keeps lag 0, its next frame's start being counted from this one's showing
        if (now.paced && presentWait && (presented == VK_SUCCESS || presented == VK_SUBOPTIMAL_KHR))
        {
            host.waiting("the frame on screen (vkWaitForPresentKHR)");
            VkResult waited = waitForPresent(device, swapchain, waitId, 100000000ull);
            host.waiting(NULL);
            seen = waited == VK_SUCCESS || waited == VK_SUBOPTIMAL_KHR;
            seenAt = Nanoseconds();
            if (waited == VK_SUBOPTIMAL_KHR || waited == VK_ERROR_OUT_OF_DATE_KHR)
                swapStale = true;
            // the first frame seen on screen with a frame limit: the swapchain is made again, for target times
            if (seen && !presentsSeen)
            {
                presentsSeen = true;
                if (presentTiming && limit > 0)
                    swapStale = true;
            }
            if (seen)
                presentWaitTimeouts = 0;
            else if (waited == VK_TIMEOUT && ++presentWaitTimeouts == 3)
            {
                host.presentWait(false);
                fprintf(stderr, "renderer: Vulkan: no present wait came back in 100 ms, three in a row: frame pacing off "
                                "until the next swapchain\n");
            }
            else if (waited != VK_TIMEOUT && waited != VK_ERROR_OUT_OF_DATE_KHR)
            {
                presentWait = false;
                host.presentWait(false);
                fprintf(stderr, "renderer: Vulkan: vkWaitForPresentKHR failed (%s, %d): frame pacing off\n",
                        ResultName(waited), (int)waited);
            }
        }
    }
    // every paced swap answers the main thread's wait, presented or not (a minimised window, a swapchain made again).
    // A timed one's frame on screen lets the next frame start as late as it can and still make its slot (Frame Pacing
    // below the refresh, above): the slot's time, less half a refresh and the slowest of the last 16 frames' work
    bool timedShown = seen && timedTarget != 0;
    if (timedShown)
    {
        unsigned long long work = 0;
        for (unsigned i = 0; i < 16; i++)
            work = std::max(work, timedWork[i]);
        long long start = (long long)(seenAt + refreshes * refresh - refresh / 2 - work);
        long long wait = start - (long long)Nanoseconds();
        if (wait >= 1000000)
        {
            host.waiting("the next frame's slot (Frame Pacing)");
            usleep((useconds_t)(wait / 1000));
            host.waiting(NULL);
        }
        timedStart = Nanoseconds();
    }
    if (present)
        swapchainLastId = presentId;
    if (now.paced)
        host.presentShown(seen, timedShown, seenAt);
    if (shot.buffer)
    {
        // the window's image (its first row the top one, BGRA or RGBA) as the screenshot writer's RGBA, bottom row first
        Check(vkWaitForFences(device, 1, &slots[frameIndex].fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        unsigned width = swapExtent.width, height = swapExtent.height;
        std::vector<unsigned char> pixels((size_t)width * height * 4);
        bool bgra = swapFormat == VK_FORMAT_B8G8R8A8_UNORM || swapFormat == VK_FORMAT_B8G8R8A8_SRGB;
        for (unsigned y = 0; y < height; y++)
        {
            const unsigned char *src = (const unsigned char *)shot.mapped + (size_t)(height - 1 - y) * width * 4;
            unsigned char *dst = pixels.data() + (size_t)y * width * 4;
            for (unsigned x = 0; x < width; x++, src += 4, dst += 4)
            {
                dst[0] = src[bgra ? 2 : 0];
                dst[1] = src[1];
                dst[2] = src[bgra ? 0 : 2];
                dst[3] = 255;
            }
        }
        host.writeScreenshot(windowShot, shotFrame, "window", width, height, pixels.data());
        rwvkGpuReleaseBuffer(gpu, shot.buffer, true);
    }
    frameIndex = (frameIndex + 1) % FRAMES;
    // A new video mode, antialiasing or Smooth Gradients, from the next frame on.
    TakeSmoothGradients();
    MakeBackBuffer();
}

namespace {
// The host's missing (tests): a comma-separated list of what the devices are taken not to have, to
// try the start on a driver that lacks it: device extension names (VK_KHR_push_descriptor ...), "dynamicRendering",
// "textureCompressionBC", "vulkan1.3" (the device's version taken as 1.2), "present" (no queue presents to the window), "devices" (none listed)
bool Masked(const char *name)
{
    const char *mask = host.missing;
    size_t length = strlen(name);
    while (mask && *mask)
    {
        const char *end = strchr(mask, ',');
        size_t size = end ? (size_t)(end - mask) : strlen(mask);
        if (size == length && strncmp(mask, name, length) == 0)
            return true;
        mask = end ? end + 1 : NULL;
    }
    return false;
}

bool HasDeviceExtension(VkPhysicalDevice candidate, const char *name)
{
    if (Masked(name))
        return false;
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(candidate, NULL, &count, NULL) != VK_SUCCESS)
        return false;
    std::vector<VkExtensionProperties> extensions(count);
    if (count && vkEnumerateDeviceExtensionProperties(candidate, NULL, &count, extensions.data()) < 0)
        return false;
    for (uint32_t i = 0; i < count; i++)
    {
        if (strcmp(extensions[i].extensionName, name) == 0)
            return true;
    }
    return false;
}

// what this build's architecture is called in the messages
const char *BuildBits() { return sizeof(void *) == 4 ? "32-bit" : "64-bit"; }

#define U(x) (unsigned long long)(x)
void PrintStats(const RwvkLifetimeStats &life, const RwvkStreamStats &s)
{
    static const char *const names[RWVK_OWNER_COUNT] = {"texture", "target"};
    for (unsigned i = 0; i < RWVK_OWNER_COUNT; ++i)
        fprintf(stderr, "rwvk: lifetime %s adopted=%llu released=%llu retired=%llu pending=%llu\n", names[i],
                U(life.kind[i].adopted), U(life.kind[i].released), U(life.kind[i].retired), U(life.kind[i].pending));
    fprintf(stderr, "rwvk: stream released queued=%llu resets=%llu peak=%u screens=%llu textures=%llu states=%llu views=%llu "
                    "clears=%llu copies=%llu readbacks=%llu swaps=%llu\n",
            U(s.queued), U(s.resets), s.peak, U(s.screens), U(s.textures), U(s.states), U(s.views), U(s.clears), U(s.copies),
            U(s.readbacks), U(s.swaps));
    fprintf(stderr, "rwvk: meshes released draws=%llu bytes=%llu rows=%llu palettes=%llu prepares=%llu geometries=%llu "
                    "releases=%llu uploadBytes=%llu\n",
            U(s.meshes), U(s.meshBytes), U(s.meshRows), U(s.palettes), U(s.prepares), U(s.geometries), U(s.geometryReleases),
            U(s.geometryBytes));
    fprintf(stderr, "rwvk: resources released textureCreates=%llu textureReleases=%llu samplers=%llu mips=%llu "
                    "borrowedMips=%llu mipBytes=%llu targetCreates=%llu targetReleases=%llu targetBinds=%llu\n",
            U(s.textureCreates), U(s.textureReleases), U(s.samplers), U(s.mips), U(s.borrowedMips), U(s.mipBytes),
            U(s.targetCreates), U(s.targetReleases), U(s.targetBinds));
}

void PrintStats(const RwvkWorldStats &w, const RwvkGpuStats &g)
{
    fprintf(stderr, "rwvk: world released modules=%u programs=%u pipelines=%u duplicates=%u draws=%llu indexed=%llu "
                    "descriptors=%llu buffers=%llu staged=%llu bytes=%llu\n",
            w.modules, w.programs, w.pipelines, w.duplicates, U(w.draws), U(w.indexed), U(w.descriptors),
            U(w.vertexBuffers + w.indexBuffers), U(w.staged), U(w.uploadBytes));
    fprintf(stderr, "rwvk: gpu released buffers=%llu freedBuffers=%llu images=%llu freedImages=%llu samplers=%llu slices=%llu "
                    "submits=%llu waits=%llu uploads=%llu posts=%llu passes=%llu swapchains=%llu presents=%llu\n",
            U(g.buffers), U(g.freedBuffers), U(g.images), U(g.freedImages), U(g.samplers), U(g.slices), U(g.submits),
            U(g.waits), U(g.uploads), U(g.posts), U(g.passes), U(g.swapchains), U(g.presents));
}
#undef U

// Whatever was made, from the last to the first. The queue's thread has ended.
void Close()
{
    if (device) {
        WarmStop(); // Before the cache is saved: the thread's pipelines are in it too.
        vkDeviceWaitIdle(device);
        CloseDraws();
        CloseCache();
        if (stream) {
            RwvkLifetimeStats life = {};
            Require(rwvkStreamRetire(stream, &life), "retire stream resources");
            RwvkStreamStats s = {};
            rwvkStreamClose(stream, &s);
            stream = NULL;
            if (host.trace) PrintStats(life, s);
        }
        RwvkWorldStats w = {};
        RwvkGpuStats g = {};
        if (world) rwvkWorldClose(world, &w);
        if (gpu) rwvkGpuClose(gpu, &g);
        world = NULL;
        gpu = NULL;
        if (host.trace) PrintStats(w, g);
        vkDestroyDevice(device, NULL);
    }
    if (surface) vkDestroySurfaceKHR(instance, surface, NULL);
    if (instance) vkDestroyInstance(instance, NULL);
    if (host.trace && device) fprintf(stderr, "rwvk: device and instance released\n");
    device = VK_NULL_HANDLE;
    surface = VK_NULL_HANDLE;
    swapchain = VK_NULL_HANDLE;
    instance = VK_NULL_HANDLE;
    physicalDevice = VK_NULL_HANDLE;
}

// Open's failure: what was made is destroyed and the reason kept
bool Fail(const char *format, ...) __attribute__((format(printf, 1, 2)));
bool Fail(const char *format, ...)
{
    char reason[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(reason, sizeof(reason), format, args);
    va_end(args);
    fprintf(stderr, "renderer: Vulkan can't start: %s\n", reason);
    Close();
    opening = false;
    host.failed(reason);
    return false;
}

// the device, the window's surface and swapchain, the frames, the back buffer and the swap's pass. Every step is
// checked: a failure says why and returns false, which the game reports
} // namespace

bool Open()
{
    opening = true;
    openFailure[0] = 0;
    uint32_t loaderVersion = VK_API_VERSION_1_0;
    vkEnumerateInstanceVersion(&loaderVersion);
    if (loaderVersion < VK_API_VERSION_1_3)
        return Fail("the Vulkan loader (libvulkan) is %u.%u.%u; 1.3 is needed", VK_API_VERSION_MAJOR(loaderVersion),
                    VK_API_VERSION_MINOR(loaderVersion), VK_API_VERSION_PATCH(loaderVersion));
    unsigned numExtensions = 0;
    if (!host.instanceExtensions(&numExtensions, NULL))
        return Fail("the window has no Vulkan surface extensions (the window system's Vulkan support is missing)");
    std::vector<const char *> extensions(numExtensions);
    host.instanceExtensions(&numExtensions, extensions.data());
    // Frame Pacing below the refresh: VK_KHR_get_surface_capabilities2, where the loader has it, to ask the
    // window's surface whether it takes VK_EXT_present_timing's target times
    {
        uint32_t count = 0;
        vkEnumerateInstanceExtensionProperties(NULL, &count, NULL);
        std::vector<VkExtensionProperties> available(count);
        if (count)
            vkEnumerateInstanceExtensionProperties(NULL, &count, available.data());
        bool listed = false, offered = false;  // the window's list has it already; the loader has it
        for (size_t i = 0; i < extensions.size(); i++)
            listed |= strcmp(extensions[i], VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME) == 0;
        for (uint32_t i = 0; i < count; i++)
            offered |= strcmp(available[i].extensionName, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME) == 0;
        if (offered && !listed)
            extensions.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
        surfaceCapabilities2 = offered || listed;
    }
    VkApplicationInfo application = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.pApplicationName = host.application;
    application.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instanceInfo = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &application;
    instanceInfo.enabledExtensionCount = (uint32_t)extensions.size();
    instanceInfo.ppEnabledExtensionNames = extensions.data();
    VkResult result = vkCreateInstance(&instanceInfo, NULL, &instance);
    if (result != VK_SUCCESS)
    {
        instance = VK_NULL_HANDLE;
        if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
            return Fail("no Vulkan driver for this %s build (VK_ERROR_INCOMPATIBLE_DRIVER: the loader found no ICD it "
                        "could load, or none of Vulkan 1.3)",
                        BuildBits());
        if (result == VK_ERROR_EXTENSION_NOT_PRESENT)
        {
            std::string names;
            for (unsigned i = 0; i < numExtensions; i++)
                names += std::string(i ? ", " : "") + extensions[i];
            return Fail("the Vulkan drivers lack the window's surface extensions (%s: VK_ERROR_EXTENSION_NOT_PRESENT)",
                        names.c_str());
        }
        return Fail("vkCreateInstance failed (%s, %d)", ResultName(result), (int)result);
    }
    if (!host.createSurface(instance, &surface))
    {
        surface = VK_NULL_HANDLE;
        return Fail("no Vulkan surface on the window (the window system and the driver don't "
                    "match)");
    }

    // the first device with Vulkan 1.3, a queue that draws and presents, VK_KHR_swapchain and
    // dynamic rendering (1.3's extended dynamic state needs nothing more); the host picks another by
    // its number. Why each other one isn't taken, for the message
    uint32_t numDevices = 0;
    result = vkEnumeratePhysicalDevices(instance, &numDevices, NULL);
    if (result != VK_SUCCESS && result != VK_INCOMPLETE)
        return Fail("vkEnumeratePhysicalDevices failed (%s, %d)", ResultName(result), (int)result);
    if (Masked("devices"))
        numDevices = 0;
    std::vector<VkPhysicalDevice> devices(numDevices);
    if (numDevices)
    {
        result = vkEnumeratePhysicalDevices(instance, &numDevices, devices.data());
        if (result != VK_SUCCESS && result != VK_INCOMPLETE)
            return Fail("vkEnumeratePhysicalDevices failed (%s, %d)", ResultName(result), (int)result);
    }
    if (!numDevices)
        return Fail("the Vulkan loader lists no device (no driver of this %s build's architecture for the GPU)",
                    BuildBits());
    std::string rejected;
    for (uint32_t i = 0; i < numDevices && !physicalDevice; i++)
    {
        if (host.device >= 0 && (uint32_t)host.device != i)
            continue;
        VkPhysicalDeviceProperties deviceProperties;
        vkGetPhysicalDeviceProperties(devices[i], &deviceProperties);
        uint32_t apiVersion = Masked("vulkan1.3") ? VK_API_VERSION_1_2 : deviceProperties.apiVersion;
        char why[256] = "";
        if (apiVersion < VK_API_VERSION_1_3)
            snprintf(why, sizeof(why), "Vulkan %u.%u, 1.3 needed", VK_API_VERSION_MAJOR(apiVersion),
                     VK_API_VERSION_MINOR(apiVersion));
        else if (!HasDeviceExtension(devices[i], VK_KHR_SWAPCHAIN_EXTENSION_NAME))
            snprintf(why, sizeof(why), "no %s", VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        else
        {
            VkPhysicalDeviceVulkan13Features supported13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
            VkPhysicalDeviceFeatures2 supported = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            supported.pNext = &supported13;
            vkGetPhysicalDeviceFeatures2(devices[i], &supported);
            if (!supported13.dynamicRendering || Masked("dynamicRendering"))
                snprintf(why, sizeof(why), "no dynamic rendering");
        }
        if (!why[0])
        {
            uint32_t numFamilies = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &numFamilies, NULL);
            std::vector<VkQueueFamilyProperties> families(numFamilies);
            vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &numFamilies, families.data());
            for (uint32_t f = 0; f < numFamilies && !physicalDevice; f++)
            {
                VkBool32 presents = VK_FALSE;
                if (vkGetPhysicalDeviceSurfaceSupportKHR(devices[i], f, surface, &presents) != VK_SUCCESS ||
                    Masked("present"))
                    presents = VK_FALSE;
                if ((families[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) && presents)
                {
                    physicalDevice = devices[i];
                    queueFamily = f;
                    properties = deviceProperties;
                }
            }
            if (!physicalDevice)
                snprintf(why, sizeof(why), "no queue that draws and presents to the window");
        }
        if (why[0])
        {
            char line[512];
            snprintf(line, sizeof(line), "%s%s: %s", rejected.empty() ? "" : "; ", deviceProperties.deviceName, why);
            rejected += line;
        }
    }
    if (!physicalDevice)
        return Fail("no usable Vulkan device (%s)",
                    rejected.empty() ? "none has the number that was asked for" : rejected.c_str());
    vkGetPhysicalDeviceFeatures(physicalDevice, &features);
    if (Masked("textureCompressionBC")) features.textureCompressionBC = VK_FALSE;
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkPhysicalDeviceFeatures enabled = {};
    enabled.samplerAnisotropy = features.samplerAnisotropy;
    enabled.textureCompressionBC = features.textureCompressionBC;
    enabled.textureCompressionASTC_LDR = features.textureCompressionASTC_LDR;
    VkPhysicalDeviceVulkan13Features features13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.dynamicRendering = VK_TRUE;
    // the Windows exe's precompiled SPIR-V (tools/vkspirv.py, glslc --target-env=vulkan1.3) turns GLSL's discard into
    // OpDemoteToHelperInvocation, which needs this feature on; every Vulkan 1.3 device has it
    features13.shaderDemoteToHelperInvocation = VK_TRUE;
    const char *deviceExtensions[8] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    unsigned numDeviceExtensions = 1;
    // Arm's driver has no push descriptors, or slow ones: descriptor sets there, one a texture (vkworld.h).
    const uint32_t armVendor = 0x13b5;
    const bool push = properties.vendorID != armVendor && HasDeviceExtension(physicalDevice, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (push)
        deviceExtensions[numDeviceExtensions++] = VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;
    if (host.trace)
        fprintf(stderr, "renderer: Vulkan descriptors %s\n", push ? "pushed" : "in sets");
    // the window's own, when the device has it (the Windows exe's VK_EXT_full_screen_exclusive)
    const char *windowExtensionName = host.deviceExtension();
    windowExtension = windowExtensionName && HasDeviceExtension(physicalDevice, windowExtensionName);
    if (windowExtension)
        deviceExtensions[numDeviceExtensions++] = windowExtensionName;
    if (host.trace && windowExtensionName)
        fprintf(stderr, "renderer: Vulkan %s %s\n", windowExtensionName, windowExtension ? "enabled" : "not there");
    // Frame Pacing: VK_KHR_present_id and VK_KHR_present_wait, when the device has both with their features
    // (RADV, NVIDIA's and others; not lavapipe), for each present's wait until it's on screen. Without them the
    // setting does nothing and presents are as before
    VkPhysicalDevicePresentIdFeaturesKHR presentIdFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    VkPhysicalDevicePresentWaitFeaturesKHR presentWaitFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR};
    presentWait = false;
    if (HasDeviceExtension(physicalDevice, VK_KHR_PRESENT_ID_EXTENSION_NAME) &&
        HasDeviceExtension(physicalDevice, VK_KHR_PRESENT_WAIT_EXTENSION_NAME))
    {
        presentWaitFeatures.pNext = &presentIdFeatures;
        VkPhysicalDeviceFeatures2 supported = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        supported.pNext = &presentWaitFeatures;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &supported);
        presentWait = presentIdFeatures.presentId && presentWaitFeatures.presentWait;
    }
    if (presentWait)
    {
        deviceExtensions[numDeviceExtensions++] = VK_KHR_PRESENT_ID_EXTENSION_NAME;
        deviceExtensions[numDeviceExtensions++] = VK_KHR_PRESENT_WAIT_EXTENSION_NAME;
        presentIdFeatures.pNext = &features13;
    }
    if (host.trace)
        fprintf(stderr, "renderer: Vulkan VK_KHR_present_wait (frame pacing) %s\n", presentWait ? "enabled" : "not there");
    // Frame Pacing below the refresh: VK_EXT_present_timing (with the extensions it needs), with present_wait,
    // where the device has it with relative target times and the window's surface takes them, for presents scheduled
    // on the refresh. Its stage is the latest the surface reports (Xwayland's: the request taken off the queue)
    presentTiming = false;
#if defined(VK_EXT_present_timing)
    VkPhysicalDevicePresentTimingFeaturesEXT presentTimingFeatures = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
    if (presentWait && surfaceCapabilities2 &&
        HasDeviceExtension(physicalDevice, VK_EXT_PRESENT_TIMING_EXTENSION_NAME) &&
        HasDeviceExtension(physicalDevice, VK_KHR_PRESENT_ID_2_EXTENSION_NAME) &&
        HasDeviceExtension(physicalDevice, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME))
    {
        VkPhysicalDeviceFeatures2 supported = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        supported.pNext = &presentTimingFeatures;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &supported);
        VkPresentTimingSurfaceCapabilitiesEXT surfaceTiming = {
            VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT};
        VkSurfaceCapabilities2KHR capabilities = {VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
        capabilities.pNext = &surfaceTiming;
        VkPhysicalDeviceSurfaceInfo2KHR surfaceInfo = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
        surfaceInfo.surface = surface;
        if (vkGetPhysicalDeviceSurfaceCapabilities2KHR(physicalDevice, &surfaceInfo, &capabilities) != VK_SUCCESS)
            surfaceTiming.presentTimingSupported = VK_FALSE;
        presentTiming = presentTimingFeatures.presentTiming && presentTimingFeatures.presentAtRelativeTime &&
                        surfaceTiming.presentTimingSupported && surfaceTiming.presentAtRelativeTimeSupported;
        presentTimingStage = 0;
        for (VkPresentStageFlagsEXT stage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
             stage && !presentTimingStage; stage >>= 1)
            presentTimingStage = surfaceTiming.presentStageQueries & stage;
    }
    if (presentTiming)
    {
        deviceExtensions[numDeviceExtensions++] = VK_EXT_PRESENT_TIMING_EXTENSION_NAME;
        deviceExtensions[numDeviceExtensions++] = VK_KHR_PRESENT_ID_2_EXTENSION_NAME;
        deviceExtensions[numDeviceExtensions++] = VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
        presentTimingFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
        presentTimingFeatures.presentTiming = VK_TRUE;
        presentTimingFeatures.presentAtRelativeTime = VK_TRUE;
        presentTimingFeatures.pNext = &features13;
        presentIdFeatures.pNext = &presentTimingFeatures;
    }
#endif
    if (host.trace && presentWait)
        fprintf(stderr, "renderer: Vulkan VK_EXT_present_timing (frame pacing below the refresh) %s\n",
                presentTiming ? "enabled" : "not there");
    VkDeviceCreateInfo deviceInfo = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = presentWait ? (void *)&presentWaitFeatures : (void *)&features13;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = numDeviceExtensions;
    deviceInfo.ppEnabledExtensionNames = deviceExtensions;
    deviceInfo.pEnabledFeatures = &enabled;
    result = vkCreateDevice(physicalDevice, &deviceInfo, NULL, &device);
    if (result != VK_SUCCESS)
    {
        device = VK_NULL_HANDLE;
        return Fail("the Vulkan device (%s) doesn't open with dynamic rendering (%s, %d)",
                    properties.deviceName, ResultName(result), (int)result);
    }
    vkGetDeviceQueue(device, queueFamily, 0, &queue);
    OpenCache();
    // Where the device's memory is the host's (an integrated GPU, lavapipe) static buffers are written in place.
    sharedBuffers = false;
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        VkPhysicalDeviceMemoryProperties memory;
        vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memory);
        const VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            sharedBuffers |= (memory.memoryTypes[i].propertyFlags & wanted) == wanted;
    }
    if (host.staging >= 0)
        sharedBuffers = host.staging == 0;
    pushDescriptors = push ? (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(device, "vkCmdPushDescriptorSetKHR") : NULL;
    if (presentWait)
        waitForPresent = (PFN_vkWaitForPresentKHR)vkGetDeviceProcAddr(device, "vkWaitForPresentKHR");
    presentWait = presentWait && waitForPresent;
    host.presentWait(presentWait);
#if defined(VK_EXT_present_timing)
    if (presentTiming)
        getSwapchainTiming =
            (PFN_vkGetSwapchainTimingPropertiesEXT)vkGetDeviceProcAddr(device, "vkGetSwapchainTimingPropertiesEXT");
    presentTiming = presentTiming && presentWait && getSwapchainTiming;
#endif
    fprintf(stderr, "renderer: Vulkan %u.%u.%u, %s\n", VK_API_VERSION_MAJOR(properties.apiVersion),
            VK_API_VERSION_MINOR(properties.apiVersion), VK_API_VERSION_PATCH(properties.apiVersion),
            properties.deviceName);
    {
        // what it runs on, for the start-up diagnostics line: the device, its driver (Vulkan 1.2's driver properties)
        VkPhysicalDeviceDriverProperties driver = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 properties2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties2.pNext = &driver;
        vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
        const char *types[] = {"other", "integrated GPU", "discrete GPU", "virtual GPU", "CPU (software)"};
        char text[1024];
        snprintf(text, sizeof(text), "Vulkan %u.%u.%u, %s (%s), driver %s %s, loader %u.%u.%u",
                 VK_API_VERSION_MAJOR(properties.apiVersion),
                 VK_API_VERSION_MINOR(properties.apiVersion),
                 VK_API_VERSION_PATCH(properties.apiVersion), properties.deviceName,
                 properties.deviceType <= VK_PHYSICAL_DEVICE_TYPE_CPU ? types[properties.deviceType]
                                                                      : "?",
                 driver.driverName[0] ? driver.driverName : "?", driver.driverInfo,
                 VK_API_VERSION_MAJOR(loaderVersion), VK_API_VERSION_MINOR(loaderVersion),
                 VK_API_VERSION_PATCH(loaderVersion));
        host.description(text);
        if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
            fprintf(stderr, "renderer: Vulkan renders in software (%s): no GPU driver for this %s build was found, so "
                    "the game will be slow%s\n", properties.deviceName, BuildBits(), host.softwareHelp);
    }
    if (host.trace)
        fprintf(stderr, "renderer: Vulkan static buffers %s\n",
                sharedBuffers ? "written in place" : "device-local, copied by the upload commands");

    // PC's D3D9 device has a D24S8 depth buffer
    VkFormatProperties formatProperties;
    vkGetPhysicalDeviceFormatProperties(physicalDevice, VK_FORMAT_D24_UNORM_S8_UINT, &formatProperties);
    depthFormat = formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
                      ? VK_FORMAT_D24_UNORM_S8_UINT
                      : VK_FORMAT_D32_SFLOAT_S8_UINT;

    // the surface's format: 8-bit BGRA or RGBA, not sRGB (D3D9's back buffer has no sRGB conversion)
    uint32_t numFormats = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &numFormats, NULL);
    std::vector<VkSurfaceFormatKHR> formats(numFormats);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &numFormats, formats.data());
    swapFormat = numFormats ? formats[0].format : VK_FORMAT_B8G8R8A8_UNORM;
    for (uint32_t i = 0; i < numFormats; i++)
    {
        if (formats[i].format == VK_FORMAT_B8G8R8A8_UNORM || formats[i].format == VK_FORMAT_R8G8B8A8_UNORM)
        {
            swapFormat = formats[i].format;
            break;
        }
    }

    VkDescriptorSetLayout set;
    if (!Check(rwvkGpuOpen(instance, physicalDevice, device, queue, queueFamily, FRAMES, slots, &gpu), "rwvkGpuOpen") ||
        !Check(rwvkGpuLayout(gpu, &set, &pipelineLayout, pushDescriptors != NULL), "rwvkGpuLayout"))
        return Fail("%s", openFailure);
    if (!pushDescriptors)
        rwvkWorldSets(World(), set, FRAMES);
    nearestSampler = MakeSampler(VK_FILTER_NEAREST);
    linearSampler = MakeSampler(VK_FILTER_LINEAR);
    if (openFailure[0])
        return Fail("%s", openFailure);
    swapVsync = Settings().vsync;
    swapMailbox = Settings().mailbox;
    // (none yet if the surface has no size: the first present makes it)
    MakeSwapchain();
    if (openFailure[0] || !PostPipeline(0))
        return Fail("%s", openFailure);
    host.sampleCounts((unsigned)SampleCounts(VK_FORMAT_R8G8B8A8_UNORM) & 0x7f);
    FindHighPrecision();
    TakeSmoothGradients();
    MakeBackBuffer();
    OpenTextures();
    SubmitAndWait();
    if (openFailure[0])
        return Fail("%s", openFailure);
    opening = false;
    // From here on the render thread has the device.
    if (!OpenQueue())
        return Fail("no memory for the render thread's stream");
    return true;
}

} } // namespace rwvk::hosted

bool rwvkRendererOpen(const RwvkHost *given)
{
    if (rwvkRendererIsOpen()) return true;
    rwvk::hosted::host = *given;
    return rwvk::hosted::Open();
}

// X11's driver still uses its connection while it releases a swapchain, so this comes before the window's end.
void rwvkRendererRelease()
{
    if (rwvk::hosted::instance) rwvk::hosted::Close();
}

int rwvkRendererAniso()
{
    if (!rwvk::hosted::device || !rwvk::hosted::features.samplerAnisotropy) return 1;
    const float limit = rwvk::hosted::properties.limits.maxSamplerAnisotropy;
    return limit >= 4 ? 4 : limit >= 2 ? 2 : 1;
}
