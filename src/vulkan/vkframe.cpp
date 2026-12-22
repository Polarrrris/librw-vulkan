#include "vkframe.h"
#include "vkpass.h"
#include <cstring>
#include <cmath>
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-extension"
#endif
#include "vk_mem_alloc.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#include <algorithm>
#include <map>
#include <new>
#include <utility>
#include <vector>

namespace {
struct ImageRef { VkImage handle; uint64_t id; };
struct Image {
    RwvkImage handles;
    VmaAllocation memory;
    VkExtent2D extent;
    VkFormat format;
    VkImageUsageFlags usage;
    VkImageAspectFlags aspect;
    VkSampleCountFlagBits samples;
    uint32_t levels, written;
    uint64_t id, batch;
    ImageRef depth, multisample;
    bool target, retired;
};
struct Chunk {
    RwvkSlice storage;
    VkDeviceSize capacity;
};
struct Display {
    VkSwapchainKHR chain = VK_NULL_HANDLE;
    VkExtent2D extent = {};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkSemaphore> ready;
    uint32_t acquired = UINT32_MAX;
    bool submitted = false;

    void clear(VkDevice device) {
        for (auto v : views) vkDestroyImageView(device, v, nullptr);
        for (auto s : ready) vkDestroySemaphore(device, s, nullptr);
        if (chain) vkDestroySwapchainKHR(device, chain, nullptr);
        chain = VK_NULL_HANDLE;
        images.clear();
        views.clear();
        ready.clear();
    }
};
struct Frame {
    RwvkSlot handles = {};
    std::vector<Chunk> chunks;
    std::vector<VkImageMemoryBarrier> transitions;
    std::vector<VkBuffer> deadBuffers;
    std::vector<VkImage> deadImages;
    size_t chunk = 0;
    VkDeviceSize used = 0;
    bool submitted = false, uploading = false;
};
VkResult start(VkCommandBuffer cmd)
{
    VkResult r = vkResetCommandBuffer(cmd, 0);
    if (r != VK_SUCCESS) return r;
    VkCommandBufferBeginInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(cmd, &info);
}
}

struct RwvkGpu {
    VkDevice device;
    VkQueue queue;
    VkCommandPool pool;
    VkDescriptorSetLayout setLayout;
    VkPipelineLayout layout;
    Display display;
    VmaAllocator allocator;
    RwvkGpuStats stats;
    std::vector<Frame> slots;
    std::map<VkBuffer, VmaAllocation> buffers;
    std::map<VkImage, Image> images;
    std::map<uint64_t, VkSampler> samplers;
    std::vector<VkPipeline> passes;
    // Remains the last submitted slot between frames, not the next free slot.
    Frame *active;
    VkDeviceSize uniformAlignment;
    uint32_t uniformLimit, frame;
    uint64_t uploadBatch;
    bool recording;

    const Image *live(VkImage handle) const {
        auto it = images.find(handle);
        return it == images.end() || it->second.retired ? nullptr : &it->second;
    }
    const Image *resolve(ImageRef ref) const {
        const Image *i = ref.handle ? live(ref.handle) : nullptr;
        return i && i->id == ref.id ? i : nullptr;
    }

    void destroy(VkBuffer b) {
        auto it = buffers.find(b);
        if (it == buffers.end()) return;
        vmaDestroyBuffer(allocator, b, it->second);
        buffers.erase(it);
        ++stats.freedBuffers;
    }
    void destroy(VkImage i) {
        auto it = images.find(i);
        if (it == images.end()) return;
        auto &image = it->second;
        if (image.handles.attachment) vkDestroyImageView(device, image.handles.attachment, nullptr);
        vkDestroyImageView(device, image.handles.sampled, nullptr);
        vmaDestroyImage(allocator, i, image.memory);
        images.erase(it);
        ++stats.freedImages;
    }
    VkResult complete(Frame &f) {
        if (f.submitted) {
            VkResult r = vkWaitForFences(device, 1, &f.handles.fence, VK_TRUE, UINT64_MAX);
            if (r != VK_SUCCESS) return r;
            r = vkResetFences(device, 1, &f.handles.fence);
            if (r != VK_SUCCESS) return r;
            f.submitted = false;
            ++stats.waits;
        }
        for (auto b : f.deadBuffers) destroy(b);
        for (auto i : f.deadImages) destroy(i);
        f.deadBuffers.clear();
        f.deadImages.clear();
        return VK_SUCCESS;
    }
};

VkDevice rwvkGpuDevice(const RwvkGpu *g) { return g ? g->device : VK_NULL_HANDLE; }

void rwvkGpuCounters(const RwvkGpu *g, RwvkGpuStats *stats)
{
    if (g && stats) *stats = g->stats;
}

void rwvkGpuClose(RwvkGpu *g, RwvkGpuStats *stats)
{
    if (!g) return;
    if (g->pool) vkDestroyCommandPool(g->device, g->pool, nullptr);
    for (auto &f : g->slots) {
        if (f.handles.fence) vkDestroyFence(g->device, f.handles.fence, nullptr);
        if (f.handles.acquire) vkDestroySemaphore(g->device, f.handles.acquire, nullptr);
    }
    for (auto p : g->passes) vkDestroyPipeline(g->device, p, nullptr);
    if (g->layout) vkDestroyPipelineLayout(g->device, g->layout, nullptr);
    if (g->setLayout) vkDestroyDescriptorSetLayout(g->device, g->setLayout, nullptr);
    g->display.clear(g->device);
    for (auto &s : g->samplers) vkDestroySampler(g->device, s.second, nullptr);
    while (!g->images.empty()) g->destroy(g->images.begin()->first);
    while (!g->buffers.empty()) g->destroy(g->buffers.begin()->first);
    if (g->allocator) vmaDestroyAllocator(g->allocator);
    if (stats) *stats = g->stats;
    delete g;
}

VkResult rwvkGpuOpen(VkInstance instance, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
                     uint32_t family, uint32_t count, RwvkSlot *slots, RwvkGpu **out)
{
    if (!out) return VK_ERROR_INITIALIZATION_FAILED;
    *out = nullptr;
    if (!instance || !physical || !device || !queue || !count || count > 16 || !slots)
        return VK_ERROR_INITIALIZATION_FAILED;
    auto *g = new(std::nothrow) RwvkGpu();
    if (!g) return VK_ERROR_OUT_OF_HOST_MEMORY;
    g->device = device;
    g->queue = queue;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(physical, &properties);
    g->uniformAlignment = properties.limits.minUniformBufferOffsetAlignment;
    g->uniformLimit = properties.limits.maxUniformBufferRange;
    VmaAllocatorCreateInfo ai = {};
    ai.instance = instance;
    ai.physicalDevice = physical;
    ai.device = device;
    ai.vulkanApiVersion = VK_API_VERSION_1_3;
    VmaAllocator allocator;
    VkResult r = vmaCreateAllocator(&ai, &allocator);
    if (r == VK_SUCCESS) g->allocator = allocator;
    VkCommandPoolCreateInfo pi = {};
    pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pi.queueFamilyIndex = family;
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (r == VK_SUCCESS) {
        VkCommandPool pool;
        r = vkCreateCommandPool(device, &pi, nullptr, &pool);
        if (r == VK_SUCCESS) g->pool = pool;
    }
    g->slots.resize(count);
    for (auto &f : g->slots) {
        if (r != VK_SUCCESS) break;
        VkCommandBufferAllocateInfo ci = {};
        ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ci.commandPool = g->pool;
        ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ci.commandBufferCount = 2;
        VkCommandBuffer commands[2];
        r = vkAllocateCommandBuffers(device, &ci, commands);
        if (r != VK_SUCCESS) break;
        f.handles.draw = commands[0];
        f.handles.upload = commands[1];
        VkFenceCreateInfo fi = {};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkSemaphoreCreateInfo si = {};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkFence fence;
        r = vkCreateFence(device, &fi, nullptr, &fence);
        if (r != VK_SUCCESS) break;
        f.handles.fence = fence;
        VkSemaphore semaphore;
        r = vkCreateSemaphore(device, &si, nullptr, &semaphore);
        if (r == VK_SUCCESS) f.handles.acquire = semaphore;
    }
    if (r != VK_SUCCESS) {
        rwvkGpuClose(g, nullptr);
        return r;
    }
    for (uint32_t i = 0; i < count; ++i) slots[i] = g->slots[i].handles;
    *out = g;
    return VK_SUCCESS;
}

VkResult rwvkGpuLayout(RwvkGpu *g, VkDescriptorSetLayout *set, VkPipelineLayout *layout, bool push)
{
    if (!g || !set || !layout || g->layout) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorSetLayoutBinding bindings[4] = {};
    for (unsigned i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                   : push ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    si.flags = push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0;
    si.bindingCount = 4;
    si.pBindings = bindings;
    VkDescriptorSetLayout s;
    VkResult r = vkCreateDescriptorSetLayout(g->device, &si, nullptr, &s);
    if (r != VK_SUCCESS) return r;
    VkPipelineLayoutCreateInfo li = {};
    li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    li.setLayoutCount = 1;
    li.pSetLayouts = &s;
    VkPipelineLayout l;
    r = vkCreatePipelineLayout(g->device, &li, nullptr, &l);
    if (r != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(g->device, s, nullptr);
        return r;
    }
    *set = g->setLayout = s;
    *layout = g->layout = l;
    return VK_SUCCESS;
}

VkResult rwvkGpuDisplay(RwvkGpu *g, const VkSwapchainCreateInfoKHR *info, RwvkDisplay *out)
{
    if (!g || !info || !out || info->oldSwapchain != g->display.chain) return VK_ERROR_INITIALIZATION_FAILED;
    auto &d = g->display;
    if (d.acquired != UINT32_MAX) return VK_ERROR_INITIALIZATION_FAILED;
    *out = {};
    Display next;
    next.extent = info->imageExtent;
    VkResult r = vkCreateSwapchainKHR(g->device, info, nullptr, &next.chain);
    // Supplying oldSwapchain retires it even if creation fails. Never acquire from it again.
    d.clear(g->device);
    if (r != VK_SUCCESS) return r;
    uint32_t count = 0;
    do {
        r = vkGetSwapchainImagesKHR(g->device, next.chain, &count, nullptr);
        if (r != VK_SUCCESS || !count) break;
        next.images.resize(count);
        r = vkGetSwapchainImagesKHR(g->device, next.chain, &count, next.images.data());
    } while (r == VK_INCOMPLETE);
    if (r == VK_SUCCESS && !count) r = VK_ERROR_INITIALIZATION_FAILED;
    if (r == VK_SUCCESS) next.images.resize(count);
    for (uint32_t i = 0; i < count && r == VK_SUCCESS; ++i) {
        VkImageViewCreateInfo vi = {};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = next.images[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = info->imageFormat;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView v;
        r = vkCreateImageView(g->device, &vi, nullptr, &v);
        if (r != VK_SUCCESS) break;
        next.views.push_back(v);
        // Presentation consumes this semaphore independently of the drawing fence.
        // Reuse it only after reacquiring the same swapchain image.
        VkSemaphoreCreateInfo si = {};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkSemaphore ready;
        r = vkCreateSemaphore(g->device, &si, nullptr, &ready);
        if (r == VK_SUCCESS) next.ready.push_back(ready);
    }
    if (r != VK_SUCCESS) {
        next.clear(g->device);
        return r;
    }
    d = std::move(next);
    *out = {d.chain, count, d.images.data(), d.views.data(), d.ready.data()};
    ++g->stats.swapchains;
    return VK_SUCCESS;
}

VkResult rwvkGpuAcquire(RwvkGpu *g, uint32_t *image)
{
    if (!g || !image || !g->recording) return VK_ERROR_INITIALIZATION_FAILED;
    if (!g->display.chain) return VK_ERROR_OUT_OF_DATE_KHR;
    auto &d = g->display;
    if (d.acquired != UINT32_MAX) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = vkAcquireNextImageKHR(g->device, d.chain, UINT64_MAX, g->active->handles.acquire,
                                       VK_NULL_HANDLE, image);
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) d.acquired = *image;
    return r;
}

VkResult rwvkFinishFrame(RwvkGpu *g, RwvkWorld *world, const RwvkPresent *pass)
{
    if (!g || !g->recording) return VK_ERROR_INITIALIZATION_FAILED;
    auto &d = g->display;
    if (!pass) return rwvkGpuSubmit(g, VK_NULL_HANDLE, false);
    const uint32_t i = d.acquired;
    if (!world || i >= d.images.size() || d.submitted) return VK_ERROR_INITIALIZATION_FAILED;
    auto p = *pass;
    p.image = d.images[i];
    p.view = d.views[i];
    p.extent = d.extent;
    if (!rwvkPresentPass(g, world, g->active->handles.draw, &p)) return VK_ERROR_INITIALIZATION_FAILED;
    return rwvkGpuSubmit(g, d.ready[i], false);
}

VkResult rwvkGpuPresent(RwvkGpu *g, uint32_t image, const void *timing)
{
    if (!g || g->recording || !g->display.submitted || image != g->display.acquired)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkPresentInfoKHR info = {};
    info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    info.pNext = timing;
    info.waitSemaphoreCount = info.swapchainCount = 1;
    info.pWaitSemaphores = &g->display.ready[image];
    info.pSwapchains = &g->display.chain;
    info.pImageIndices = &image;
    VkResult r = vkQueuePresentKHR(g->queue, &info);
    g->display.acquired = UINT32_MAX;
    g->display.submitted = false;
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) ++g->stats.presents;
    return r;
}

RwvkPresentPlan rwvkPlanPresent(const RwvkPacing *p)
{
    if (!p || !p->wait || !p->id) return {};
    RwvkPresentPlan plan = {p->id, 0, 0};
    if (p->refresh && p->limit > 0 && p->stage) {
        const double ratio = 1e9 / p->limit / double(p->refresh);
        const auto n = uint32_t(ratio + 0.5);
        // Reject uneven cadence, including limits near the display's own rate.
        if (n >= 2 && std::fabs(ratio - n) < 0.02 * ratio) {
            plan.slots = n;
            plan.target = n * p->refresh;
        }
    }
    if (p->lag && !plan.slots && p->previous && p->previous < p->id) plan.waitId = p->previous;
    return plan;
}

VkResult rwvkGpuPresentPaced(RwvkGpu *g, uint32_t image, const RwvkPacing *p, RwvkPresentPlan *out)
{
    if (!p || !out || (p->wait && !p->id)) return VK_ERROR_INITIALIZATION_FAILED;
    *out = rwvkPlanPresent(p);
    VkPresentIdKHR ids = {};
    ids.sType = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
    ids.swapchainCount = 1;
    ids.pPresentIds = &p->id;
#ifdef VK_EXT_present_timing
    VkPresentTimingInfoEXT timing = {};
    VkPresentTimingsInfoEXT timings = {};
    if (out->slots) {
        timing.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT;
        timing.flags = VK_PRESENT_TIMING_INFO_PRESENT_AT_RELATIVE_TIME_BIT_EXT |
                       VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT;
        timing.targetTime = out->target;
        timing.timeDomainId = p->domain;
        timing.targetTimeDomainPresentStage = p->stage;
        timings.sType = VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT;
        timings.swapchainCount = 1;
        timings.pTimingInfos = &timing;
        ids.pNext = &timings;
    }
#else
    if (out->slots) return VK_ERROR_EXTENSION_NOT_PRESENT;
#endif
    return rwvkGpuPresent(g, image, p->wait ? &ids : nullptr);
}

VkResult rwvkGpuBegin(RwvkGpu *g, uint32_t slot)
{
    if (!g || g->recording || g->display.submitted || slot >= g->slots.size()) return VK_ERROR_INITIALIZATION_FAILED;
    Frame &f = g->slots[slot];
    VkResult r = g->complete(f);
    if (r != VK_SUCCESS) return r;
    r = start(f.handles.draw);
    if (r != VK_SUCCESS) return r;
    f.chunk = 0;
    f.used = 0;
    g->active = &f;
    // Only a ring reset invalidates uniform slices, not a submit/resume for readback.
    ++g->frame;
    g->recording = true;
    return VK_SUCCESS;
}

VkResult rwvkGpuUploadBegin(RwvkGpu *g)
{
    if (!g || !g->recording) return VK_ERROR_INITIALIZATION_FAILED;
    auto &f = *g->active;
    if (f.uploading) return VK_SUCCESS;
    VkResult r = start(f.handles.upload);
    f.uploading = r == VK_SUCCESS;
    // Unlike the ring frame, the upload epoch also changes on split submissions.
    if (f.uploading) ++g->uploadBatch;
    return r;
}

VkResult rwvkGpuWriteMip(RwvkGpu *g, VkImage image, VkBuffer src, const VkBufferImageCopy *copy,
                         bool usedByDraw, VkImageLayout *layout, bool *rendering)
{
    if (!g || !g->recording || !src || !copy || !layout || !rendering) return VK_ERROR_INITIALIZATION_FAILED;
    auto it = g->images.find(image);
    if (it == g->images.end()) return VK_ERROR_INITIALIZATION_FAILED;
    auto &i = it->second;
    const auto &sub = copy->imageSubresource;
    const uint32_t level = sub.mipLevel;
    if (i.retired || i.aspect != VK_IMAGE_ASPECT_COLOR_BIT || i.samples != VK_SAMPLE_COUNT_1_BIT ||
        !(i.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) || sub.aspectMask != i.aspect || sub.baseArrayLayer ||
        sub.layerCount != 1 || level >= i.levels || level >= 32 || copy->imageOffset.x || copy->imageOffset.y ||
        copy->imageOffset.z || copy->imageExtent.depth != 1 ||
        copy->imageExtent.width != std::max(1u, i.extent.width >> level) ||
        copy->imageExtent.height != std::max(1u, i.extent.height >> level)) return VK_ERROR_INITIALIZATION_FAILED;
    auto &f = *g->active;
    const auto dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    const bool attachment = (i.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    if (usedByDraw || attachment) {
        // Earlier draws must see the old data. Even DST -> DST orders overlapping writes.
        if (*rendering) {
            vkCmdEndRendering(f.handles.draw);
            *rendering = false;
        }
        rwvkTransition(f.handles.draw, image, i.aspect, *layout, dst);
        vkCmdCopyBufferToImage(f.handles.draw, src, image, dst, 1, copy);
        *layout = attachment ? VK_IMAGE_LAYOUT_GENERAL : dst;
        if (attachment) rwvkTransition(f.handles.draw, image, i.aspect, dst, *layout);
        ++g->stats.uploads;
        return VK_SUCCESS;
    }
    if (!(i.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult result = rwvkGpuUploadBegin(g);
    if (result != VK_SUCCESS) return result;
    const uint32_t bit = 1u << level;
    if (i.batch != g->uploadBatch) {
        i.batch = g->uploadBatch;
        i.written = 0;
        rwvkTransition(f.handles.upload, image, i.aspect, *layout, dst);
        VkImageMemoryBarrier b = {};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.image = image;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
        f.transitions.push_back(b);
    } else if (i.written & bit) {
        rwvkTransition(f.handles.upload, image, i.aspect, dst, dst);
    }
    i.written |= bit;
    vkCmdCopyBufferToImage(f.handles.upload, src, image, dst, 1, copy);
    *layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ++g->stats.uploads;
    return VK_SUCCESS;
}

VkResult rwvkGpuSubmit(RwvkGpu *g, VkSemaphore present, bool resume)
{
    if (!g || !g->recording || (present && resume)) return VK_ERROR_INITIALIZATION_FAILED;
    auto &d = g->display;
    if (present ? (d.acquired >= d.ready.size() || d.ready[d.acquired] != present)
                : (d.acquired != UINT32_MAX && !resume)) return VK_ERROR_INITIALIZATION_FAILED;
    auto &f = *g->active;
    VkResult r = vkEndCommandBuffer(f.handles.draw);
    if (r != VK_SUCCESS) return r;
    VkCommandBuffer list[2];
    VkSubmitInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.pCommandBuffers = list;
    if (f.uploading) {
        VkMemoryBarrier b = {};
        b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
        vkCmdPipelineBarrier(f.handles.upload, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &b, 0, nullptr,
                             uint32_t(f.transitions.size()), f.transitions.data());
        r = vkEndCommandBuffer(f.handles.upload);
        if (r != VK_SUCCESS) return r;
        list[info.commandBufferCount++] = f.handles.upload;
    }
    list[info.commandBufferCount++] = f.handles.draw;
    VkPipelineStageFlags wait = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (present) {
        info.waitSemaphoreCount = info.signalSemaphoreCount = 1;
        info.pWaitSemaphores = &f.handles.acquire;
        info.pWaitDstStageMask = &wait;
        info.pSignalSemaphores = &present;
    }
    r = vkQueueSubmit(g->queue, 1, &info, f.handles.fence);
    if (r != VK_SUCCESS) return r;
    if (present) d.submitted = true;
    ++g->stats.submits;
    f.transitions.clear();
    f.uploading = false;
    f.submitted = true;
    g->recording = false;
    if (!resume) return VK_SUCCESS;
    r = g->complete(f);
    if (r != VK_SUCCESS) return r;
    r = start(f.handles.draw);
    g->recording = r == VK_SUCCESS;
    return r;
}

VkResult rwvkReadPixels(RwvkGpu *g, VkImage image, VkImageLayout layout, VkFormat format,
                        VkExtent2D size, VkRect2D region, void *pixels)
{
    const uint32_t w = region.extent.width, h = region.extent.height;
    const bool wide = format == VK_FORMAT_R16G16B16A16_UNORM;
    if (!g || !g->recording || !image || !pixels || !w || !h || region.offset.x < 0 || region.offset.y < 0 ||
        w > size.width || h > size.height || uint32_t(region.offset.x) > size.width - w ||
        uint32_t(region.offset.y) > size.height - h || uint64_t(w) * h > SIZE_MAX / (wide ? 8 : 4) ||
        (!wide && format != VK_FORMAT_R8G8B8A8_UNORM) || layout == VK_IMAGE_LAYOUT_UNDEFINED)
        return VK_ERROR_INITIALIZATION_FAILED;
    const size_t channels = size_t(w) * h * 4;
    RwvkSlice dst = {};
    VkResult r = rwvkGpuBuffer(g, channels * (wide ? 2 : 1), VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &dst);
    if (r != VK_SUCCESS) return r;
    const auto cmd = g->active->handles.draw;
    const auto src = layout == VK_IMAGE_LAYOUT_GENERAL ? layout : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    rwvkTransition(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, layout, src);
    VkBufferImageCopy copy = {};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageOffset = {region.offset.x, region.offset.y, 0};
    copy.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, image, src, dst.buffer, 1, &copy);
    VkMemoryBarrier host = {};
    host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host, 0, nullptr, 0, nullptr);
    if (src != layout) rwvkTransition(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, src, layout);
    r = rwvkGpuSubmit(g, VK_NULL_HANDLE, true);
    if (r == VK_SUCCESS) {
        if (wide) {
            const auto *from = static_cast<const uint16_t *>(dst.mapped);
            auto *to = static_cast<uint8_t *>(pixels);
            for (size_t i = 0; i < channels; ++i) to[i] = uint8_t((from[i] * 255u + 32767u) / 65535u);
        } else std::memcpy(pixels, dst.mapped, channels);
    }
    rwvkGpuReleaseBuffer(g, dst.buffer, r == VK_SUCCESS);
    return r;
}

VkResult rwvkGpuBuffer(RwvkGpu *g, VkDeviceSize bytes, VkBufferUsageFlags usage, bool readback, RwvkSlice *out)
{
    if (!g || !bytes || !usage || !out) return VK_ERROR_INITIALIZATION_FAILED;
    VkBufferCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = usage;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                                                           : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    if (readback) ai.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VmaAllocation allocation;
    VmaAllocationInfo memory;
    VkBuffer b;
    VkResult r = vmaCreateBuffer(g->allocator, &info, &ai, &b, &allocation, &memory);
    if (r != VK_SUCCESS) return r;
    if (!memory.pMappedData) {
        vmaDestroyBuffer(g->allocator, b, allocation);
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    g->buffers.emplace(b, allocation);
    ++g->stats.buffers;
    *out = {b, 0, memory.pMappedData};
    return VK_SUCCESS;
}

VkResult rwvkGpuSlice(RwvkGpu *g, VkDeviceSize bytes, VkDeviceSize align, RwvkSlice *out)
{
    if (!g || !g->recording || !out || !bytes || !align) return VK_ERROR_INITIALIZATION_FAILED;
    auto &f = *g->active;
    while (f.chunk < f.chunks.size()) {
        const auto &c = f.chunks[f.chunk];
        VkDeviceSize pad = (align - f.used % align) % align;
        if (pad <= c.capacity - f.used && bytes <= c.capacity - f.used - pad) break;
        ++f.chunk;
        f.used = 0;
    }
    if (f.chunk == f.chunks.size()) {
        Chunk c = {};
        c.capacity = std::max<VkDeviceSize>(bytes, 8u << 20);
        VkResult r = rwvkGpuBuffer(g, c.capacity, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &c.storage);
        if (r != VK_SUCCESS) return r;
        f.chunks.push_back(c);
    }
    *out = f.chunks[f.chunk].storage;
    out->offset = f.used + (align - f.used % align) % align;
    out->mapped = static_cast<char *>(out->mapped) + out->offset;
    f.used = out->offset + bytes;
    ++g->stats.slices;
    return VK_SUCCESS;
}

VkResult rwvkGpuUniform(RwvkGpu *g, const void *data, size_t bytes, bool dirty, RwvkUniformSlice *cache)
{
    if (!g || !g->recording || !cache || !data || !bytes || bytes > g->uniformLimit)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!dirty && cache->frame == g->frame && cache->descriptor.buffer && cache->descriptor.range == bytes)
        return VK_SUCCESS;
    RwvkSlice slice;
    VkResult result = rwvkGpuSlice(g, bytes, g->uniformAlignment, &slice);
    if (result != VK_SUCCESS) return result;
    std::memcpy(slice.mapped, data, bytes);
    *cache = {{slice.buffer, slice.offset, bytes}, g->frame};
    return VK_SUCCESS;
}

VkResult rwvkGpuStatic(RwvkGpu *g, RwvkWorld *w, const void *data, VkDeviceSize bytes, VkBufferUsageFlags usage,
                       VkCommandBuffer upload, VkBuffer *out)
{
    if (!g || (upload && (!g->recording || !g->active->uploading || upload != g->active->handles.upload)))
        return VK_ERROR_INITIALIZATION_FAILED;
    struct Request { RwvkGpu *gpu; VkDeviceSize bytes; VkCommandBuffer cmd; VmaAllocation allocation; };
    Request request = {g, bytes, upload, nullptr};
    auto reserve = [](void *user, const VkMemoryRequirements *req, RwvkStorage *s) -> bool {
        auto &q = *static_cast<Request *>(user);
        VmaAllocationCreateInfo ai = {};
        ai.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if (!q.cmd) {
            ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
            ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        }
        VmaAllocationInfo allocated;
        VmaAllocation allocation;
        if (vmaAllocateMemory(q.gpu->allocator, req, &ai, &allocation, &allocated) != VK_SUCCESS) return false;
        q.allocation = allocation;
        s->memory = allocated.deviceMemory;
        s->offset = allocated.offset;
        s->writable = allocated.pMappedData;
        if (q.cmd) {
            RwvkSlice slice;
            if (rwvkGpuSlice(q.gpu, q.bytes, 16, &slice) != VK_SUCCESS) return false;
            s->writable = slice.mapped;
            s->source = slice.buffer;
            s->sourceOffset = slice.offset;
            s->upload = q.cmd;
        }
        return true;
    };
    VkResult r = rwvkWorldStaticBuffer(w, data, bytes, usage, upload != VK_NULL_HANDLE, reserve, &request, out);
    if (r == VK_SUCCESS) {
        g->buffers.emplace(*out, request.allocation);
        ++g->stats.buffers;
    } else if (request.allocation) vmaFreeMemory(g->allocator, request.allocation);
    return r;
}

void rwvkGpuReleaseBuffer(RwvkGpu *g, VkBuffer b, bool completed)
{
    if (!g || !b) return;
    if (completed || !g->active) g->destroy(b);
    else g->active->deadBuffers.push_back(b);
}

VkResult rwvkGpuImage(RwvkGpu *g, const VkImageCreateInfo *info, VkImageAspectFlags aspect,
                      const VkComponentMapping *swizzle, RwvkImage *out)
{
    if (!g || !info || !out || !aspect) return VK_ERROR_INITIALIZATION_FAILED;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    Image i = {};
    VkResult r = vmaCreateImage(g->allocator, info, &ai, &i.handles.image, &i.memory, nullptr);
    if (r != VK_SUCCESS) return r;
    VkImageViewCreateInfo view = {};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = i.handles.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = info->format;
    if (swizzle) view.components = *swizzle;
    view.subresourceRange = {aspect, 0, info->mipLevels, 0, 1};
    r = vkCreateImageView(g->device, &view, nullptr, &i.handles.sampled);
    if (r != VK_SUCCESS) {
        vmaDestroyImage(g->allocator, i.handles.image, i.memory);
        return r;
    }
    if ((info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && swizzle &&
        (swizzle->r || swizzle->g || swizzle->b || swizzle->a)) {
        view.components = {};
        r = vkCreateImageView(g->device, &view, nullptr, &i.handles.attachment);
        if (r != VK_SUCCESS) {
            vkDestroyImageView(g->device, i.handles.sampled, nullptr);
            vmaDestroyImage(g->allocator, i.handles.image, i.memory);
            return r;
        }
    }
    i.extent = {info->extent.width, info->extent.height};
    i.format = info->format;
    i.samples = info->samples;
    i.usage = info->usage;
    i.aspect = aspect;
    i.levels = info->mipLevels;
    i.id = ++g->stats.images;
    g->images.emplace(i.handles.image, i);
    *out = i.handles;
    return VK_SUCCESS;
}

void rwvkGpuReleaseImage(RwvkGpu *g, VkImage image)
{
    if (!g || !image) return;
    auto it = g->images.find(image);
    if (it == g->images.end() || it->second.retired) return;
    it->second.retired = true;
    if (g->active) g->active->deadImages.push_back(image);
    else g->destroy(image);
}

VkResult rwvkGpuSetTarget(RwvkGpu *g, VkImage color, VkImage depth, VkImage shared, VkImage multi)
{
    if (!g || (depth && shared)) return VK_ERROR_INITIALIZATION_FAILED;
    auto it = g->images.find(color);
    if (it == g->images.end()) return VK_ERROR_INITIALIZATION_FAILED;
    auto &c = it->second;
    if (c.retired || !(c.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || c.samples != VK_SAMPLE_COUNT_1_BIT ||
        c.levels != 1 || c.aspect != VK_IMAGE_ASPECT_COLOR_BIT) return VK_ERROR_INITIALIZATION_FAILED;
    const Image *m = multi ? g->live(multi) : nullptr;
    if (multi && (!m || !(m->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || m->samples == c.samples ||
                  m->format != c.format || m->extent.width != c.extent.width || m->extent.height != c.extent.height))
        return VK_ERROR_INITIALIZATION_FAILED;
    const Image *d = depth ? g->live(depth) : nullptr;
    if (depth && !d) return VK_ERROR_INITIALIZATION_FAILED;
    if (shared) {
        const Image *parent = g->live(shared);
        if (!parent || !parent->target || shared == color) return VK_ERROR_INITIALIZATION_FAILED;
        d = g->resolve(parent->depth);
        if (parent->depth.handle && !d) return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (d && (!(d->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) ||
              d->aspect != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) ||
              d->samples != (m ? m : &c)->samples || d->extent.width < c.extent.width ||
              d->extent.height < c.extent.height)) return VK_ERROR_INITIALIZATION_FAILED;
    c.depth = d ? ImageRef{d->handles.image, d->id} : ImageRef{};
    c.multisample = m ? ImageRef{multi, m->id} : ImageRef{};
    c.target = true;
    return VK_SUCCESS;
}

bool rwvkGpuHasDepth(const RwvkGpu *g, VkImage color)
{
    const Image *c = g ? g->live(color) : nullptr;
    return c && c->target && g->resolve(c->depth);
}

VkResult rwvkGpuBeginTarget(RwvkGpu *g, VkImage color, bool sampled, bool *needsResolve)
{
    if (!g || !g->recording || !needsResolve) return VK_ERROR_INITIALIZATION_FAILED;
    const Image *c = g->live(color);
    if (!c || !c->target) return VK_ERROR_INITIALIZATION_FAILED;
    const Image *draw = c->multisample.handle ? g->resolve(c->multisample) : c;
    const Image *depth = g->resolve(c->depth);
    if (!draw || (c->depth.handle && !depth)) return VK_ERROR_INITIALIZATION_FAILED;
    const auto &views = draw->handles;
    rwvkBeginTarget(g->active->handles.draw, draw->extent, views.attachment ? views.attachment : views.sampled,
                    depth ? depth->handles.sampled : VK_NULL_HANDLE, sampled && draw == c);
    *needsResolve = draw != c;
    return VK_SUCCESS;
}

VkResult rwvkGpuSampler(RwvkGpu *g, uint64_t key, const VkSamplerCreateInfo *info, VkSampler *out)
{
    if (!g || !info || !out) return VK_ERROR_INITIALIZATION_FAILED;
    auto it = g->samplers.find(key);
    if (it != g->samplers.end()) {
        *out = it->second;
        return VK_SUCCESS;
    }
    VkSampler s;
    VkResult r = vkCreateSampler(g->device, info, nullptr, &s);
    if (r != VK_SUCCESS) return r;
    g->samplers.emplace(key, s);
    ++g->stats.samplers;
    *out = s;
    return VK_SUCCESS;
}

VkResult rwvkGpuPostPipeline(RwvkGpu *g, VkPipelineCache cache, VkPipelineLayout layout, VkFormat format,
                             VkShaderModule vs, VkShaderModule fs, VkPipeline *out)
{
    if (!g || !vs || !fs || !layout || !out) return VK_ERROR_INITIALIZATION_FAILED;
    VkPipelineRenderingCreateInfo target = {};
    target.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    target.colorAttachmentCount = 1;
    target.pColorAttachmentFormats = &format;
    VkPipelineVertexInputStateCreateInfo input = {};
    input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineRasterizationStateCreateInfo raster = {};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.lineWidth = 1.0f;
    VkPipelineColorBlendAttachmentState color = {};
    color.colorWriteMask = 15;
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic = {};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    RwvkPipeline p = {layout, VK_NULL_HANDLE, &target, vs, fs, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                      VK_SAMPLE_COUNT_1_BIT, &input, &raster, nullptr, &color, &dynamic};
    VkResult r = rwvkCreatePipeline(g->device, cache, &p, out);
    if (r == VK_SUCCESS) {
        g->passes.push_back(*out);
        ++g->stats.passes;
    }
    return r;
}

bool rwvkGpuPost(RwvkGpu *g, RwvkWorld *w, VkPipelineLayout layout, PFN_vkCmdPushDescriptorSetKHR push,
                 const VkDescriptorImageInfo *images)
{
    if (!g || !g->recording) return false;
    auto cmd = g->active->handles.draw;
    if (!rwvkWorldDescriptors(w, cmd, layout, push, nullptr, images, 3)) return false;
    vkCmdDraw(cmd, 3, 1, 0, 0);
    ++g->stats.posts;
    return true;
}
