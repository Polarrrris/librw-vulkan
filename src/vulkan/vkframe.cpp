#include "vkframe.h"
#include "vkcore.h"
#include "vkpass.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <map>
#include <new>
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
    bool target;
};
}

struct RwvkGpu {
    rwvk::Core core;
    VkDescriptorSetLayout setLayout;
    VkPipelineLayout layout;
    RwvkGpuStats stats;
    std::map<VkBuffer, VmaAllocation> buffers;
    std::map<VkImage, Image> images;
    std::map<uint64_t, VkSampler> samplers;
    std::vector<VkPipeline> passes;
    VkDeviceSize uniformAlignment;
    uint32_t uniformLimit, frame;
    uint64_t uploadBatch;
    std::vector<VkImageMemoryBarrier> transitions;
    uint32_t acquired;  // swapchain image, or UINT32_MAX
    bool presentable;   // it is drawn and submitted
    bool recording, uploading;

    const Image *live(VkImage handle) const {
        auto it = images.find(handle);
        return it == images.end() ? nullptr : &it->second;
    }
    const Image *resolve(ImageRef ref) const {
        const Image *i = ref.handle ? live(ref.handle) : nullptr;
        return i && i->id == ref.id ? i : nullptr;
    }

    // Handles leave the maps at once; what they stand for goes when the GPU is done with it.
    void release(VkBuffer b, bool completed) {
        auto it = buffers.find(b);
        if (it == buffers.end()) return;
        rwvk::Garbage dead = {};
        dead.buf = b;
        dead.alloc = it->second;
        buffers.erase(it);
        completed ? core.destroy(dead) : core.discard(dead);
    }
    void release(VkImage i) {
        auto it = images.find(i);
        if (it == images.end()) return;
        const auto &image = it->second;
        rwvk::Garbage dead = {};
        dead.img = i;
        dead.alloc = image.memory;
        dead.views[0] = image.handles.sampled;
        dead.views[1] = image.handles.attachment;
        images.erase(it);
        core.discard(dead);
    }
};

VkDevice rwvkGpuDevice(const RwvkGpu *g) { return g ? g->core.device : VK_NULL_HANDLE; }

void rwvkGpuCounters(const RwvkGpu *g, RwvkGpuStats *stats)
{
    if (!g || !stats) return;
    *stats = g->stats;
    stats->freedBuffers = g->core.freedBuffers;
    stats->freedImages = g->core.freedImages;
}

void rwvkGpuClose(RwvkGpu *g, RwvkGpuStats *stats)
{
    if (!g) return;
    for (auto p : g->passes) vkDestroyPipeline(g->core.device, p, nullptr);
    if (g->layout) vkDestroyPipelineLayout(g->core.device, g->layout, nullptr);
    if (g->setLayout) vkDestroyDescriptorSetLayout(g->core.device, g->setLayout, nullptr);
    for (auto &s : g->samplers) vkDestroySampler(g->core.device, s.second, nullptr);
    while (!g->images.empty()) g->release(g->images.begin()->first);
    while (!g->buffers.empty()) g->release(g->buffers.begin()->first, false);
    g->core.close();
    rwvkGpuCounters(g, stats);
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
    g->core.device = device;
    g->acquired = UINT32_MAX;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(physical, &properties);
    g->uniformAlignment = properties.limits.minUniformBufferOffsetAlignment;
    g->uniformLimit = properties.limits.maxUniformBufferRange;
    VkResult r = g->core.open(instance, physical, device, queue, family, VK_API_VERSION_1_3, count, 8u << 20);
    if (r != VK_SUCCESS) {
        delete g;
        return r;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto &f = g->core.frames[i];
        slots[i] = {f.cmd, f.uploadCmd, f.acquireSem, f.fence};
    }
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
    VkResult r = vkCreateDescriptorSetLayout(g->core.device, &si, nullptr, &s);
    if (r != VK_SUCCESS) return r;
    VkPipelineLayoutCreateInfo li = {};
    li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    li.setLayoutCount = 1;
    li.pSetLayouts = &s;
    VkPipelineLayout l;
    r = vkCreatePipelineLayout(g->core.device, &li, nullptr, &l);
    if (r != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(g->core.device, s, nullptr);
        return r;
    }
    *set = g->setLayout = s;
    *layout = g->layout = l;
    return VK_SUCCESS;
}

VkResult rwvkGpuDisplay(RwvkGpu *g, const VkSwapchainCreateInfoKHR *info, RwvkDisplay *out)
{
    if (!g || !info || !out || info->oldSwapchain != g->core.display.chain) return VK_ERROR_INITIALIZATION_FAILED;
    if (g->acquired != UINT32_MAX) return VK_ERROR_INITIALIZATION_FAILED;
    *out = {};
    VkResult r = g->core.createDisplay(info);
    if (r != VK_SUCCESS) return r;
    const auto &d = g->core.display;
    *out = {d.chain, uint32_t(d.images.size()), d.images.data(), d.views.data(), d.ready.data()};
    ++g->stats.swapchains;
    return VK_SUCCESS;
}

VkResult rwvkGpuAcquire(RwvkGpu *g, uint32_t *image)
{
    if (!g || !image || !g->recording) return VK_ERROR_INITIALIZATION_FAILED;
    if (!g->core.display.chain) return VK_ERROR_OUT_OF_DATE_KHR;
    if (g->acquired != UINT32_MAX) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = g->core.acquire(image);
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) g->acquired = *image;
    return r;
}

VkResult rwvkFinishFrame(RwvkGpu *g, RwvkWorld *world, const RwvkPresent *pass)
{
    if (!g || !g->recording) return VK_ERROR_INITIALIZATION_FAILED;
    const auto &d = g->core.display;
    if (!pass) return rwvkGpuSubmit(g, VK_NULL_HANDLE, false);
    const uint32_t i = g->acquired;
    if (!world || i >= d.images.size() || g->presentable) return VK_ERROR_INITIALIZATION_FAILED;
    auto p = *pass;
    p.image = d.images[i];
    p.view = d.views[i];
    p.extent = d.extent;
    if (!rwvkPresentPass(g, world, g->core.frame->cmd, &p)) return VK_ERROR_INITIALIZATION_FAILED;
    return rwvkGpuSubmit(g, d.ready[i], false);
}

VkResult rwvkGpuPresent(RwvkGpu *g, uint32_t image, const void *timing)
{
    if (!g || g->recording || !g->presentable || image != g->acquired) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = g->core.present(image, timing);
    g->acquired = UINT32_MAX;
    g->presentable = false;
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
    if (!g || g->recording || g->presentable || slot >= g->core.frames.size()) return VK_ERROR_INITIALIZATION_FAILED;
    if (g->core.frames[slot].submitted) ++g->stats.waits;
    VkResult r = g->core.begin(slot);
    if (r != VK_SUCCESS) return r;
    r = g->core.beginCmd(g->core.frame->cmd);
    if (r != VK_SUCCESS) return r;
    g->uploading = false;
    g->transitions.clear();
    // Only a ring reset invalidates uniform slices, not a submit/resume for readback.
    ++g->frame;
    g->recording = true;
    return VK_SUCCESS;
}

VkResult rwvkGpuUploadBegin(RwvkGpu *g)
{
    if (!g || !g->recording) return VK_ERROR_INITIALIZATION_FAILED;
    if (g->uploading) return VK_SUCCESS;
    VkResult r = g->core.beginCmd(g->core.frame->uploadCmd);
    g->uploading = r == VK_SUCCESS;
    // Unlike the ring frame, the upload epoch also changes on split submissions.
    if (g->uploading) ++g->uploadBatch;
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
    if (i.aspect != VK_IMAGE_ASPECT_COLOR_BIT || i.samples != VK_SAMPLE_COUNT_1_BIT ||
        !(i.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) || sub.aspectMask != i.aspect || sub.baseArrayLayer ||
        sub.layerCount != 1 || level >= i.levels || level >= 32 || copy->imageOffset.x || copy->imageOffset.y ||
        copy->imageOffset.z || copy->imageExtent.depth != 1 ||
        copy->imageExtent.width != std::max(1u, i.extent.width >> level) ||
        copy->imageExtent.height != std::max(1u, i.extent.height >> level)) return VK_ERROR_INITIALIZATION_FAILED;
    const auto &f = *g->core.frame;
    const auto dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    const bool attachment = (i.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    if (usedByDraw || attachment) {
        // Earlier draws must see the old data. Even DST -> DST orders overlapping writes.
        if (*rendering) {
            vkCmdEndRendering(f.cmd);
            *rendering = false;
        }
        rwvkTransition(f.cmd, image, i.aspect, *layout, dst);
        vkCmdCopyBufferToImage(f.cmd, src, image, dst, 1, copy);
        *layout = attachment ? VK_IMAGE_LAYOUT_GENERAL : dst;
        if (attachment) rwvkTransition(f.cmd, image, i.aspect, dst, *layout);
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
        rwvkTransition(f.uploadCmd, image, i.aspect, *layout, dst);
        VkImageMemoryBarrier b = {};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.image = image;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
        g->transitions.push_back(b);
    } else if (i.written & bit) {
        rwvkTransition(f.uploadCmd, image, i.aspect, dst, dst);
    }
    i.written |= bit;
    vkCmdCopyBufferToImage(f.uploadCmd, src, image, dst, 1, copy);
    *layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ++g->stats.uploads;
    return VK_SUCCESS;
}

VkResult rwvkGpuSubmit(RwvkGpu *g, VkSemaphore present, bool resume)
{
    if (!g || !g->recording || (present && resume)) return VK_ERROR_INITIALIZATION_FAILED;
    const auto &d = g->core.display;
    if (present ? (g->acquired >= d.ready.size() || d.ready[g->acquired] != present)
                : (g->acquired != UINT32_MAX && !resume)) return VK_ERROR_INITIALIZATION_FAILED;
    auto &f = *g->core.frame;
    VkResult r = vkEndCommandBuffer(f.cmd);
    if (r != VK_SUCCESS) return r;
    VkCommandBuffer list[2];
    uint32_t count = 0;
    if (g->uploading) {
        VkMemoryBarrier b = {};
        b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
        vkCmdPipelineBarrier(f.uploadCmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &b, 0, nullptr,
                             uint32_t(g->transitions.size()), g->transitions.data());
        r = vkEndCommandBuffer(f.uploadCmd);
        if (r != VK_SUCCESS) return r;
        list[count++] = f.uploadCmd;
    }
    list[count++] = f.cmd;
    r = g->core.submit(list, count, present ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT : 0, present);
    if (r != VK_SUCCESS) return r;
    if (present) g->presentable = true;
    ++g->stats.submits;
    g->transitions.clear();
    g->uploading = false;
    g->recording = false;
    if (!resume) return VK_SUCCESS;
    ++g->stats.waits;
    r = g->core.wait(&f);
    if (r != VK_SUCCESS) return r;
    r = g->core.beginCmd(f.cmd);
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
    const auto cmd = g->core.frame->cmd;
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
    rwvk::CoreBuffer b;
    VkResult r = g->core.createBuffer(bytes, usage, readback, &b);
    if (r != VK_SUCCESS) return r;
    g->buffers.emplace(b.buf, b.alloc);
    ++g->stats.buffers;
    *out = {b.buf, 0, b.mapped};
    return VK_SUCCESS;
}

VkResult rwvkGpuSlice(RwvkGpu *g, VkDeviceSize bytes, VkDeviceSize align, RwvkSlice *out)
{
    if (!g || !g->recording || !out || !bytes || !align) return VK_ERROR_INITIALIZATION_FAILED;
    rwvk::RingSlice s;
    VkResult r = g->core.slice(bytes, align, 0, &s);
    if (r != VK_SUCCESS) return r;
    *out = {s.buf, s.offset, s.mapped};
    ++g->stats.slices;
    return VK_SUCCESS;
}

// For copies to images: see Core::stage. Not exported.
VkResult rwvkGpuStage(RwvkGpu *g, VkDeviceSize bytes, RwvkSlice *out)
{
    if (!g || !g->recording || !out || !bytes) return VK_ERROR_INITIALIZATION_FAILED;
    rwvk::RingSlice s;
    VkResult r = g->core.stage(bytes, 16, &s);
    if (r != VK_SUCCESS) return r;
    *out = {s.buf, s.offset, s.mapped};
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
    if (!g || (upload && (!g->recording || !g->uploading || upload != g->core.frame->uploadCmd)))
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
        if (vmaAllocateMemory(q.gpu->core.allocator, req, &ai, &allocation, &allocated) != VK_SUCCESS) return false;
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
    } else if (request.allocation) vmaFreeMemory(g->core.allocator, request.allocation);
    return r;
}

void rwvkGpuReleaseBuffer(RwvkGpu *g, VkBuffer b, bool completed)
{
    if (!g || !b) return;
    g->release(b, completed);
}

VkResult rwvkGpuImage(RwvkGpu *g, const VkImageCreateInfo *info, VkImageAspectFlags aspect,
                      const VkComponentMapping *swizzle, RwvkImage *out)
{
    if (!g || !info || !out || !aspect) return VK_ERROR_INITIALIZATION_FAILED;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    Image i = {};
    VkResult r = vmaCreateImage(g->core.allocator, info, &ai, &i.handles.image, &i.memory, nullptr);
    if (r != VK_SUCCESS) return r;
    VkImageViewCreateInfo view = {};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = i.handles.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = info->format;
    if (swizzle) view.components = *swizzle;
    view.subresourceRange = {aspect, 0, info->mipLevels, 0, 1};
    r = vkCreateImageView(g->core.device, &view, nullptr, &i.handles.sampled);
    if (r != VK_SUCCESS) {
        vmaDestroyImage(g->core.allocator, i.handles.image, i.memory);
        return r;
    }
    if ((info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && swizzle &&
        (swizzle->r || swizzle->g || swizzle->b || swizzle->a)) {
        view.components = {};
        r = vkCreateImageView(g->core.device, &view, nullptr, &i.handles.attachment);
        if (r != VK_SUCCESS) {
            vkDestroyImageView(g->core.device, i.handles.sampled, nullptr);
            vmaDestroyImage(g->core.allocator, i.handles.image, i.memory);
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
    if (g && image) g->release(image);
}

VkResult rwvkGpuSetTarget(RwvkGpu *g, VkImage color, VkImage depth, VkImage shared, VkImage multi)
{
    if (!g || (depth && shared)) return VK_ERROR_INITIALIZATION_FAILED;
    auto it = g->images.find(color);
    if (it == g->images.end()) return VK_ERROR_INITIALIZATION_FAILED;
    auto &c = it->second;
    if (!(c.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || c.samples != VK_SAMPLE_COUNT_1_BIT ||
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
    rwvkBeginTarget(g->core.frame->cmd, draw->extent, views.attachment ? views.attachment : views.sampled,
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
    VkResult r = vkCreateSampler(g->core.device, info, nullptr, &s);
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
    VkResult r = rwvkCreatePipeline(g->core.device, cache, &p, out);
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
    auto cmd = g->core.frame->cmd;
    if (!rwvkWorldDescriptors(w, cmd, layout, push, nullptr, images, 3)) return false;
    vkCmdDraw(cmd, 3, 1, 0, 0);
    ++g->stats.posts;
    return true;
}
