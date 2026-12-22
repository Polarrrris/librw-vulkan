#include "vkworld.h"
#include <cstring>
#include <map>
#include <new>
#include <string>
#include <utility>

struct RwvkWorld {
    VkPhysicalDevice gpu;
    VkDevice device;
    RwvkWorldStats stats;
    std::map<std::string, VkShaderModule> stages[2];
    std::map<std::pair<VkShaderModule, VkShaderModule>, uint32_t> programs;
    std::map<std::string, VkPipeline> pipelines;
};

RwvkWorld *rwvkWorldOpen(VkPhysicalDevice gpu, VkDevice device)
{
    if (!gpu || !device)
        return nullptr;
    auto *w = new(std::nothrow) RwvkWorld();
    if (w) {
        w->gpu = gpu;
        w->device = device;
    }
    return w;
}

void rwvkWorldClose(RwvkWorld *w, RwvkWorldStats *stats)
{
    if (!w)
        return;
    for (const auto &p : w->pipelines)
        vkDestroyPipeline(w->device, p.second, nullptr);
    for (const auto &stage : w->stages)
        for (const auto &m : stage)
            vkDestroyShaderModule(w->device, m.second, nullptr);
    if (stats)
        *stats = w->stats;
    delete w;
}

VkResult rwvkModule(VkDevice device, const uint32_t *code, size_t bytes, VkShaderModule *out)
{
    if (!out)
        return VK_ERROR_INITIALIZATION_FAILED;
    *out = VK_NULL_HANDLE;
    if (!device || !code || bytes < 20 || bytes % 4 || code[0] != 0x07230203u)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkShaderModuleCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = bytes;
    info.pCode = code;
    return vkCreateShaderModule(device, &info, nullptr, out);
}

VkDevice rwvkWorldDevice(const RwvkWorld *w) { return w ? w->device : VK_NULL_HANDLE; }

bool rwvkProgram(RwvkWorld *w, const char *vs, size_t nv, const char *fs, size_t nf,
                 RwvkCompile compile, void *context, RwvkProgram *out)
{
    if (!w || !vs || !fs || !nv || !nf || !compile || !out)
        return false;
    VkShaderModule modules[2];
    for (unsigned i = 0; i < 2; ++i) {
        std::string key(i ? fs : vs, i ? nf : nv);
        auto &stage = w->stages[i];
        auto found = stage.find(key);
        if (found == stage.end()) {
            auto shader = compile(context, i == 0);
            if (!shader)
                return false; // Do not poison a retry or publish half a program.
            found = stage.emplace(std::move(key), shader).first;
            ++w->stats.modules;
        }
        modules[i] = found->second;
    }
    auto pair = std::make_pair(modules[0], modules[1]);
    auto id = w->programs.emplace(pair, w->stats.programs + 1);
    if (id.second)
        ++w->stats.programs;
    *out = {modules[0], modules[1], id.first->second};
    return true;
}

VkResult rwvkWorldStaticBuffer(RwvkWorld *w, const void *data, VkDeviceSize bytes, VkBufferUsageFlags usage,
                               bool staged, RwvkReserve reserve, void *context, VkBuffer *out)
{
    if (!out)
        return VK_ERROR_INITIALIZATION_FAILED;
    *out = VK_NULL_HANDLE;
    if (!w || !data || !bytes || bytes > SIZE_MAX || !reserve ||
        !usage || (usage & ~VkBufferUsageFlags(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)))
        return VK_ERROR_INITIALIZATION_FAILED;
    VkBufferCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = usage;
    if (staged)
        info.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer;
    VkResult result = vkCreateBuffer(w->device, &info, nullptr, &buffer);
    if (result != VK_SUCCESS)
        return result;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(w->device, buffer, &req);
    RwvkStorage storage = {};
    if (!reserve(context, &req, &storage))
        result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    else if (!storage.memory || !storage.writable || !req.alignment || storage.offset % req.alignment ||
             storage.offset > UINT64_MAX - req.size ||
             (staged && (!storage.upload || !storage.source || storage.sourceOffset > UINT64_MAX - bytes)))
        result = VK_ERROR_INITIALIZATION_FAILED;
    else
        result = vkBindBufferMemory(w->device, buffer, storage.memory, storage.offset);
    if (result != VK_SUCCESS) {
        vkDestroyBuffer(w->device, buffer, nullptr);
        return result;
    }
    std::memcpy(storage.writable, data, static_cast<size_t>(bytes));
    if (staged) {
        VkBufferCopy copy = {storage.sourceOffset, 0, bytes};
        vkCmdCopyBuffer(storage.upload, storage.source, buffer, 1, &copy);
        ++w->stats.staged;
    }
    w->stats.uploadBytes += bytes;
    if (usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)
        ++w->stats.vertexBuffers;
    else
        ++w->stats.indexBuffers;
    *out = buffer;
    return VK_SUCCESS;
}

VkPipeline rwvkWorldPipeline(RwvkWorld *w, const void *key, size_t length, VkPipeline candidate)
{
    if (!w)
        return VK_NULL_HANDLE;
    if (!key || !length) {
        if (candidate)
            vkDestroyPipeline(w->device, candidate, nullptr);
        return VK_NULL_HANDLE;
    }
    std::string k(static_cast<const char *>(key), length);
    auto found = w->pipelines.find(k);
    if (found != w->pipelines.end()) {
        ++w->stats.hits;
        if (candidate && candidate != found->second) {
            vkDestroyPipeline(w->device, candidate, nullptr);
            ++w->stats.duplicates;
        }
        return found->second;
    }
    if (candidate) {
        w->pipelines.emplace(std::move(k), candidate);
        ++w->stats.pipelines;
    }
    return candidate;
}

bool rwvkWorldDescriptors(RwvkWorld *w, VkCommandBuffer cmd, VkPipelineLayout layout,
                          PFN_vkCmdPushDescriptorSetKHR push, const VkDescriptorBufferInfo *uniform,
                          const VkDescriptorImageInfo *images, uint32_t mask)
{
    if (!w || !cmd || !layout || !push || (mask & ~7u) || (mask && !images))
        return false;
    VkWriteDescriptorSet writes[4] = {};
    uint32_t n = 0;
    for (uint32_t i = 0; i <= 3; ++i) {
        if (i ? !(mask & (1u << (i-1))) : !uniform)
            continue;
        auto &write = writes[n++];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstBinding = i;
        write.descriptorCount = 1;
        write.descriptorType = i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (i)
            write.pImageInfo = images + i - 1;
        else
            write.pBufferInfo = uniform;
    }
    if (n) {
        push(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, n, writes);
        ++w->stats.descriptors;
    }
    return true;
}

bool rwvkWorldDraw(RwvkWorld *w, VkCommandBuffer cmd, const RwvkStreams *streams, VkBuffer indices,
                   VkDeviceSize offset, uint32_t first, uint32_t count, bool quads)
{
    if (!w || !cmd || !streams || !streams->buffers || !streams->offsets || streams->slots > 32 || !count ||
        (indices && (offset & 1)) || (quads && (count % 4 || first > UINT32_MAX - count)))
        return false;
    // The host's legacy indexed quad mode repeats the same four indices.
    const uint32_t step = quads ? 4 : count;
    for (uint32_t i = 0; i < count; i += step) {
        rwvkRecordDraw(cmd, i ? nullptr : streams, i ? VK_NULL_HANDLE : indices, offset,
                       indices ? first : first + i, step, indices != VK_NULL_HANDLE);
        ++w->stats.draws;
        w->stats.indexed += indices != VK_NULL_HANDLE;
        w->stats.quads += quads;
    }
    return true;
}
