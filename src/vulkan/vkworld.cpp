#include "vkworld.h"
#include "vktranslate.h"
#include <chrono>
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
    std::map<VkFormat, bool> threeComponents;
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

VkShaderModule rwvkBuildStage(VkDevice device, const char *source, bool vertex, uint64_t key, RwvkShaderCache *cache)
{
    if (!device || !source || !*source) return VK_NULL_HANDLE;
    key ^= 0x7277766b31332d31ULL;
    struct Result { VkDevice device; VkShaderModule module; uint64_t key; RwvkShaderCache *cache; };
    Result result = {device, VK_NULL_HANDLE, key, cache};
    const uint32_t *code = nullptr;
    size_t bytes = 0;
    if (cache && cache->load && cache->load(cache->user, key, &code, &bytes) &&
        rwvkModule(device, code, bytes, &result.module) == VK_SUCCESS) {
        ++cache->hits;
        return result.module;
    }
    auto receive = [](void *ctx, const uint32_t *words, size_t count) {
        auto &r = *static_cast<Result *>(ctx);
        if (count > SIZE_MAX / sizeof(uint32_t)) return false;
        const size_t size = count * sizeof(uint32_t);
        if (rwvkModule(r.device, words, size, &r.module) != VK_SUCCESS) return false;
        if (r.cache && r.cache->store) r.cache->store(r.cache->user, r.key, words, size);
        return true;
    };
    using namespace std::chrono;
    const auto start = steady_clock::now();
    const bool ok = rwvkCompile(source, vertex, receive, &result);
    if (cache) {
        ++cache->compiles;
        cache->compileNs += duration_cast<nanoseconds>(steady_clock::now() - start).count();
    }
    return ok ? result.module : VK_NULL_HANDLE;
}

VkDevice rwvkWorldDevice(const RwvkWorld *w) { return w ? w->device : VK_NULL_HANDLE; }

bool rwvkBuildProgram(RwvkWorld *w, const char *vs, const char *fs, uint64_t vk, uint64_t fk,
                      RwvkShaderCache *cache, RwvkProgram *out)
{
    if (!w || !vs || !fs) return false;
    struct Input { VkDevice device; const char *vs, *fs; uint64_t vk, fk; RwvkShaderCache *cache; };
    Input input = {w->device, vs, fs, vk, fk, cache};
    auto build = [](void *context, bool vertex) {
        const auto &i = *static_cast<Input *>(context);
        return rwvkBuildStage(i.device, vertex ? i.vs : i.fs, vertex, vertex ? i.vk : i.fk, i.cache);
    };
    return rwvkProgram(w, vs, std::strlen(vs), fs, std::strlen(fs), build, &input, out);
}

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

namespace {
VkFormat format(RwvkWorld &w, const RwvkAttribute &a, uint32_t &size)
{
    // Table rows are deliberately explicit: RGB8 and RGBA8 are not adjacent.
    static const VkFormat formats[][4] = {
        {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT},
        {VK_FORMAT_R8_SSCALED, VK_FORMAT_R8G8_SSCALED, VK_FORMAT_R8G8B8_SSCALED, VK_FORMAT_R8G8B8A8_SSCALED},
        {VK_FORMAT_R8_SNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8A8_SNORM},
        {VK_FORMAT_R8_USCALED, VK_FORMAT_R8G8_USCALED, VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R8G8B8A8_USCALED},
        {VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
        {VK_FORMAT_R16_SSCALED, VK_FORMAT_R16G16_SSCALED, VK_FORMAT_R16G16B16_SSCALED, VK_FORMAT_R16G16B16A16_SSCALED},
        {VK_FORMAT_R16_SNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16A16_SNORM},
        {VK_FORMAT_R16_USCALED, VK_FORMAT_R16G16_USCALED, VK_FORMAT_R16G16B16_USCALED, VK_FORMAT_R16G16B16A16_USCALED},
        {VK_FORMAT_R16_UNORM, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16B16_UNORM, VK_FORMAT_R16G16B16A16_UNORM}
    };
    if (a.type > 4 || a.components == 0 || a.components > 4)
        return VK_FORMAT_UNDEFINED;
    size = a.type == 0 ? 4 : a.type <= 2 ? 1 : 2;
    const auto *row = formats[a.type ? 2 * a.type - 1 + unsigned(a.normalized) : 0];
    const auto result = row[a.components - 1];
    if (a.type && a.components == 3) {
        auto caps = w.threeComponents.emplace(result, false);
        if (caps.second) {
            VkFormatProperties props = {};
            vkGetPhysicalDeviceFormatProperties(w.gpu, result, &props);
            caps.first->second = (props.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0;
        }
        if (!caps.first->second)
            return row[3];
    }
    return result;
}
}

bool rwvkWorldInput(RwvkWorld *w, const RwvkInput *in)
{
    if (!w || !in || !in->slots || in->slots > 32 || !in->attributes || !in->buffers || !in->offsets ||
        !in->strides || !in->formats || !in->color || !in->constant || (in->slots < 32 && (in->mask >> in->slots)))
        return false;
    static const float defaultValue[] = {0, 0, 0, 1};
    for (uint32_t i = 0; i < in->slots; ++i) {
        in->buffers[i] = VK_NULL_HANDLE;
        in->offsets[i] = 0;
        in->strides[i] = 0;
        in->formats[i] = VK_FORMAT_UNDEFINED;
        if (!(in->mask & (1u << i)))
            continue;
        const auto &a = in->attributes[i];
        uint32_t bytes = 0;
        const VkFormat f = a.buffer ? format(*w, a, bytes) : VK_FORMAT_UNDEFINED;
        if (f != VK_FORMAT_UNDEFINED) {
            if (a.base > UINT64_MAX - a.offset)
                return false;
            in->buffers[i] = a.buffer;
            in->offsets[i] = a.base + a.offset;
            in->formats[i] = f;
            in->strides[i] = a.stride ? a.stride : bytes * a.components;
        } else {
            if (!in->constant(i == in->colorSlot ? in->color : defaultValue, in->buffers+i, in->offsets+i) ||
                !in->buffers[i])
                return false;
            in->formats[i] = VK_FORMAT_R32G32B32A32_SFLOAT;
        }
    }
    return true;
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
