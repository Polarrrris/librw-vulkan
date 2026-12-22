#include "vkstream.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>
#include <unordered_map>
#include <vector>

namespace {
struct Header { uint32_t bytes, kind; };
struct Owned { RwvkOwner kind; RwvkDestroy destroy; void *colour; };
struct Sampling { uint32_t u = 1, v = 1, filter = 0, aniso = 0; };
uint32_t padded(uint32_t n) { return (n + 7u) & ~7u; }
}

struct RwvkStream {
    unsigned char *storage;
    uint32_t capacity, epoch;
    std::atomic<uint32_t> published{0};
    uint32_t read;
    RwvkStreamStats stats;
    // Consumer state survives a queue flush, just like the bound GPU buffers.
    RwvkLayout layout;
    std::unordered_map<void *, Owned> objects;
    std::unordered_map<const void *, Sampling> sampling;
    std::vector<void *> targets;
    void *bound[3] = {};
    RwvkLifetimeStats life = {};
    bool retired = false;
    // The block as last written by the producer, and as last read by the consumer.
    RwvkMeshBlock sent = {};
    uint32_t sentPalette = 0;
    struct { RwvkMeshBlock block; float bones[RWVK_MESH_BONE_ROWS][4]; } mesh = {};
};
static_assert(offsetof(RwvkMeshBlock, specularPower) == (RWVK_MESH_ROWS - 1)*16, "Mesh uniform rows");

RwvkStream *rwvkStreamOpenV5(uint32_t capacity)
{
    // Keep padded record spans and header additions inside uint32_t.
    if (capacity < sizeof(Header) + 8 || capacity > INT32_MAX) return nullptr;
    auto *s = new(std::nothrow) RwvkStream();
    if (!s) return nullptr;
    s->storage = new(std::nothrow) unsigned char[capacity];
    if (!s->storage) { delete s; return nullptr; }
    s->capacity = capacity;
    s->epoch = 1;
    return s;
}

RwvkStreamResult rwvkStreamWrite(RwvkStream *s, bool index, const void *data, uint32_t size, RwvkStreamRef *out)
{
    RwvkStreamPart part = {data, size};
    return rwvkStreamWriteParts(s, index, &part, 1, out);
}

static RwvkStreamResult writeRecord(RwvkStream *s, uint32_t kind, const RwvkStreamPart *parts,
                                    uint32_t count, RwvkStreamRef *out)
{
    if (!s || !out || s->retired) return RWVK_STREAM_INVALID;
    // Only an explicitly empty client snapshot may have no payload.
    if (count ? !parts : (parts || kind >= RWVK_LAYOUT)) return RWVK_STREAM_INVALID;
    uint32_t size = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (!parts[i].data || !parts[i].bytes || parts[i].bytes > s->capacity - size) return RWVK_STREAM_INVALID;
        size += parts[i].bytes;
    }
    uint32_t span = sizeof(Header) + padded(size);
    if (span > s->capacity) return RWVK_STREAM_INVALID;
    uint32_t at = s->published.load(std::memory_order_relaxed);
    if (span > s->capacity - at) return RWVK_STREAM_FULL;
    Header h = {size, kind};
    auto *dst = s->storage + at;
    std::memcpy(dst, &h, sizeof(h));
    auto *cursor = dst + sizeof(h);
    for (uint32_t i = 0; i < count; ++i) {
        std::memcpy(cursor, parts[i].data, parts[i].bytes);
        cursor += parts[i].bytes;
    }
    if (kind < RWVK_LAYOUT && count > 1) ++s->stats.packed;
    // Index snapshots can be rounded up to a word without reading past the source.
    if (size & 7u) std::memset(dst + sizeof(h) + size, 0, padded(size) - size);
    *out = {at, s->epoch};
    if (kind >= RWVK_LAYOUT) ++s->stats.queued;
    else {
        if (kind) ++s->stats.indices;
        else ++s->stats.vertices;
        s->stats.bytes += size;
    }
    if (at + span > s->stats.peak) s->stats.peak = at + span;
    s->published.store(at + span, std::memory_order_release);
    return RWVK_STREAM_OK;
}

RwvkStreamResult rwvkStreamWriteParts(RwvkStream *s, bool index, const RwvkStreamPart *parts,
                                      uint32_t count, RwvkStreamRef *out)
{
    if (count > 4) return RWVK_STREAM_INVALID;
    return writeRecord(s, uint32_t(index), parts, count, out);
}

static const unsigned char *peek(RwvkStream *s, RwvkStreamRef ref, Header &h)
{
    if (!s || ref.epoch != s->epoch || ref.offset != s->read) return nullptr;
    const uint32_t end = s->published.load(std::memory_order_acquire);
    if (ref.offset >= end || end - ref.offset < sizeof(Header)) return nullptr;
    const auto *src = s->storage + ref.offset;
    std::memcpy(&h, src, sizeof(h));
    if (h.bytes > end - ref.offset - sizeof(h)) return nullptr;
    if (!h.bytes) {
        // A bound empty array is distinct from an unbound array. Its marker
        // must survive reset and cannot alias the next record's header.
        alignas(8) static const unsigned char empty[8] = {};
        return h.kind < RWVK_LAYOUT ? empty : nullptr;
    }
    return src + sizeof(h);
}

const void *rwvkStreamRead(RwvkStream *s, bool index, RwvkStreamRef ref, uint32_t *bytes)
{
    Header h;
    const auto *src = peek(s, ref, h);
    if (!src || !bytes || h.kind != uint32_t(index)) return nullptr;
    s->read += sizeof(h) + padded(h.bytes);
    ++s->stats.consumed;
    *bytes = h.bytes;
    return src;
}

namespace {
struct SelectionHeader { void *shader; uint32_t count, boneRows; };
struct ChangeHeader { uint32_t index, shape; };

uint32_t changeBytes(uint32_t shape)
{
    if (!shape) return 16;
    if (shape <= 4) return shape * 4;
    return shape == 9 || shape == 16 ? 64 : 0;
}

RwvkStreamResult queueShader(RwvkStream *s, const RwvkSelection &sel, RwvkStreamRef *out)
{
    if (!sel.shader || sel.count > RWVK_MAX_CHANGES || (sel.count && !sel.changes) ||
        (sel.boneRows && !sel.bones) || sel.boneRows > UINT32_MAX / 16) return RWVK_STREAM_INVALID;
    const SelectionHeader head = {sel.shader, sel.count, sel.boneRows};
    ChangeHeader changes[RWVK_MAX_CHANGES];
    RwvkStreamPart parts[2 + 2 * RWVK_MAX_CHANGES];
    uint32_t n = 0;
    parts[n++] = {&head, sizeof(head)};
    for (uint32_t i = 0; i < sel.count; ++i) {
        const auto &item = sel.changes[i];
        changes[i] = {item.index, item.shape};
        parts[n++] = {&changes[i], sizeof(ChangeHeader)};
        parts[n++] = {item.values, changeBytes(item.shape)};
    }
    if (sel.boneRows) parts[n++] = {sel.bones, sel.boneRows * 16};
    return writeRecord(s, RWVK_SHADER, parts, n, out);
}

bool applyChange(RwvkBlock &block, ChangeHeader item, const unsigned char *src)
{
    if (!item.shape) {
        if (!block.color) return false;
        std::memcpy(block.color, src, 16);
        return true;
    }
    const auto &map = item.shape <= 4 ? block.vectors : block.matrices;
    if (item.index >= map.count) return true;
    if (!map.offsets || !map.sizes) return false;
    const int offset = map.offsets[item.index];
    // A shader may omit this uniform or use a different type for this slot.
    if (offset < 0 || map.sizes[item.index] != int(item.shape)) return true;
    const uint32_t bytes = item.shape == 9 ? 48 : changeBytes(item.shape);
    if (!block.data || !block.dirty || uint32_t(offset) > block.bytes || bytes > block.bytes - offset) return false;
    auto *dst = block.data + offset;
    if (item.shape == 9) {
        // Three padded std140 columns, preserving each column's fourth component.
        for (unsigned col = 0; col < 3; ++col) std::memcpy(dst + col * 16, src + col * 16, 12);
    } else {
        if (item.shape <= 4 && !std::memcmp(dst, src, bytes)) return true;
        std::memcpy(dst, src, bytes);
    }
    *block.dirty = true;
    return true;
}

bool dispatchShader(const unsigned char *src, uint32_t size, const RwvkDispatch *target, bool &bones)
{
    if (!target->shader || size < sizeof(SelectionHeader)) return false;
    SelectionHeader head;
    std::memcpy(&head, src, sizeof(head));
    src += sizeof(head);
    size -= sizeof(head);
    if (!head.shader || head.count > RWVK_MAX_CHANGES || head.boneRows > size / 16) return false;
    RwvkBlock block = {};
    target->shader(head.shader, &block);
    for (uint32_t i = 0; i < head.count; ++i) {
        if (size < sizeof(ChangeHeader)) return false;
        ChangeHeader item;
        std::memcpy(&item, src, sizeof(item));
        src += sizeof(item);
        size -= sizeof(item);
        const uint32_t n = changeBytes(item.shape);
        if (!n || n > size || !applyChange(block, item, src)) return false;
        src += n;
        size -= n;
    }
    if (size != uint64_t(head.boneRows) * 16) return false;
    bones = head.boneRows != 0;
    if (bones && block.bonesOffset >= 0 && block.bonesCapacity) {
        uint32_t rows = head.boneRows < block.bonesCapacity ? head.boneRows : block.bonesCapacity;
        if (!block.data || !block.dirty || uint32_t(block.bonesOffset) > block.bytes ||
            rows * 16 > block.bytes - block.bonesOffset) return false;
        std::memcpy(block.data + block.bonesOffset, src, rows * 16);
        *block.dirty = true;
    }
    return true;
}
}

namespace {
struct BuildHeader { void *program; uint32_t flags, pixelBytes; };
struct MipHeader { void *texture; uint32_t level, bytes; };

template<class T> T unpack(const void *src)
{
    T value;
    std::memcpy(&value, src, sizeof(value));
    return value;
}

bool validSampler(const RwvkSampling &s)
{
    if (!s.texture) return false;
    switch (s.key) {
    case RWVK_WRAP: return s.a <= 1 && s.b <= 1;
    case RWVK_FILTER: return s.a <= 2;
    case RWVK_ANISO: return s.a <= 2;
    default: return false;
    }
}
}

bool rwvkStreamAdopt(RwvkStream *s, RwvkOwner kind, void *object, RwvkDestroy destroy, void *colour, bool built)
{
    if (!s || s->retired || !object || !destroy || kind >= RWVK_OWNER_COUNT ||
        (kind == RWVK_TARGET) != bool(colour) || (!built && kind != RWVK_PROGRAM) ||
        s->objects.count(object) || s->sampling.count(object)) return false;
    if (colour && (colour == object || s->objects.count(colour) || s->sampling.count(colour))) return false;
    s->objects.emplace(object, Owned{kind, destroy, colour});
    if (kind != RWVK_PROGRAM) s->sampling.emplace(colour ? colour : object, Sampling{});
    if (kind == RWVK_TARGET) s->targets.push_back(object);
    ++s->life.kind[kind].adopted;
    if (!built) ++s->life.failedBuilds;
    return true;
}

bool rwvkStreamRelease(RwvkStream *s, RwvkOwner kind, void *object)
{
    if (!s) return false;
    auto it = s->objects.find(object);
    if (it == s->objects.end() || it->second.kind != kind) return false;
    if (kind == RWVK_TARGET) {
        auto pos = std::find(s->targets.begin(), s->targets.end(), object);
        if (pos != s->targets.end()) s->targets.erase(pos);
    }
    const Owned entry = it->second;
    s->objects.erase(it);
    if (kind != RWVK_PROGRAM) {
        void *texture = entry.colour ? entry.colour : object;
        for (auto &slot : s->bound)
            if (slot == texture) slot = nullptr;
        s->sampling.erase(texture);
    }
    auto &life = s->life.kind[kind];
    if (s->retired) ++life.retired;
    else ++life.released;
    entry.destroy(object);
    return true;
}

static void retire(RwvkStream *s)
{
    s->retired = true;
    // Targets own their colour and may borrow depth. Destroy the wrappers
    // while the device, allocator and concrete destructors are still live.
    for (auto kind : {RWVK_TARGET, RWVK_IMAGE, RWVK_PROGRAM}) {
        // A destructor may release another entry. Never retain an iterator
        // across it, including the iterator to the following entry.
        for (;;) {
            auto it = s->objects.begin();
            while (it != s->objects.end() && it->second.kind != kind) ++it;
            if (it == s->objects.end()) break;
            rwvkStreamRelease(s, kind, it->first);
        }
    }
}

bool rwvkStreamRetire(RwvkStream *s, RwvkLifetimeStats *out)
{
    if (!s || rwvkStreamPending(s)) return false;
    retire(s);
    if (out) {
        *out = s->life;
        for (const auto &entry : s->objects) ++out->kind[entry.second.kind].pending;
    }
    return s->objects.empty() && s->sampling.empty() && s->targets.empty();
}

size_t rwvkStreamTargets(const RwvkStream *s, void *const **targets)
{
    const size_t count = s ? s->targets.size() : 0;
    if (targets) *targets = count ? s->targets.data() : nullptr;
    return count;
}

bool rwvkStreamSelectTexture(RwvkStream *s, uint32_t slot, void *texture)
{
    if (!s || s->retired || slot >= 3 || (texture && !s->sampling.count(texture))) return false;
    s->bound[slot] = texture;
    return true;
}

void *rwvkStreamTexture(const RwvkStream *s, uint32_t slot)
{
    return s && !s->retired && slot < 3 ? s->bound[slot] : nullptr;
}

bool rwvkStreamSampling(RwvkStream *s, const RwvkSampling *change)
{
    if (!s || !change || !validSampler(*change)) return false;
    auto it = s->sampling.find(change->texture);
    if (it == s->sampling.end()) return false;
    auto &state = it->second;
    switch (change->key) {
    case RWVK_WRAP: state.u = change->a; state.v = change->b; break;
    case RWVK_FILTER: state.filter = change->a; break;
    case RWVK_ANISO: state.aniso = change->a; break;
    }
    return true;
}

bool rwvkStreamSamplerInfo(const RwvkStream *s, const void *texture, bool anisotropy, float limit,
                           uint32_t *key, VkSamplerCreateInfo *info)
{
    if (!s || !key || !info || s->retired || (anisotropy && !(limit >= 1.f))) return false;
    Sampling v;
    if (texture) {
        auto it = s->sampling.find(texture);
        if (it == s->sampling.end()) return false;
        v = it->second;
    }
    *key = v.u | (v.v << 1) | (v.filter << 2) | (v.aniso << 4);
    *info = {};
    info->sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info->magFilter = info->minFilter = VK_FILTER_LINEAR;
    info->mipmapMode = v.filter == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info->maxLod = v.filter ? VK_LOD_CLAMP_NONE : 0.f;
    info->addressModeU = v.u ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info->addressModeV = v.v ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info->addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (anisotropy && v.aniso != 2) {
        info->anisotropyEnable = VK_TRUE;
        const float requested = v.aniso ? 4.f : 2.f;
        info->maxAnisotropy = requested < limit ? requested : limit;
    }
    return true;
}

struct ScreenHeader { uint32_t primitive, flags, vertices, indices; RwvkScreenBlock block; };

static uint64_t screenBytes(const ScreenHeader &h)
{
    return sizeof(h) + uint64_t(h.vertices)*RWVK_SCREEN_VERTEX + uint64_t(h.indices)*2;
}

static bool validScreen(const ScreenHeader &h)
{
    return h.primitive >= 1 && h.primitive <= 5 && h.flags < RWVK_SCREEN_VARIANTS && h.vertices &&
           screenBytes(h) <= INT32_MAX;
}

// The changed rows of the block, the bone rows and the client arrays follow in this order.
struct MeshHeader {
    void *geometry;
    uint64_t rows;
    uint32_t primitive, flags, vertices, indices, boneRows;
    RwvkMeshLayout layout;
};

static uint64_t meshBytes(const MeshHeader &h)
{
    uint64_t rows = h.boneRows, bytes = sizeof(h);
    for (uint64_t bits = h.rows; bits; bits &= bits - 1) ++rows;
    if (!h.geometry) bytes += uint64_t(h.vertices)*h.layout.stride + uint64_t(h.indices)*2;
    return bytes + rows*16;
}

static bool validMesh(const MeshHeader &h)
{
    const uint32_t inputs = h.flags & RWVK_MESH_SKIN ? RWVK_MESH_SKIN_INPUTS : RWVK_MESH_INPUTS;
    if (h.primitive < 1 || h.primitive > 5 || !rwvkMeshFlagsValid(h.flags) || !h.vertices || !h.layout.stride ||
        h.layout.stride > 256 || !(h.layout.mask & 1) || h.layout.mask & ~inputs || h.rows >> RWVK_MESH_ROWS ||
        h.boneRows > RWVK_MESH_BONE_ROWS || h.boneRows % 3) return false;
    const uint32_t skin = 1u << RWVK_IN_WEIGHTS | 1u << RWVK_IN_BONES;
    if (h.flags & RWVK_MESH_SKIN && (h.layout.mask & skin) != skin) return false;
    for (uint32_t i = 0; i < RWVK_IN_COUNT; ++i)
        if (h.layout.mask & (1u << i) && (!h.layout.inputs[i].format || h.layout.inputs[i].offset >= h.layout.stride))
            return false;
    return meshBytes(h) <= INT32_MAX;
}

static RwvkStreamResult queueMesh(RwvkStream *s, const RwvkMesh &v, RwvkStreamRef *out)
{
    if (!s || !v.block || (!v.geometry && (!v.vertices || (v.indices != nullptr) != (v.indexCount != 0))))
        return RWVK_STREAM_INVALID;
    const bool palette = v.flags & RWVK_MESH_SKIN && v.paletteSerial != s->sentPalette;
    MeshHeader head = {v.geometry, 0, v.primitive, v.flags, v.vertexCount, v.indexCount, palette ? v.boneRows : 0,
                       v.layout};
    if (palette && (!v.bones || !v.boneRows)) return RWVK_STREAM_INVALID;
    float changed[RWVK_MESH_ROWS][4];
    uint32_t n = 0;
    const auto *next = reinterpret_cast<const unsigned char *>(v.block);
    const auto *last = reinterpret_cast<const unsigned char *>(&s->sent);
    for (uint32_t row = 0; row < RWVK_MESH_ROWS; ++row)
        if (std::memcmp(next + row*16, last + row*16, 16)) {
            std::memcpy(changed[n++], next + row*16, 16);
            head.rows |= uint64_t(1) << row;
        }
    if (!validMesh(head)) return RWVK_STREAM_INVALID;
    RwvkStreamPart parts[5];
    uint32_t count = 0;
    parts[count++] = {&head, sizeof(head)};
    if (n) parts[count++] = {changed, n*16};
    if (head.boneRows) parts[count++] = {v.bones, head.boneRows*16};
    if (!v.geometry) {
        parts[count++] = {v.vertices, v.vertexCount*v.layout.stride};
        if (v.indexCount) parts[count++] = {v.indices, v.indexCount*2};
    }
    const auto result = writeRecord(s, RWVK_MESH, parts, count, out);
    if (result == RWVK_STREAM_OK) {
        s->sent = *v.block;
        if (palette) s->sentPalette = v.paletteSerial;
    }
    return result;
}

static bool dispatchMesh(RwvkStream *s, const RwvkDispatch *target, const unsigned char *src, uint32_t bytes)
{
    if (!target->mesh || bytes < sizeof(MeshHeader)) return false;
    const auto h = unpack<MeshHeader>(src);
    if (!validMesh(h) || meshBytes(h) != bytes) return false;
    src += sizeof(h);
    auto *block = reinterpret_cast<unsigned char *>(&s->mesh.block);
    for (uint32_t row = 0; row < RWVK_MESH_ROWS; ++row)
        if (h.rows >> row & 1) {
            std::memcpy(block + row*16, src, 16);
            src += 16;
            ++s->stats.meshRows;
        }
    if (h.boneRows) {
        std::memcpy(s->mesh.bones, src, h.boneRows*16);
        src += h.boneRows*16;
        ++s->stats.palettes;
    }
    RwvkMesh draw = {};
    draw.primitive = h.primitive;
    draw.flags = h.flags;
    draw.vertexCount = h.vertices;
    draw.indexCount = h.indices;
    draw.geometry = h.geometry;
    if (!h.geometry) {
        draw.vertices = src;
        // The stride may be odd, so only copy from this pointer.
        if (h.indices) draw.indices = reinterpret_cast<const uint16_t *>(src + size_t(h.vertices)*h.layout.stride);
    }
    draw.layout = h.layout;
    draw.block = &s->mesh.block;
    draw.bones = s->mesh.bones[0];
    draw.boneRows = RWVK_MESH_BONE_ROWS;
    target->mesh(&draw, (h.rows ? RWVK_MESH_BLOCK_CHANGED : 0) | (h.boneRows ? RWVK_MESH_BONES_CHANGED : 0));
    ++s->stats.meshes;
    s->stats.meshBytes += bytes;
    return true;
}

struct GeometryHeader { void *handle; uint32_t vertexBytes, indexBytes; };

static uint32_t commandSize(uint32_t kind)
{
    switch (kind) {
    case RWVK_BUILD: return sizeof(RwvkBuild);
    case RWVK_SET_SAMPLER: return sizeof(RwvkSampling);
    case RWVK_MIP:
    case RWVK_BORROW_MIP: return sizeof(RwvkMip);
    case RWVK_COPY_BACK: return sizeof(RwvkBlitRect);
    case RWVK_VIEWPORT: return sizeof(RwvkViewport);
    case RWVK_CLEAR: return sizeof(RwvkClear);
    case RWVK_READBACK: return sizeof(RwvkReadback);
    case RWVK_START:
    case RWVK_PRESENT: return sizeof(uint32_t);
    case RWVK_DELETE_PROGRAM:
    case RWVK_INIT_TEXTURE:
    case RWVK_DELETE_TEXTURE:
    case RWVK_CREATE_TARGET:
    case RWVK_DELETE_TARGET:
    case RWVK_SELECT_TARGET: return sizeof(void *);
    case RWVK_LAYOUT: return sizeof(RwvkLayout);
    case RWVK_DRAW:
    case RWVK_INDEXED: return sizeof(RwvkDraw);
    case RWVK_TEXTURE: return sizeof(RwvkTextureBinding);
    case RWVK_SHADER: return sizeof(RwvkSelection);
    case RWVK_UPLOAD_VERTEX:
    case RWVK_UPLOAD_INDEX: return sizeof(RwvkUpload);
    case RWVK_SCREEN: return sizeof(RwvkScreen);
    case RWVK_MESH: return sizeof(RwvkMesh);
    case RWVK_PREPARE_MESH: return sizeof(uint32_t);
    case RWVK_GEOMETRY: return sizeof(RwvkGeometry);
    case RWVK_RELEASE_GEOMETRY: return sizeof(void *);
    case RWVK_STATE: return sizeof(RwvkStateChange);
    case RWVK_BIND_VERTEX:
    case RWVK_BIND_INDEX:
    case RWVK_RELEASE_VERTEX:
    case RWVK_RELEASE_INDEX: return sizeof(void *);
    default: return 0;
    }
}

RwvkStreamResult rwvkStreamEnqueue(RwvkStream *s, RwvkOp op, const void *data, uint32_t size,
                                   RwvkStreamRef *out)
{
    if (!data || !size || size != commandSize(op)) return RWVK_STREAM_INVALID;
    switch (op) {
    case RWVK_BUILD: {
        const auto b = unpack<RwvkBuild>(data);
        if (!b.program || !b.pixel || !b.vertex) return RWVK_STREAM_INVALID;
        const size_t np = std::strlen(b.pixel), nv = std::strlen(b.vertex);
        if (np >= UINT32_MAX || nv >= UINT32_MAX) return RWVK_STREAM_INVALID;
        const BuildHeader head = {b.program, b.flags, uint32_t(np + 1)};
        const RwvkStreamPart parts[] = {{&head, sizeof(head)}, {b.pixel, head.pixelBytes}, {b.vertex, uint32_t(nv + 1)}};
        return writeRecord(s, op, parts, 3, out);
    }
    case RWVK_BORROW_MIP:
    case RWVK_MIP: {
        const auto m = unpack<RwvkMip>(data);
        if (!m.texture || !m.data || !m.bytes) return RWVK_STREAM_INVALID;
        if (op == RWVK_BORROW_MIP) break;
        const MipHeader head = {m.texture, m.level, m.bytes};
        const RwvkStreamPart parts[] = {{&head, sizeof(head)}, {m.data, m.bytes}};
        return writeRecord(s, op, parts, 2, out);
    }
    case RWVK_SET_SAMPLER:
        if (!validSampler(unpack<RwvkSampling>(data))) return RWVK_STREAM_INVALID;
        break;
    case RWVK_COPY_BACK:
        if (!unpack<RwvkBlitRect>(data).texture) return RWVK_STREAM_INVALID;
        break;
    case RWVK_CLEAR: {
        const auto clear = unpack<RwvkClear>(data);
        const auto *r = clear.rect;
        if ((r[0] || r[1] || r[2] || r[3]) && (r[0] < 0 || r[1] < 0 || r[2] <= 0 || r[3] <= 0))
            return RWVK_STREAM_INVALID;
        break;
    }
    case RWVK_READBACK:
        if (!unpack<RwvkReadback>(data).pixels) return RWVK_STREAM_INVALID;
        break;
    case RWVK_DELETE_PROGRAM:
    case RWVK_INIT_TEXTURE:
    case RWVK_DELETE_TEXTURE:
    case RWVK_CREATE_TARGET:
    case RWVK_DELETE_TARGET:
        if (!unpack<void *>(data)) return RWVK_STREAM_INVALID;
        break;
    default: break;
    }
    if (op == RWVK_UPLOAD_VERTEX || op == RWVK_UPLOAD_INDEX) {
        RwvkUpload upload;
        std::memcpy(&upload, data, sizeof(upload));
        if (!upload.handle) return RWVK_STREAM_INVALID;
        const RwvkStreamPart parts[] = {{&upload.handle, sizeof(upload.handle)}, {upload.data, upload.bytes}};
        return writeRecord(s, op, parts, 2, out);
    }
    if (op == RWVK_SCREEN) {
        const auto v = unpack<RwvkScreen>(data);
        const ScreenHeader head = {v.primitive, v.flags, v.vertexCount, v.indexCount, v.block};
        if (!validScreen(head) || !v.vertices || (v.indices != nullptr) != (v.indexCount != 0))
            return RWVK_STREAM_INVALID;
        const RwvkStreamPart parts[] = {{&head, sizeof(head)}, {v.vertices, v.vertexCount*RWVK_SCREEN_VERTEX},
                                        {v.indices, v.indexCount*2}};
        return writeRecord(s, op, parts, v.indexCount ? 3 : 2, out);
    }
    if (op == RWVK_PREPARE_MESH && !rwvkMeshFlagsValid(unpack<uint32_t>(data))) return RWVK_STREAM_INVALID;
    if (op == RWVK_MESH) return queueMesh(s, unpack<RwvkMesh>(data), out);
    if (op == RWVK_GEOMETRY) {
        const auto g = unpack<RwvkGeometry>(data);
        const GeometryHeader head = {g.handle, g.vertexBytes, g.indexBytes};
        if (!g.handle || !g.vertices || !g.vertexBytes || (g.indices != nullptr) != (g.indexBytes != 0) ||
            g.indexBytes & 1 || g.indexBytes > UINT32_MAX - g.vertexBytes) return RWVK_STREAM_INVALID;
        const RwvkStreamPart parts[] = {{&head, sizeof(head)}, {g.vertices, g.vertexBytes}, {g.indices, g.indexBytes}};
        return writeRecord(s, op, parts, g.indexBytes ? 3 : 2, out);
    }
    if (op == RWVK_SHADER) {
        RwvkSelection sel;
        std::memcpy(&sel, data, sizeof(sel));
        return queueShader(s, sel, out);
    }
    if (op == RWVK_STATE) {
        RwvkStateChange change;
        std::memcpy(&change, data, sizeof(change));
        if (change.key > RWVK_COLOR_MASK) return RWVK_STREAM_INVALID;
    } else if (op == RWVK_RELEASE_VERTEX || op == RWVK_RELEASE_INDEX || op == RWVK_RELEASE_GEOMETRY) {
        void *handle;
        std::memcpy(&handle, data, sizeof(handle));
        if (!handle) return RWVK_STREAM_INVALID;
    } else if (op == RWVK_LAYOUT) {
        RwvkLayout layout;
        std::memcpy(&layout, data, sizeof(layout));
        if (layout.enabled & ~255u) return RWVK_STREAM_INVALID;
    } else if (op == RWVK_DRAW || op == RWVK_INDEXED) {
        RwvkDraw draw;
        std::memcpy(&draw, data, sizeof(draw));
        if (draw.mode > 10 || (op == RWVK_DRAW && draw.offset > UINT32_MAX)) return RWVK_STREAM_INVALID;
    }
    const RwvkStreamPart part = {data, size};
    return writeRecord(s, op, &part, 1, out);
}

static VkBlendFactor blendFactor(uint32_t value)
{
    static const VkBlendFactor table[] = {
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_DST_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR
    };
    return value < sizeof(table) / sizeof(table[0]) ? table[value] : VK_BLEND_FACTOR_ZERO;
}

static VkStencilOp stencilOp(uint32_t value)
{
    return value <= 7 ? VkStencilOp(value) : VK_STENCIL_OP_KEEP;
}

static bool applyState(const RwvkDispatch *target, const RwvkStateChange &v)
{
    if (!target->state || v.key > RWVK_COLOR_MASK) return false;
    if (v.key == RWVK_ALPHA_TEST) return true; // Shader uniform, no fixed-function test.
    const bool dynamic = v.key != RWVK_BLEND && v.key != RWVK_BLEND_FUNC && v.key != RWVK_COLOR_MASK;
    auto *s = target->state(dynamic);
    if (!s) return false;
    const auto compare = v.a <= 7 ? VkCompareOp(v.a) : VK_COMPARE_OP_ALWAYS;
    switch (v.key) {
    case RWVK_DEPTH_TEST: s->depthTest = v.a != 0; break;
    case RWVK_DEPTH_WRITE: s->depthWrite = v.a != 0; break;
    case RWVK_BLEND: s->blend = v.a != 0; break;
    case RWVK_BLEND_FUNC:
        s->srcAlpha = s->src = blendFactor(v.a);
        s->dstAlpha = s->dst = blendFactor(v.b);
        // Preserve additive alpha for the PC multiplicative colour blend.
        if (s->src == VK_BLEND_FACTOR_ZERO && s->dst == VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR)
            s->srcAlpha = s->dstAlpha = VK_BLEND_FACTOR_ONE;
        break;
    case RWVK_DEPTH_FUNC: s->depthOp = compare; break;
    case RWVK_STENCIL: s->stencil = v.a != 0; break;
    case RWVK_STENCIL_FUNC:
        s->stencilOp = compare;
        s->stencilRef = v.b;
        s->stencilMask = v.c;
        break;
    case RWVK_STENCIL_OP:
        s->fail = stencilOp(v.a);
        s->depthFail = stencilOp(v.b);
        s->pass = stencilOp(v.c);
        break;
    case RWVK_STENCIL_WRITE_MASK: s->stencilWriteMask = v.a; break;
    case RWVK_CULL: s->cullMode = v.a; break;
    case RWVK_DISABLE_CULL: s->cullDisabled = v.a != 0; break;
    case RWVK_DEPTH_BIAS: s->depthBias = v.a != 0; break;
    case RWVK_WINDING: s->winding = v.a; break;
    case RWVK_COLOR_MASK: s->colorWriteMask = v.a & 15u; break;
    default: return false;
    }
    return true;
}

static bool dispatchResource(RwvkStream *s, const RwvkResourceDispatch &r, const unsigned char *src, Header h)
{
    auto &stats = s->stats;
    switch (h.kind) {
    case RWVK_BUILD: {
        if (!r.build || h.bytes <= sizeof(BuildHeader)) return false;
        const auto b = unpack<BuildHeader>(src);
        const char *pixel = reinterpret_cast<const char *>(src + sizeof(b));
        const uint32_t n = h.bytes - sizeof(b);
        if (!b.pixelBytes || b.pixelBytes >= n || pixel[b.pixelBytes - 1] || pixel[n - 1]) return false;
        const RwvkBuild build = {b.program, pixel, pixel + b.pixelBytes, b.flags};
        r.build(&build);
        ++stats.builds;
        break;
    }
    case RWVK_MIP:
    case RWVK_BORROW_MIP: {
        if (!r.mip) return false;
        RwvkMip m;
        if (h.kind == RWVK_MIP) {
            if (h.bytes <= sizeof(MipHeader)) return false;
            const auto head = unpack<MipHeader>(src);
            if (head.bytes != h.bytes - sizeof(head)) return false;
            m = {head.texture, src + sizeof(head), head.level, head.bytes};
        } else {
            m = unpack<RwvkMip>(src);
            ++stats.borrowedMips;
        }
        r.mip(&m);
        ++stats.mips;
        stats.mipBytes += m.bytes;
        break;
    }
    case RWVK_DELETE_PROGRAM: {
        if (!rwvkStreamRelease(s, RWVK_PROGRAM, unpack<void *>(src))) return false;
        ++stats.shaderReleases;
        break;
    }
    case RWVK_INIT_TEXTURE: {
        if (!r.initTexture) return false;
        r.initTexture(unpack<void *>(src));
        ++stats.textureCreates;
        break;
    }
    case RWVK_DELETE_TEXTURE: {
        if (!rwvkStreamRelease(s, RWVK_IMAGE, unpack<void *>(src))) return false;
        ++stats.textureReleases;
        break;
    }
    case RWVK_CREATE_TARGET: {
        if (!r.createTarget) return false;
        r.createTarget(unpack<void *>(src));
        ++stats.targetCreates;
        break;
    }
    case RWVK_DELETE_TARGET: {
        if (!rwvkStreamRelease(s, RWVK_TARGET, unpack<void *>(src))) return false;
        ++stats.targetReleases;
        break;
    }
    case RWVK_SELECT_TARGET: {
        if (!r.selectTarget) return false;
        r.selectTarget(unpack<void *>(src));
        ++stats.targetBinds;
        break;
    }
    case RWVK_SET_SAMPLER: {
        const auto value = unpack<RwvkSampling>(src);
        if (!rwvkStreamSampling(s, &value)) return false;
        ++stats.samplers;
        break;
    }
    case RWVK_COPY_BACK: {
        if (!r.copyBack) return false;
        const auto value = unpack<RwvkBlitRect>(src);
        r.copyBack(&value);
        ++stats.copies;
        break;
    }
    case RWVK_VIEWPORT: {
        if (!r.viewport) return false;
        const auto value = unpack<RwvkViewport>(src);
        r.viewport(&value);
        ++stats.views;
        break;
    }
    case RWVK_CLEAR: {
        if (!r.clear) return false;
        const auto value = unpack<RwvkClear>(src);
        r.clear(&value);
        ++stats.clears;
        break;
    }
    case RWVK_READBACK: {
        if (!r.readback) return false;
        const auto value = unpack<RwvkReadback>(src);
        r.readback(&value);
        ++stats.readbacks;
        break;
    }
    case RWVK_START: {
        if (!r.start) return false;
        r.start();
        ++stats.starts;
        break;
    }
    case RWVK_PRESENT: {
        if (!r.present) return false;
        r.present();
        ++stats.swaps;
        break;
    }
    default: return false;
    }
    return true;
}

static bool dispatchCommand(RwvkStream *s, const RwvkDispatch *target, const unsigned char *src, Header h)
{
    switch (h.kind) {
    case RWVK_UPLOAD_VERTEX:
    case RWVK_UPLOAD_INDEX: {
        void *handle;
        if (!target->upload || h.bytes <= sizeof(handle)) return false;
        std::memcpy(&handle, src, sizeof(handle));
        const bool index = h.kind == RWVK_UPLOAD_INDEX;
        uint32_t bytes = h.bytes - sizeof(handle);
        // writeRecord pads to eight bytes, so the last partial index word is
        // in bounds without reading any padding from the original allocation.
        if (index) bytes = (bytes + 3u) & ~3u;
        if (!handle || !target->upload(handle, src + sizeof(handle), bytes, index)) return false;
        if (index) ++s->stats.indexUploads;
        else ++s->stats.vertexUploads;
        s->stats.uploadBytes += bytes;
        break;
    }
    case RWVK_STATE: {
        RwvkStateChange change;
        std::memcpy(&change, src, sizeof(change));
        if (!applyState(target, change)) return false;
        ++s->stats.states;
        break;
    }
    case RWVK_BIND_VERTEX:
    case RWVK_BIND_INDEX:
    case RWVK_RELEASE_VERTEX:
    case RWVK_RELEASE_INDEX: {
        void *handle;
        std::memcpy(&handle, src, sizeof(handle));
        if (h.kind == RWVK_BIND_VERTEX || h.kind == RWVK_BIND_INDEX) {
            if (!target->bind) return false;
            target->bind(handle, h.kind == RWVK_BIND_INDEX);
            ++s->stats.bindings;
        } else {
            if (!handle || !target->release) return false;
            target->release(handle, h.kind == RWVK_RELEASE_INDEX);
            ++s->stats.releases;
        }
        break;
    }
    case RWVK_LAYOUT: {
        if (!target->layout) return false;
        RwvkLayout next;
        std::memcpy(&next, src, sizeof(next));
        uint32_t changed = next.force ? next.enabled : next.enabled & ~s->layout.enabled;
        for (unsigned i = 0; i < 8; ++i) {
            const uint32_t bit = 1u << i;
            if ((next.enabled & bit) && !(changed & bit) &&
                std::memcmp(&next.attributes[i], &s->layout.attributes[i], sizeof(RwvkElement)))
                changed |= bit;
        }
        s->layout = next;
        target->layout(&s->layout, changed);
        ++s->stats.layouts;
        break;
    }
    case RWVK_DRAW:
    case RWVK_INDEXED: {
        if (!target->draw) return false;
        RwvkDraw draw;
        std::memcpy(&draw, src, sizeof(draw));
        target->draw(&draw, h.kind == RWVK_INDEXED);
        if (h.kind == RWVK_INDEXED) ++s->stats.indexed;
        else ++s->stats.draws;
        break;
    }
    case RWVK_SHADER: {
        bool bones = false;
        if (!dispatchShader(src, h.bytes, target, bones)) return false;
        ++s->stats.shaders;
        if (bones) ++s->stats.boneSets;
        break;
    }
    case RWVK_SCREEN: {
        if (!target->screen || h.bytes < sizeof(ScreenHeader)) return false;
        const auto v = unpack<ScreenHeader>(src);
        if (!validScreen(v) || screenBytes(v) != h.bytes) return false;
        const unsigned char *vertices = src + sizeof(v);
        const RwvkScreen draw = {v.primitive, v.flags, v.vertices, v.indices, vertices,
                                 v.indices ? vertices + size_t(v.vertices)*RWVK_SCREEN_VERTEX : nullptr, v.block};
        target->screen(&draw);
        ++s->stats.screens;
        s->stats.screenBytes += h.bytes;
        break;
    }
    case RWVK_MESH: return dispatchMesh(s, target, src, h.bytes);
    case RWVK_PREPARE_MESH: {
        const auto flags = unpack<uint32_t>(src);
        if (!target->prepareMesh || !rwvkMeshFlagsValid(flags)) return false;
        target->prepareMesh(flags);
        ++s->stats.prepares;
        break;
    }
    case RWVK_GEOMETRY: {
        if (!target->geometry || h.bytes <= sizeof(GeometryHeader)) return false;
        const auto v = unpack<GeometryHeader>(src);
        if (uint64_t(v.vertexBytes) + v.indexBytes + sizeof(v) != h.bytes) return false;
        src += sizeof(v);
        const RwvkGeometry g = {v.handle, src, v.indexBytes ? src + v.vertexBytes : nullptr, v.vertexBytes, v.indexBytes};
        if (!target->geometry(&g)) return false;
        ++s->stats.geometries;
        s->stats.uploadBytes += uint64_t(v.vertexBytes) + v.indexBytes;
        break;
    }
    case RWVK_RELEASE_GEOMETRY: {
        void *handle = unpack<void *>(src);
        if (!handle || !target->releaseGeometry) return false;
        target->releaseGeometry(handle);
        ++s->stats.geometryReleases;
        break;
    }
    case RWVK_TEXTURE: {
        if (!target->texture) return false;
        RwvkTextureBinding binding;
        std::memcpy(&binding, src, sizeof(binding));
        target->texture(&binding);
        ++s->stats.textures;
        break;
    }
    default: return false;
    }
    return true;
}

bool rwvkStreamDispatch(RwvkStream *s, RwvkStreamRef ref, const RwvkDispatch *target)
{
    Header h;
    const auto *src = peek(s, ref, h);
    if (!src || !target || s->retired) return false;
    if (h.kind < RWVK_LAYOUT) {
        if (!target->client) return false;
        target->client(src, h.bytes, h.kind == 1);
        ++s->stats.consumed;
    } else {
        const bool variable = h.kind == RWVK_SHADER || h.kind == RWVK_BUILD || h.kind == RWVK_MIP ||
                              h.kind == RWVK_UPLOAD_VERTEX || h.kind == RWVK_UPLOAD_INDEX ||
                              h.kind == RWVK_SCREEN || h.kind == RWVK_MESH || h.kind == RWVK_GEOMETRY;
        if (!variable && h.bytes != commandSize(h.kind)) return false;
        if (h.kind >= RWVK_BUILD) {
            if (!target->resources || !dispatchResource(s, *target->resources, src, h)) return false;
        } else if (!dispatchCommand(s, target, src, h)) return false;
    }
    s->read += sizeof(h) + padded(h.bytes);
    return true;
}

bool rwvkStreamPending(const RwvkStream *s)
{
    return s && s->read != s->published.load(std::memory_order_acquire);
}

bool rwvkStreamDrain(RwvkStream *s, const RwvkDispatch *target)
{
    if (!s || !target) return false;
    while (rwvkStreamPending(s)) {
        if (!rwvkStreamDispatch(s, {s->read, s->epoch}, target)) return false;
    }
    return true;
}

bool rwvkStreamReset(RwvkStream *s)
{
    if (!s || s->read != s->published.load(std::memory_order_acquire)) return false;
    if (s->read) {
        s->read = 0;
        s->published.store(0, std::memory_order_relaxed);
        ++s->epoch;
        ++s->stats.resets;
    }
    return true;
}

void rwvkStreamClose(RwvkStream *s, RwvkStreamStats *out)
{
    if (!s) return;
    retire(s);
    if (out) *out = s->stats;
    delete[] s->storage;
    delete s;
}
