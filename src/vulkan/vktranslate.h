#pragma once
#include <stdint.h>
#include <stddef.h>

// All strings are borrowed only for the duration of a callback. No STL objects
// or allocator ownership cross the boundary between the renderer and the host.
struct RwvkTranslation {
    void *user;
    void (*field)(void *, const char *, const char *, uint32_t, uint32_t);
    void (*stages)(void *, const char *, const char *, uint32_t, uint32_t, uint32_t);
};
extern "C" __attribute__((visibility("default"))) bool rwvkTranslate(
    const char *vertex, const char *fragment, const RwvkTranslation *output);

// The caller supplies names in queue ID order and one output pair per name.
// Absent or incompatible slots return (-1, 0). No outputs change on failure.
struct RwvkBindingSlots {
    const char *const *names;
    int *offsets, *sizes;
    uint32_t count;
};
struct RwvkBindings {
    RwvkBindingSlots vectors, matrices;
    int bonesOffset;
    uint32_t bonesCapacity, paddedBytes;
};
// A bound translation can omit the individual field callback.
extern "C" __attribute__((visibility("default"))) bool rwvkTranslateBound(
    const char *vertex, const char *fragment, const RwvkTranslation *output, RwvkBindings *bindings);

// The result is borrowed until the receiver returns. Length is in words.
typedef bool (*RwvkSpirv)(void *, const uint32_t *, size_t);
extern "C" __attribute__((visibility("default"))) bool rwvkCompile(
    const char *source, bool vertex, RwvkSpirv receive, void *context);
