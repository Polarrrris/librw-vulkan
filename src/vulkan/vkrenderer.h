// A whole renderer for a game with an engine of its own: the device and window, textures and targets, the pipelines
// and their list on disk, the render thread and the swap. The game sends it commands (vkstream.h) and gives it what
// it needs in a RwvkHost. All of it is below hosted/; the device is one for the process.
//
// Images keep OpenGL's row order: the first row is the bottom one, viewports and rectangles count from it.
#pragma once
#include "vkstream.h"
#include <vulkan/vulkan.h>

#define RWVK_RENDERER_API __attribute__((visibility("default")))

// ---- What the game gives ----

// The picture of a PlayStation 2, for what's drawn between rwvkBeginPicture and rwvkEndPicture.
struct RwvkPs2 {
    bool enabled;            // The back buffer then has one sample and 8 bits, and the swap no FXAA.
    uint32_t width, height;  // What the scene is drawn at. 0: the back buffer's size.
    bool flicker;            // Neighbouring lines blended, as the video output does.
    bool colors16;           // A dithered 16-bit frame buffer.
    bool hard;               // Scaled up without smoothing.
    bool alphaTest;          // Pixels below the test's reference are drawn, and only leave the depth alone.
    float aspect;            // The picture's shape, with black around it. 0: it fills the back buffer.
};
// The swap's and the back buffer's settings. Asked for on either thread.
struct RwvkSettings {
    uint32_t width, height;       // The back buffer's, whatever the window's size is.
    uint32_t samples;             // One of those that sampleCounts gave.
    bool fxaa, smoothGradients;   // Smooth: 16-bit targets where there are any, and a dithered swap.
    bool vsync, mailbox;
    // A paced swap waits until its frame is on screen, and says so with presentShown. With lag it waits for the
    // frame before it. The limit in frames a second goes with it, 0 for none.
    bool paced, lag;
    int limit;
    RwvkPs2 ps2;
};
enum RwvkWait { RWVK_WAIT_FLUSH, RWVK_WAIT_FINISH, RWVK_WAIT_PIPELINE };

struct RwvkHost {
    const char *application;
    bool trace;                   // Says on stderr what it does.
    bool rate;                    // Prints once a second what the game's thread waited for, and calls waited for it.
    bool worker;                  // False: every command runs on the caller, before its call returns.
    bool windowScreenshots;       // Of the window as presented, not of the back buffer.
    int device;                   // Its number, or -1 for the first that will do.
    int staging;                  // Static buffers: 1 copied, 0 written in place, -1 as the device's memory is.
    const char *missing;          // NULL, or for tests what the devices are taken not to have, separated by commas.
    const char *softwareHelp;     // Ends the message about a software renderer.
    // The pipelines of a machine without a list of its own, and the first line of the list's file. Another first line
    // makes the old files void.
    const char *listHeader;
    const char *const *pipelines;
    uint32_t pipelineCount;

    // The window, on the thread that opens the renderer, and windowSize on the render thread too.
    bool (*instanceExtensions)(unsigned *count, const char **names); // No names: only their count.
    bool (*createSurface)(VkInstance, VkSurfaceKHR *);
    void (*windowSize)(int *width, int *height);
    const char *(*deviceExtension)();   // One that the window's swapchain wants, or NULL,
    const void *(*swapchainNext)();     // and what the swapchain's info chains if the device has it.
    void (*keepAlive)();                // During a long wait of the game's thread.

    const char *(*cacheFolder)();       // For the pipelines, or NULL to keep nothing.
    void (*failed)(const char *reason); // The renderer didn't open.
    void (*description)(const char *text);
    void (*waiting)(const char *what);  // For a watchdog: this thread waits for that, or with NULL no longer.
    void (*waited)(RwvkWait, unsigned long long nanoseconds);

    void (*settings)(RwvkSettings *);
    void (*sampleCounts)(unsigned mask);                                // What the device has,
    void (*smoothGradients)(bool highPrecision, const char *missing);   // and whether 16-bit targets, or why not.
    void (*presentWait)(bool);          // Whether paced swaps work. It may change with the window.
    void (*presentShown)(bool seen, bool timed, unsigned long long at); // Once for every paced swap.
    // Both return a number that changes with the ramp: 256 RGB entries, and 256x2 RGBA texels with the high bytes in
    // the first row and the low ones in the second.
    unsigned (*gammaRamp)(unsigned char *table, bool *identity);
    unsigned (*gammaRamp16)(unsigned char *texels);
    bool (*screenshotName)(int frame, char *name, unsigned size);       // False: none of this frame.
    void (*writeScreenshot)(const char *name, int frame, const char *what, int width, int height,
                            const unsigned char *pixels);               // RGBA, the bottom row first.
};

// ---- Textures and targets ----

struct RwvkTrackedImage {
    VkImage image;
    VkImageView view;
    VkFormat format;
    VkImageAspectFlags aspect;
    VkImageLayout layout;
    uint32_t width, height, mips;
    bool drawnTo;      // Since the last barrier: sampling it needs one.
    bool sampled;      // Since it was last drawn to: drawing waits for those reads.
    uint32_t recorded; // The last frame whose commands use it.
};

// vkmaterial.h's numbers.
enum RwvkTextureFormat {
    RWVK_RGBA8 = 0, RWVK_TARGET_COLOR = 2, RWVK_DXT1 = 7, RWVK_DXT1A = 8, RWVK_DXT3 = 9, RWVK_DXT5 = 10
};
enum RwvkTextureFilter { RWVK_BASE_LEVEL, RWVK_NEAREST_LEVEL, RWVK_LINEAR_LEVELS };
enum RwvkTextureAniso { RWVK_ANISO_2, RWVK_ANISO_4, RWVK_ANISO_OFF };

struct RwvkTexture {
    RwvkTextureFormat format;
    uint32_t width, height;
    bool mips, repeatU, repeatV;
    RwvkTextureFilter filter;
    RwvkTextureAniso aniso;
    // The render thread's.
    uint32_t convert; // vkmaterial.h's RWVK_EXPAND...
    RwvkTrackedImage image;
};
struct RwvkTarget {
    RwvkTrackedImage depth; // First: the stream tells a target from its color by the address.
    RwvkTexture color;      // Sampled with an alpha of one, and never uploaded to.
};
enum { RWVK_CLEAR_COLOR = 1, RWVK_CLEAR_DEPTH = 2, RWVK_CLEAR_STENCIL = 4 };
struct RwvkClearRect { int32_t x, y, width, height; }; // From the top left.

// ---- What the game's thread calls ----

// Opens the device on the window and starts the render thread, or says why not through failed.
RWVK_RENDERER_API bool rwvkRendererOpen(const RwvkHost *);
RWVK_RENDERER_API bool rwvkRendererIsOpen();
// Ends the render thread, for good: whatever comes after it runs on the caller. The device stays, so that the game
// can still delete its textures.
RWVK_RENDERER_API void rwvkRendererClose();
// Before the window goes: the device and all that is left. Nothing if it isn't open.
RWVK_RENDERER_API void rwvkRendererRelease();
RWVK_RENDERER_API int rwvkRendererAniso(); // The most samples a texture can have: 1, 2 or 4.
RWVK_RENDERER_API bool rwvkRendererThreaded();
RWVK_RENDERER_API RwvkStream *rwvkRendererStream(); // For tests.

// Until the render thread has run everything sent. Flush also empties the stream.
RWVK_RENDERER_API void rwvkFinish();
RWVK_RENDERER_API void rwvkFlush();
// The record is copied, with the arrays it names. A full stream is flushed first.
RWVK_RENDERER_API RwvkStreamResult rwvkTrySend(RwvkOp, const void *record, uint32_t bytes);
RWVK_RENDERER_API void rwvkSend(RwvkOp, const void *record, uint32_t bytes); // Aborts if the record is invalid.
template <class T> inline void rwvkSend(RwvkOp op, const T &record) { rwvkSend(op, &record, sizeof(record)); }
inline void rwvkState(RwvkStateKey key, uint32_t a, uint32_t b = 0, uint32_t c = 0)
{
    rwvkSend(RWVK_STATE, RwvkStateChange{key, a, b, c});
}

// An empty handle for RWVK_GEOMETRY. Release takes one that was never sent.
RWVK_RENDERER_API void *rwvkNewGeometry();
RWVK_RENDERER_API void rwvkReleaseGeometry(void *);

RWVK_RENDERER_API RwvkTexture *rwvkCreateTexture(RwvkTextureFormat, uint32_t width, uint32_t height, bool mips);
RWVK_RENDERER_API void rwvkDeleteTexture(RwvkTexture *);
RWVK_RENDERER_API uint32_t rwvkTextureBytes(RwvkTextureFormat, uint32_t width, uint32_t height); // Of one level.
// The pixels are copied, or read before this returns.
RWVK_RENDERER_API void rwvkUploadMip(RwvkTexture *, uint32_t level, const void *pixels);
RWVK_RENDERER_API void rwvkSelectTexture(RwvkTexture *, uint32_t slot);
RWVK_RENDERER_API void rwvkSetWrap(RwvkTexture *, bool repeatU, bool repeatV);
RWVK_RENDERER_API void rwvkSetFilter(RwvkTexture *, RwvkTextureFilter);
RWVK_RENDERER_API void rwvkSetAniso(RwvkTexture *, RwvkTextureAniso);
// Back buffer pixels (x0, y0, x1, y1) to the texture's, scaled.
RWVK_RENDERER_API void rwvkCopyBackBuffer(RwvkTexture *, const int32_t rect[8]);

RWVK_RENDERER_API RwvkTarget *rwvkCreateTarget(uint32_t width, uint32_t height);
RWVK_RENDERER_API void rwvkDeleteTarget(RwvkTarget *);
RWVK_RENDERER_API RwvkTarget *rwvkSelectedTarget(); // NULL: the back buffer.
RWVK_RENDERER_API void rwvkSelectTarget(RwvkTarget *, bool force = false);
RWVK_RENDERER_API void rwvkSetViewport(int32_t x, int32_t y, uint32_t width, uint32_t height);
// Around the 3D scene of a frame, with the back buffer selected: RwvkSettings' ps2 is for what's drawn between them. The
// coordinates stay the back buffer's. The swap ends a picture that's still open. Nothing if ps2 isn't enabled.
RWVK_RENDERER_API void rwvkBeginPicture();
RWVK_RENDERER_API void rwvkEndPicture();
// Within a picture: a pass over all that's drawn so far. Nothing outside of one.
RWVK_RENDERER_API void rwvkConsolePass(const RwvkConsolePass &);
RWVK_RENDERER_API void rwvkClear(uint32_t flags, const float color[4], float depth, int32_t stencil,
                                 const RwvkClearRect *clip = NULL);
// RGBA rows of the selected target, from the bottom one. The render thread has caught up before and after.
RWVK_RENDERER_API void rwvkReadTarget(int32_t x, int32_t y, int32_t width, int32_t height, void *pixels);

#undef RWVK_RENDERER_API
