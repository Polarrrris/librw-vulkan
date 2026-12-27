// The PlayStation 2's rules for both renderers (its video output's are in shaders/ps2out.glsl): librw's own
// (vkdraw.cpp: III, Vice City) and hosted/ (San Andreas). How a draw is split is theirs, whether it is said here.
#pragma once
#include <stdint.h>

namespace rwvk {
enum GsTest {
    GS_WHOLE,    // Every pixel, in one draw.
    GS_SPLIT,    // The pixels that pass with their depth, then the others without.
    GS_GAMES_OWN // The game's own test, which drops pixels.
};
// A pixel that fails the test is drawn all the same and only leaves the depth alone (TEST.AFAIL = FB_ONLY). So a draw
// that writes no depth anyway loses nothing, however faint it is. Console: the player wants the console's test.
inline GsTest gsAlphaTest(bool console, bool mayFail, bool writesDepth, bool stencil)
{
    if (!console) return GS_GAMES_OWN;
    return mayFail && writesDepth && !stencil ? GS_SPLIT : GS_WHOLE;
}

// The GS can't leave out back faces, only a game's VU programs can. Seen in what the originals send to the GS:
// RenderWare's own pipelines (III, Vice City) draw both sides of everything, and their models have faces of both
// windings. San Andreas' programs leave out what the game says.
enum GsPrograms { GS_RENDERWARE, GS_SAN_ANDREAS };
inline uint32_t gsCull(GsPrograms programs, uint32_t cull) { return programs == GS_RENDERWARE ? 0 : cull; }

// Where the picture is in the window: as large as its shape allows, in the middle. Aspect 0: it fills the window.
struct GsPicture { uint32_t x, y, width, height; };
inline GsPicture gsPicture(uint32_t width, uint32_t height, float aspect)
{
    GsPicture p = {0, 0, width, height};
    if (aspect > 0) {
        const uint32_t wide = uint32_t(height * aspect + 0.5f), high = uint32_t(width / aspect + 0.5f);
        if (wide < width) p.width = wide;
        if (high < height) p.height = high;
        p.x = (width - p.width) / 2;
        p.y = (height - p.height) / 2;
    }
    return p;
}
}
