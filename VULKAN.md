# librw on Vulkan

This branch adds a Vulkan implementation of librw's GL3 platform. It keeps the GL3
native formats, pipelines and public API (`rwgl3.h`, `rwgl3plg.h`, `rwgl3shader.h`),
so code written for librw's GL3 backend runs on it without changes. That includes
custom pipelines and GLSL shaders made with `Shader::create`.

It was written to run re3 (GTA III) on low-end ARM handhelds. On the R36S
(RK3326, Mali-G31) gameplay goes from about 24 fps on GLES to about 60 fps.

## Building

```
cmake -DLIBRW_PLATFORM=GL3 -DLIBRW_GL3_GFXLIB=SDL2 -DLIBRW_GL3_VULKAN=ON -DLIBRW_INSTALL=OFF ...
```

`LIBRW_INSTALL` is on by default when librw is built on its own, and CMake can't export the
Vulkan build yet.

`LIBRW_GL3_VULKAN` defines `RW_VULKAN`. The GL implementation files under `src/gl/`
are then replaced by `src/vulkan/`.

It needs the following libraries:

- SDL2
- the Vulkan loader
- glslang, which compiles the GL-style shaders at runtime. It is linked statically when
  `.a` files are available.

The bundled headers (Vulkan, VMA) are in `src/vulkan/ext/include`. The built-in shaders
are precompiled into `src/vulkan/vkshaders.inc` (`src/vulkan/shaders/build.sh`).

## Presentation

The surface comes from `SDL_Vulkan_CreateSurface`. On KMS/DRM consoles without a window
system, SDL's kmsdrm video driver makes it with `VK_KHR_display`.

## What's implemented

| Area | Status |
|---|---|
| Rendering | default, skin and matfx env pipelines; im2d and im3d |
| Frames and buffers | 2 frames in flight, per-frame ring buffers for uniforms and vertices |
| Rasters | textures, camera textures as render targets, z rasters |
| Framebuffer access | `RenderFast` framebuffer copies; camera raster lock (framebuffer readback) |
| Texture formats | DXT1/3/5 as BC formats when the GPU supports them, else as ASTC when it supports that; everything else RGBA8 |
| Quality settings | anisotropic filtering, MSAA (`DEVICESETMULTISAMPLINGLEVELS`) |
| Pipelines | the driver's pipeline cache is kept on disk; pipelines used before, and the game's list, are created by a background thread |
| ASTC | textures are transcoded to ASTC 4x4 in the background and cached on disk (see below) |
| GL3 shader API | see below |

The GL3 shader API works as follows:

- There is a uniform registry, with the built-in uniforms mapped by name.
- `Shader::create` compiles the GLSL with glslang.
- The default uniform block of those shaders is packed from the registry for every draw.
- `glUniform*fv` calls are redirected to the registry by macros.

### ASTC

On GPUs with ASTC but no BC formats (e.g. Mali), the blocks of DXT textures are converted to
ASTC 4x4 as they are uploaded (`vkbcastc.cpp`, shared with hosts that have their own renderer).
That needs no search and is exact but for rounding, so these textures take no part in what follows.
Nearly all of Vice City's are DXT; most of GTA III's have palettes.

Other textures are first uploaded as RGBA8. Once all of a
texture's mip levels are written, a low priority thread encodes it to ASTC 4x4 with ARM's
astc-encoder (`src/vulkan/ext/astcenc`, Apache 2.0), and the image is swapped for the
ASTC one. That cuts texture memory and bandwidth by 4x.

Results go to `astc4x4.pack` in the cache directory, keyed by a hash of the texture data.
The next time a texture is loaded, its ASTC version is used right away. Textures that are
written more than once are left as RGBA8.

`astc4x4.src` remembers which entry each D3D8/D3D9 texture of the game's files became, by
a hash of its data as stored there. Such a texture is then loaded from the pack directly,
without decompressing, converting and uploading it as RGBA8 first.

### Shared core

`vkcore.h` is the layer below the drawing: memory, frames in flight, the per-frame ring buffer,
deferred destruction, submission and the swapchain. It knows no engine or window. Both `vkdevice.cpp`
(librw's own backend) and `vkframe.cpp` (hosts with their own renderer) are built on it.

`vkwarm.h`, also for both: a thread that makes pipelines ahead of the draws that need them and does
slow writes, and the driver's pipeline cache on disk. Which pipelines are worth making is the renderer's.

`vkgsrules.h`, also for both: the PS2's rules for a draw's alpha test and back faces, and where its picture is in
the window. `shaders/ps2out.glsl`, for `output.frag` and `ps2.frag`: what its video output does with the picture
(flicker filter, 16 bit dithering, smoothing). Run `build.sh` and `present.sh` after a change to it.

Data for textures is copied from `Core::stage`'s buffers, by both. Each frame keeps one of 1 MB and
frees the others it needed once the GPU is done, so loading a level doesn't leave the ring large.

### Games with their own engine

`vkrenderer.h` is a whole renderer without librw's engine: device and window, textures and targets, pipelines and
their list on disk, the render thread, the swap with its gamma, FXAA, dither and frame pacing (`src/vulkan/hosted/`).
The game sends it commands (`vkstream.h`) and fills in a `RwvkHost`: its settings, its window, its cache folder and
what it wants to be told. [reSA](https://github.com/Polarrrris/reSA) uses it. It reads no environment variables and needs Vulkan 1.3, where librw's own backend needs 1.1.

All its units and `vkframe.cpp` must be built with the same Vulkan headers: presents timed below the refresh rate need
`VK_EXT_present_timing`, which the bundled headers don't have.

It is made of parts that can be used on their own by a host with its own Vulkan 1.3 device: `vkborrow.h`,
`vkframe.h`, `vkstream.h`, `vkworker.h`, `vkmesh.h`, `vkscreen.h`, `vkpass.h`, `vkmaterial.h` and `vkworld.h`
(frames and memory, a typed command stream, a render worker thread, self-contained draws).

### Pipelines

A game can bring a list of the pipelines it draws with: `tools/mkpipelist.py` makes one from the
`pipelines.keys` of recorded runs, and `setPipelineList` in `rwgl3.h` hands it over before
`Engine::start`. The library has none of its own. Entries whose shader doesn't exist are skipped.
A draw that needs a pipeline before the background thread got to
it makes it itself.

### PS2 mode

Off by default. The scene is drawn into a frame buffer of the PS2's size (640x448) and scaled
to the window, with the GS's colour math, alpha test (`FB_ONLY`: failed pixels still write
colour, but not depth) and sample positions. Neighbouring lines are blended like the PS2's
video output did.

A game controls it with these functions in `rwgl3.h`:

| Function | Effect |
|---|---|
| `setPS2Options`, `getPS2Options` | on/off, frame buffer size, flicker filter, 16 bit dithering, smoothing, picture shape; can change while running |
| `setPS2OutputOnly` | for a game that does the GS's math itself: only size, flicker filter, dithering, scaling and shape |
| `setPS2Menu` | the next frames are a menu, drawn sharp at the size of the window |
| `beginPS2Overlay` | the rest of the frame is drawn sharp on top, for the HUD |
| `ps2FrameSize` | size of the emulated frame buffer |

### PS2 effects

`src/vulkan/vkps2fx.cpp`: what a PS2 game lays over its finished picture, with the GS's cut to whole steps after each
layer. Independent of the PS2 mode, and nothing is made unless a game calls `openPS2Effects`. The game says how strong each
effect is, the player which are drawn (`setPS2Effects`):

| Flag | Effect |
|---|---|
| `PS2FX_BLOOM` | bright parts are blurred and added: rounds of `drawPS2Bloom`, seven reads a pixel |
| `PS2FX_LAYERS` | the picture over itself, softer and in the colour of the hour: `drawPS2Final` |
| `PS2FX_TRAILS` | a part of the picture before stays: in the same draw |

### Second screen

`src/vulkan/vksecond.cpp`: for handhelds with two panels. Off unless `RW_VK_SECOND_SCREEN` is set, then nothing is made and
a frame is submitted as before. What is on it is the game's business: it draws into a camera texture.

| Function | Effect |
|---|---|
| `secondScreenSize` | size of the second screen; the first call opens it. False: there is none, or it isn't wanted |
| `showSecondScreen` | this texture is copied to the second screen with the frame. The game never waits for it: while the screen is busy, a picture is left out |

### Environment variables

| Variable | Effect |
|---|---|
| `RW_VK_CACHE_DIR` | where compiled SPIR-V is cached (default: `./vkcache`) |
| `RW_VK_DUMP=n,m,...` | writes the framebuffer of frames n, m, ... to `vkdump-n.ppm` |
| `RW_VK_VALIDATE=1` | enables the validation layer |
| `RW_VK_VERBOSE=1` | prints what the caches did |
| `RW_VK_NOCOPY=1` | skips framebuffer copies (`RenderFast`), to measure what they cost |
| `RW_VK_ASTC=0` | no ASTC transcoding |
| `RW_VK_ASTC_ENCODE=1` | fills the ASTC cache even without ASTC support (to prepare one on a PC) |
| `RW_VK_ASTC_TEST=1` | without ASTC support: uses decoded ASTC in RGBA8 images, to check the results |
| `RW_VK_ASTC_DIRECT=0` | always loads textures through RGBA8 |
| `RW_VK_NO_BC=1` | as if the GPU had no BC formats. With `RW_VK_ASTC_TEST=1`, prepares the ASTC cache of such a device on a PC |
| `RW_VK_WARM=0` | no background thread: recorded pipelines are created at startup, the list isn't used |
| `RW_VK_SECOND_SCREEN=1` | a second screen: a window on the first display that the game is not on. `headless`: a headless surface, for drivers that know no display |
| `RW_VK_PS2=1` | turns PS2 mode on |
| `RW_VK_PS2_RES=WxH` | size of its frame buffer; `native` is the size of the window |
| `RW_VK_PS2_FLICKER=0` | no blending of neighbouring lines |
| `RW_VK_PS2_FILTER=nearest` | scales to the window without smoothing |
| `RW_VK_PS2_16BIT=1` | dithered 16 bit frame buffer |
| `RW_VK_PS2_EFFECTS=n` | which PS2 effects are drawn: the sum of 1 bloom, 2 layers, 4 trails |

The `RW_VK_PS2*` variables only count when the engine starts; the game can change the options
later.

## re3

`re3/re3-vulkan.patch` holds the changes re3 needs:

- In `config.h`, the GL extras (Neo pipelines, postfx, screen droplets, new renderer)
  are enabled on `RW_VULKAN`.
- The droplets' raw GL buffers are replaced by `im2DRenderIndexedPrimitiveCustom`.

re3 itself is not part of this repository.
