# librw on Vulkan

This branch adds a Vulkan implementation of librw's GL3 platform. It keeps the GL3
native formats, pipelines and public API (`rwgl3.h`, `rwgl3plg.h`, `rwgl3shader.h`),
so code written for librw's GL3 backend runs on it without changes. That includes
custom pipelines and GLSL shaders made with `Shader::create`.

It was written to run re3 (GTA III) on low-end ARM handhelds. On the R36S
(RK3326, Mali-G31) it goes from about 23 fps on GLES to a locked 60 fps.

## Building

```
cmake -DLIBRW_PLATFORM=GL3 -DLIBRW_GL3_GFXLIB=SDL2 -DLIBRW_GL3_VULKAN=ON ...
```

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
| Texture formats | DXT1/3/5 as BC formats when the GPU supports them; everything else RGBA8 |
| Quality settings | anisotropic filtering, MSAA (`DEVICESETMULTISAMPLINGLEVELS`) |
| Pipelines | the driver's pipeline cache is kept on disk; pipelines used before, and a shipped list's, are created by a background thread |
| ASTC | textures are transcoded to ASTC 4x4 in the background and cached on disk (see below) |
| GL3 shader API | see below |

The GL3 shader API works as follows:

- There is a uniform registry, with the built-in uniforms mapped by name.
- `Shader::create` compiles the GLSL with glslang.
- The default uniform block of those shaders is packed from the registry for every draw.
- `glUniform*fv` calls are redirected to the registry by macros.

### ASTC

On GPUs with ASTC (e.g. Mali), textures are first uploaded as RGBA8. Once all of a
texture's mip levels are written, a low priority thread encodes it to ASTC 4x4 with ARM's
astc-encoder (`src/vulkan/ext/astcenc`, Apache 2.0), and the image is swapped for the
ASTC one. That cuts texture memory and bandwidth by 4x.

Results go to `astc4x4.pack` in the cache directory, keyed by a hash of the texture data.
The next time a texture is loaded, its ASTC version is used right away. Textures that are
written more than once are left as RGBA8.

`astc4x4.src` remembers which entry each D3D8/D3D9 texture of the game's files became, by
a hash of its data as stored there. Such a texture is then loaded from the pack directly,
without decompressing, converting and uploading it as RGBA8 first.

### Pipelines

`src/vulkan/vkpipelist.inc` lists pipelines recorded in earlier runs of the games
(`tools/mkpipelist.py` makes it from their `pipelines.keys`). Entries whose shader a game
doesn't have are skipped. A draw that needs a pipeline before the background thread got to
it makes it itself.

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
| `RW_VK_NO_BC=1` | as if the GPU had no BC formats. With `RW_VK_ASTC_ENCODE=1`, prepares the ASTC cache of such a device on a PC |
| `RW_VK_WARM=0` | no background thread: recorded pipelines are created at startup, the list isn't used |

## re3

`re3/re3-vulkan.patch` holds the changes re3 needs:

- In `config.h`, the GL extras (Neo pipelines, postfx, screen droplets, new renderer)
  are enabled on `RW_VULKAN`.
- The droplets' raw GL buffers are replaced by `im2DRenderIndexedPrimitiveCustom`.

re3 itself is not part of this repository.
