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
| GL3 shader API | see below |

The GL3 shader API works as follows:

- There is a uniform registry, with the built-in uniforms mapped by name.
- `Shader::create` compiles the GLSL with glslang.
- The default uniform block of those shaders is packed from the registry for every draw.
- `glUniform*fv` calls are redirected to the registry by macros.

### Environment variables

| Variable | Effect |
|---|---|
| `RW_VK_CACHE_DIR` | where compiled SPIR-V is cached (default: `./vkcache`) |
| `RW_VK_DUMP=n,m,...` | writes the framebuffer of frames n, m, ... to `vkdump-n.ppm` |
| `RW_VK_VALIDATE=1` | enables the validation layer |

## re3

`re3/re3-vulkan.patch` holds the changes re3 needs:

- In `config.h`, the GL extras (Neo pipelines, postfx, screen droplets, new renderer)
  are enabled on `RW_VULKAN`.
- The droplets' raw GL buffers are replaced by `im2DRenderIndexedPrimitiveCustom`.

re3 itself is not part of this repository.
