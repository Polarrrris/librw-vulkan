# librw-vulkan

[librw](https://github.com/aap/librw), aap's reimplementation of RenderWare Graphics, with a **Vulkan** renderer. It
runs the classic GTA games on Linux, from desktop PCs to cheap ARM handhelds.

- **Drop-in for librw's GL3 platform.** Same API, native formats and pipelines, including custom pipelines and GLSL
  shaders made with `Shader::create`. Code written for the OpenGL backend runs on it without changes.
- **Made for weak GPUs too.** Textures are converted to ASTC where the GPU has no DXT, pipelines are made ahead of time by
  a background thread, and pipelines, shaders and textures are cached on disk.
- **PS2 mode** (optional): draws the way the PlayStation 2 did, with a 640x448 frame buffer, the colour math and alpha
  test of its GPU, and its flicker filter.
- **Not only for librw's engine**: a game with an engine of its own can use the same renderer core through
  [vkrenderer.h](src/vulkan/vkrenderer.h), with a render thread, FXAA and frame pacing. San Andreas does.

On an R36S (RK3326, Mali-G31), GTA III gameplay goes from about 24 fps with OpenGL ES to about 60 fps with Vulkan.

[繁體中文](#繁體中文)

## Games that use it

| Game | Source | PortMaster package |
|---|---|---|
| GTA III | [re3-Vulkan](https://github.com/Polarrrris/re3-Vulkan) | [re3-PortMaster](https://github.com/Polarrrris/re3-PortMaster) |
| GTA: Vice City | [reVC-Vulkan](https://github.com/Polarrrris/reVC-Vulkan) | [reVC-PortMaster](https://github.com/Polarrrris/reVC-PortMaster) |
| GTA: Liberty City Stories | [reLCS](https://github.com/Polarrrris/reLCS) | [reLCS-PortMaster](https://github.com/Polarrrris/reLCS-PortMaster) |
| GTA: San Andreas | [reSA](https://github.com/Polarrrris/reSA) | [reSA-PortMaster](https://github.com/Polarrrris/reSA-PortMaster) |

To play, go to one of these. This repository is only the library and has no game files.

## Build

You need CMake, a C/C++ compiler and the development files of SDL2, Vulkan, glslang and SPIRV-Tools.

```sh
git clone https://github.com/Polarrrris/librw-vulkan.git
cd librw-vulkan
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DLIBRW_PLATFORM=GL3 -DLIBRW_GL3_GFXLIB=SDL2 -DLIBRW_GL3_VULKAN=ON \
    -DLIBRW_TOOLS=OFF -DLIBRW_INSTALL=OFF
cmake --build build --parallel
```

This makes `build/src/librw.a`. In a game that already uses librw's GL3 platform with SDL2, put this repository in place
of its librw and set the same options.

- `LIBRW_INSTALL=OFF` is needed: CMake can't export the Vulkan build yet.
- The Vulkan renderer only works with SDL2, not GLFW or SDL3.
- Without `LIBRW_GL3_VULKAN` you get librw's OpenGL renderer.

The GL3 platform needs Vulkan 1.1. The renderer for games with their own engine, which reSA uses, needs Vulkan 1.3.

## Documentation

- [VULKAN.md](VULKAN.md): what is implemented, ASTC, PS2 mode, environment variables
- [ARCHITECTURE.MD](ARCHITECTURE.MD): how librw itself is organised
- [src/rwfixedstep.h](src/rwfixedstep.h): fixed-rate game logic with interpolated drawing, used by the high refresh rate
  modes of re3 and reVC

## About librw

librw is meant to be cross-platform in two ways: rendering on different platforms like RenderWare did, and supporting the
file formats of all platforms everywhere, with conversion between them. It reads DFF and TXD files for PS2, D3D8, D3D9
and Xbox; not all pre-instanced PS2 DFFs work, and BSP isn't supported. Its own renderers are D3D9 and OpenGL
(2.1 or ES 2.0 and up), and they are still here.

## Credits and license

librw is by [aap](https://github.com/aap/librw) and its contributors. [MIT license](LICENSE), like the original.
Bundled: ARM's [astc-encoder](https://github.com/ARM-software/astc-encoder) (Apache 2.0) and AMD's
[Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) (MIT).

## 繁體中文

librw-vulkan 是 [librw](https://github.com/aap/librw)(RenderWare 的開源重新實現)加上 **Vulkan** 渲染器,用來在 Linux 電腦和
ARM 掌機上運行經典 GTA。

- 直接取代 librw 的 GL3 平台,API 不變,原本為 OpenGL 寫的代碼不用改
- 照顧低階 GPU:沒有 DXT 的 GPU 會把紋理轉成 ASTC,管線由背景執行緒提前建好,管線、著色器和紋理都有磁碟快取
- 可選的 PS2 模式:640x448 畫面、PS2 的顏色運算與 alpha 測試、抗閃爍濾鏡
- 在 R36S(Mali-G31)上,GTA III 遊戲中從 OpenGL ES 的約 24 fps 提升到約 60 fps

想玩遊戲請到[上面表格](#games-that-use-it)裡的倉庫;這裡只有渲染庫,不含任何遊戲檔案。
