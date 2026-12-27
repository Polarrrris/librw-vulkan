// librw GL3 platform implemented on Vulkan (RW_VULKAN).
// Internal header shared by the vulkan/*.cpp files.
#pragma once

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"

#include <string>
#include <vector>

#include "vkwarm.h"
#include "../gl/rwgl3.h"
#include "../gl/rwgl3shader.h"
#include "../gl/rwgl3plg.h"

namespace rw {
namespace gl3 {

enum {
	VK_NUM_FRAMES = 2,	// frames in flight
};

// Vertex attribute: AttribDesc::type holds a VkFormat in this backend
// (size and normalized are unused).

// Shader programs. A Shader is a vertex/fragment module pair; pipelines
// are created lazily for each combination of shader, vertex layout,
// primitive topology and fixed function state.
enum ShaderId {
	SH_DEFAULT, SH_DEFAULT_NOAT, SH_DEFAULT_FL, SH_DEFAULT_FL_NOAT,
	SH_SKIN, SH_SKIN_NOAT, SH_SKIN_FL, SH_SKIN_FL_NOAT,
	SH_ENV, SH_ENV_NOAT, SH_ENV_FL, SH_ENV_FL_NOAT,
	SH_IM2D, SH_IM3D,
	SH_NUM
};

// the second screen, vksecond.cpp
struct SDL_Window *vkGameWindow(void);
const char *vkSecondExtension(void);
void vkCloseSecond(void);
void vkForgetSecond(Raster *raster);
bool vkRecordSecond(VkCommandBuffer cmd, int32 slot, VkSemaphore *wait, VkSemaphore *signal);
void vkPresentSecond(void);

enum { VK_MAX_SHADERS = 128 };	// shader ids fit in 7 bits of the pipeline key

// Uniforms of a runtime compiled (GL style) shader live in one block at set 0
// binding UB_GENERIC; each entry is copied from the uniform registry by name.
struct GenericEntry
{
	char name[32];
	int32 reg;		// registry index, resolved lazily
	uint32 offset;
	uint32 count;		// array elements
	uint32 stride;		// array stride in the block
	uint32 elemSize;	// bytes per element
};

struct VkShaderData
{
	int32 id;
	VkShaderModule vs, fs;
	uint32 inputMask;	// vertex attribute locations read by the VS
	int32 numTexStages;	// texture sets used (1: tex0, 2: tex0 and tex1)
	bool generic;		// uniforms in the generic block
	bool intIndices;	// ATTRIB_INDICES is declared as uvec4
	bool unusedIndices;	// ATTRIB_INDICES is the in_indices of the GL header, a vec4, and not used
	uint32 blockSize;
	std::vector<GenericEntry> entries;
	int32 resolvedUniforms;	// registry size the entries were resolved against
	uint64 hash;		// of the sources, identifies runtime compiled shaders across runs
	Shader *shader;
};
VkShaderData *vkGetShaderData(int32 id);
int32 vkAllocShaderId(VkShaderData *sd);
void vkFreeShaderId(int32 id);
void vkDestroyPipelinesOfShader(int32 id);
void vkPackGenericUniforms(VkShaderData *sd, uint8 *dst);
void vkResolveShaderUniforms(Shader *sh);
void vkRegisterBuiltinUniforms(void);
void vkShutdownShaderCompiler(void);
const char *vkCacheDir(void);	// for files that persist across runs, created on demand
// pipelines persist across runs: the driver's pipeline cache and the list of pipelines used
std::string vkPipelineCacheFile(void);
void vkSavePipelineState(void);
void vkPipelineStateTick(void);	// once per frame, saves now and then
void vkPrewarmPipelines(VkShaderData *sd);	// nil: the built-in shaders
void vkPrewarmAllPipelines(void);	// of every shader there is

extern Shader *im2dShader, *im3dShader;
extern Shader *skinShader, *skinShader_noAT, *skinShader_fullLight, *skinShader_fullLight_noAT;
extern Shader *envShader, *envShader_noAT, *envShader_fullLight, *envShader_fullLight_noAT;

struct VkGeoBuffers
{
	VkBuffer vbuf;
	VmaAllocation valloc;
	VkBuffer ibuf;
	VmaAllocation ialloc;
	int32 layout;		// vertex layout id
};

struct VkRasterData
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
	VkFormat format;
	int32 width, height, numLevels;
	bool isDepth;		// ZBUFFER raster used as a depth target
	bool opaque;		// alpha reads as 1
	bool renderable;	// can be a color target (camera textures)
	// render target state
	VkImageView rtView;	// identity swizzle view for the framebuffer
	VkFramebuffer fb;
	VkImageView fbDepth;	// depth view fb was made with
	VkRasterData *ownDepth;	// depth when the camera has no z raster of the right size
	VkImageLayout layout;	// layout after all recorded commands
	bool pending;		// on the list to go to SHADER_READ_ONLY at submit
	// descriptor sets (set 1/2: one combined image sampler) per sampler key
	enum { MAXSETS = 4 };
	VkDescriptorSet sets[MAXSETS];
	uint32 setKeys[MAXSETS];
	int32 numSets, nextSet;
};

// Uniform blocks, std140, must match vulkan/shaders/common.glsl
struct UniformScene
{
	float32 proj[16];
	float32 view[16];
};

#define VK_MAX_LIGHTS 8

struct UniformObject
{
	RawMatrix world;
	RGBAf ambLight;
	struct {
		float type;
		float radius;
		float minusCosAngle;
		float hardSpot;
	} lightParams[VK_MAX_LIGHTS];
	V4d lightPosition[VK_MAX_LIGHTS];
	V4d lightDirection[VK_MAX_LIGHTS];
	RGBAf lightColor[VK_MAX_LIGHTS];
};

struct UniformDraw
{
	float32 alphaRef[4];	// min, max, 1: no texture (PS2 mode)
	float32 fogData[4];
	RGBAf fogColor;
	RGBAf matColor;
	float32 surfProps[4];
	float32 xform[4];
	RawMatrix texMatrix;
	float32 fxparams[4];
	float32 colorClamp[4];
	RGBAf envColor;
};

struct UniformBones
{
	float32 mats[64*16];
};

enum { UB_SCENE, UB_OBJECT, UB_DRAW, UB_BONES, UB_NUM };
// set 0 has one more dynamic UBO: the generic block of runtime compiled shaders
enum { UB_GENERIC = UB_NUM, UB_NUM_BINDINGS, VK_GENERIC_UBO_RANGE = 8192 };

extern UniformScene uniformScene;
extern UniformObject uniformObject;
extern UniformDraw uniformDraw;
extern UniformBones uniformBones;
extern bool uniformDirty[UB_NUM];

struct VkGlobals
{
	VkInstance instance;
	VkPhysicalDevice physDevice;
	VkDevice device;
	VkQueue queue;
	uint32 queueFamily;
	VkSurfaceKHR surface;
	VmaAllocator allocator;
	VkPhysicalDeviceProperties props;

	VkDescriptorSetLayout uboSetLayout, texSetLayout;
	VkPipelineLayout pipeLayout;
	VkDescriptorPool descPool;
	VkPipelineCache pipeCache;	// pipeCacheFile's
	rwvk::PipelineCache pipeCacheFile;
	VkRenderPass renderPass;	// swapchain passes
	VkRenderPass targetPass;	// render to texture
	VkSampleCountFlagBits samples;	// of the swapchain passes
	VkPhysicalDeviceFeatures features;	// enabled

	VkBuffer dummyVbuf;	// default values for missing vertex attributes
	VmaAllocation dummyValloc;
};
extern VkGlobals vkGlobals;

VkCommandBuffer vkGetUploadCmd(void);
bool vkBeginRendering(void);	// begin render pass if needed; false if we can't draw
VkCommandBuffer vkGetDrawCmd(void);
void vkFlushUploadsAndWait(void);
void *vkRingAlloc(uint32 size, uint32 align, VkBuffer *buf, VkDeviceSize *offset, uint32 reserve = 0);

void *vkStage(uint32 size, VkBuffer *buf, VkDeviceSize *offset);	// for a copy to an image, in this frame

void vkDeferDestroyBuffer(VkBuffer buf, VmaAllocation alloc);
void vkDeferDestroyImage(VkImage img, VkImageView view, VmaAllocation alloc);
void vkDeferFreeSet(VkDescriptorSet set);
void vkDeferDestroyFramebuffer(VkFramebuffer fb);
void vkDeferDestroyView(VkImageView view);
VkCommandBuffer vkGetTransferCmd(bool *isMain);
bool vkRenderingToTarget(void);
bool vkPs2Mode(void);
bool vkGsMode(void);	// PS2 mode with the GS's math and alpha test
VkRasterData *vkCreateDepthRaster(int32 width, int32 height);
void vkForgetTarget(VkRasterData *vr);
void vkReadFramebuffer(uint8 *rgb, int32 width, int32 height);
// vkraster.cpp: swap the image of a texture for one in another format, upload a level as is
void vkReplaceImage(VkRasterData *vr, VkFormat format);
void vkUploadLevelData(VkRasterData *vr, int32 level, const uint8 *data, uint32 size);
// vkastc.cpp: textures are transcoded to ASTC in the background and cached on disk
void vkAstcInit(void);
void vkAstcShutdown(void);
void vkAstcTick(void);
bool vkAstcActive(void);
bool vkIsAstcFormat(VkFormat f);
void vkAstcLevelWritten(VkRasterData *vr, int32 level, const uint8 *rgba, int32 w, int32 h, bool autogenMips);
void vkAstcForget(VkRasterData *vr);
// textures from the game's files, recognized by their data as stored there
bool vkAstcDirect(void);
uint64 vkAstcHash(uint64 hsh, const void *data, size_t n);
Raster *vkAstcFromSource(uint64 source);	// nil: not cached
void vkAstcNoteSource(uint64 source, Raster *raster, int32 depth, int32 format);
bool vkAstcRevert(VkRasterData *vr);	// back to RGBA8 with the same contents
bool vkAstcReadLevel(VkRasterData *vr, int32 level, uint8 *rgba);
// DXT textures on GPUs without BC formats: their blocks are converted as they are uploaded (vkbcastc.cpp)
bool vkAstcTakesDxt(void);
VkFormat vkAstcDxtFormat(void);	// of the images made for them
void vkAstcUploadDxt(VkRasterData *vr, int32 level, VkFormat dxt, int32 w, int32 h, const uint8 *data, uint32 size);
int32 vkGetFramebufferWidth(void);
int32 vkGetFramebufferHeight(void);

// image layout tracking for textures
void vkTransitionForUpload(VkCommandBuffer cmd, VkRasterData *vr);
void vkRemovePending(VkRasterData *vr);
VkDescriptorSet vkGetRasterSet(Raster *raster, uint32 samplerKey);
VkDescriptorSet vkGetWhiteSet(void);
void vkDestroyRasterData(Raster *raster);

int32 vkRegisterVertexLayout(AttribDesc *attribs, int32 numAttribs);
void vkSetVertexBuffers(VkBuffer vbuf, VkDeviceSize voff, VkBuffer ibuf, VkDeviceSize ioff);
extern bool vkFlatDraw;
void vkDraw(VkPrimitiveTopology topo, int32 layout, uint32 count, uint32 first, bool indexed);

void setRasterStage(uint32 stage, Raster *raster);
void evictRaster(Raster *raster);

void openIm2D(void);
void closeIm2D(void);
void im2DRenderLine(void *vertices, int32 numVertices, int32 vert1, int32 vert2);
void im2DRenderTriangle(void *vertices, int32 numVertices, int32 vert1, int32 vert2, int32 vert3);
void im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices);
void im2DRenderIndexedPrimitive(PrimitiveType primType, void *vertices, int32 numVertices, void *indices, int32 numIndices);
void openIm3D(void);
void closeIm3D(void);
void im3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags);
void im3DRenderPrimitive(PrimitiveType primType);
void im3DRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices);
void im3DEnd(void);

Raster *rasterCreate(Raster *raster);
uint8 *rasterLock(Raster*, int32 level, int32 lockMode);
void rasterUnlock(Raster*, int32);
int32 rasterNumLevels(Raster*);
bool32 imageFindRasterFormat(Image *img, int32 type,
	int32 *width, int32 *height, int32 *depth, int32 *format);
bool32 rasterFromImage(Raster *raster, Image *image);
Image *rasterToImage(Raster *raster);

void vkCreateShaders(void);
void vkReloadShaders(void);
void vkDestroyShaders(void);
void vkDestroyPipelines(void);

#define VKCHECK(x) do { VkResult r_ = (x); if(r_ != VK_SUCCESS) vkFail(#x, r_, __FILE__, __LINE__); } while(0)
void vkFail(const char *what, VkResult r, const char *file, int line);

}
}
