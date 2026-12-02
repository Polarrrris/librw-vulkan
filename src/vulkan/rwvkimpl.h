// librw GL3 platform implemented on Vulkan (RW_VULKAN).
// Internal header shared by the vulkan/*.cpp files.
#pragma once

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"

#include "../gl/rwgl3.h"
#include "../gl/rwgl3plg.h"

namespace rw {
namespace gl3 {

enum {
	VK_NUM_FRAMES = 2,	// frames in flight
	VK_MAX_SWAPIMAGES = 8,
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

struct Shader
{
	int32 id;
	VkShaderModule vs, fs;
	uint32 inputMask;	// vertex attribute locations read by the VS

	void use(void);
};
extern Shader *currentShader;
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
	int32 width, height, numLevels;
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
	float32 alphaRef[4];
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
	VkPipelineCache pipeCache;
	VkRenderPass renderPass;

	VkBuffer dummyVbuf;	// default values for missing vertex attributes
	VmaAllocation dummyValloc;
};
extern VkGlobals vkGlobals;

VkCommandBuffer vkGetUploadCmd(void);
bool vkBeginRendering(void);	// begin render pass if needed; false if we can't draw
VkCommandBuffer vkGetDrawCmd(void);
void vkFlushUploadsAndWait(void);
void *vkRingAlloc(uint32 size, uint32 align, VkBuffer *buf, VkDeviceSize *offset);

void vkDeferDestroyBuffer(VkBuffer buf, VmaAllocation alloc);
void vkDeferDestroyImage(VkImage img, VkImageView view, VmaAllocation alloc);
void vkDeferFreeSet(VkDescriptorSet set);

// image layout tracking for textures
void vkTransitionForUpload(VkCommandBuffer cmd, VkRasterData *vr);
void vkRemovePending(VkRasterData *vr);
VkDescriptorSet vkGetRasterSet(Raster *raster, uint32 samplerKey);
VkDescriptorSet vkGetWhiteSet(void);
void vkDestroyRasterData(Raster *raster);

int32 vkRegisterVertexLayout(AttribDesc *attribs, int32 numAttribs);
void vkSetVertexBuffers(VkBuffer vbuf, VkDeviceSize voff, VkBuffer ibuf, VkDeviceSize ioff);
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
void vkDestroyShaders(void);
void vkDestroyPipelines(void);

#define VKCHECK(x) do { VkResult r_ = (x); if(r_ != VK_SUCCESS) vkFail(#x, r_, __FILE__, __LINE__); } while(0)
void vkFail(const char *what, VkResult r, const char *file, int line);

}
}
