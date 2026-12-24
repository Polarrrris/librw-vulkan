// librw GL3 platform on Vulkan: render state, uniforms, shaders, pipelines, drawing.
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <functional>
#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <vector>
#include <unordered_map>
#include <string>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"

#ifdef RW_VULKAN

#include "../ps2/rwps2.h"
#include "rwvkimpl.h"
#include "vkborrow.h"

#define PLUGIN_ID 0

namespace rw {
namespace gl3 {

#include "vkshaders.inc"

UniformScene uniformScene;
UniformObject uniformObject;
UniformDraw uniformDraw;
UniformBones uniformBones;
bool uniformDirty[UB_NUM];

VkDescriptorSet vkCurrentUboSet(void);	// vkdevice.cpp

/*
 * Render state cache (logic copied from gl3device.cpp)
 */

int32   alphaFunc;
float32 alphaRef;

struct RwRasterStateCache {
	Raster *raster;
	Texture::Addressing addressingU;
	Texture::Addressing addressingV;
	Texture::FilterMode filter;
	int32 maxAniso;
};

#define MAXNUMSTAGES 8

struct RwStateCache {
	bool32 vertexAlpha;
	uint32 alphaTestEnable;
	uint32 alphaFunc;
	bool32 textureAlpha;
	bool32 blendEnable;
	uint32 srcblend, destblend;
	uint32 zwrite;
	uint32 ztest;
	uint32 cullmode;
	uint32 stencilenable;
	uint32 stencilpass;
	uint32 stencilfail;
	uint32 stencilzfail;
	uint32 stencilfunc;
	uint32 stencilref;
	uint32 stencilmask;
	uint32 stencilwritemask;
	uint32 fogEnable;
	float32 fogStart;
	float32 fogEnd;
	bool32 gsalpha;
	uint32 gsalpharef;
	RwRasterStateCache texstage[MAXNUMSTAGES];
};
static RwStateCache rwStateCache;

static bool alphaStateDirty = true;
// PS2 mode, see vkDraw
enum GsTest { GSTEST_ALWAYS, GSTEST_PASS, GSTEST_FAIL };
static int32 gsTest;
static bool gsColorOnly, gsDepthOnly;
bool vkFlatDraw;	// set by Im2D: all vertices have the same depth
static bool fogStateDirty = true;

void
setAlphaBlend(bool32 enable)
{
	rwStateCache.blendEnable = enable;
}

bool32
getAlphaBlend(void)
{
	return rwStateCache.blendEnable;
}

bool32 getAlphaTest(void) { return rwStateCache.alphaTestEnable; }

static void
setAlphaTest(bool32 enable)
{
	uint32 shaderfunc;
	if(rwStateCache.alphaTestEnable != enable){
		rwStateCache.alphaTestEnable = enable;
		shaderfunc = rwStateCache.alphaTestEnable ? rwStateCache.alphaFunc : ALPHAALWAYS;
		if(alphaFunc != (int32)shaderfunc){
			alphaFunc = shaderfunc;
			alphaStateDirty = true;
		}
	}
}

static void
setAlphaTestFunction(uint32 function)
{
	uint32 shaderfunc;
	if(rwStateCache.alphaFunc != function){
		rwStateCache.alphaFunc = function;
		shaderfunc = rwStateCache.alphaTestEnable ? rwStateCache.alphaFunc : ALPHAALWAYS;
		if(alphaFunc != (int32)shaderfunc){
			alphaFunc = shaderfunc;
			alphaStateDirty = true;
		}
	}
}

static void
setVertexAlpha(bool32 enable)
{
	if(rwStateCache.vertexAlpha != enable){
		if(!rwStateCache.textureAlpha){
			setAlphaBlend(enable);
			setAlphaTest(enable);
		}
		rwStateCache.vertexAlpha = enable;
	}
}

// texture stages: we only remember raster and sampler state, descriptor
// sets are looked up at draw time
static VkDescriptorSet boundTexSet[2];
static int lastNumTexStages;
static bool texDirty[2] = { true, true };

static void
setFilterMode(uint32 stage, int32 filter, int32 maxAniso = 1)
{
	if(rwStateCache.texstage[stage].filter != (Texture::FilterMode)filter){
		rwStateCache.texstage[stage].filter = (Texture::FilterMode)filter;
		if(stage < 2) texDirty[stage] = true;
	}
	if(maxAniso < 1) maxAniso = 1;
	if(maxAniso > 16) maxAniso = 16;
	if(rwStateCache.texstage[stage].maxAniso != maxAniso){
		rwStateCache.texstage[stage].maxAniso = maxAniso;
		if(stage < 2) texDirty[stage] = true;
	}
}

static void
setAddressU(uint32 stage, int32 addressing)
{
	if(rwStateCache.texstage[stage].addressingU != (Texture::Addressing)addressing){
		rwStateCache.texstage[stage].addressingU = (Texture::Addressing)addressing;
		if(stage < 2) texDirty[stage] = true;
	}
}

static void
setAddressV(uint32 stage, int32 addressing)
{
	if(rwStateCache.texstage[stage].addressingV != (Texture::Addressing)addressing){
		rwStateCache.texstage[stage].addressingV = (Texture::Addressing)addressing;
		if(stage < 2) texDirty[stage] = true;
	}
}

static void
setRasterStageOnly(uint32 stage, Raster *raster)
{
	bool32 alpha;
	if(raster != rwStateCache.texstage[stage].raster){
		rwStateCache.texstage[stage].raster = raster;
		if(stage < 2) texDirty[stage] = true;
		if(raster){
			assert(raster->platform == PLATFORM_GL3);
			Gl3Raster *natras = GETGL3RASTEREXT(raster);
			rwStateCache.texstage[stage].filter = (rw::Texture::FilterMode)natras->filterMode;
			rwStateCache.texstage[stage].addressingU = (rw::Texture::Addressing)natras->addressU;
			rwStateCache.texstage[stage].addressingV = (rw::Texture::Addressing)natras->addressV;
			alpha = natras->hasAlpha;
		}else
			alpha = 0;

		if(stage == 0){
			if(alpha != rwStateCache.textureAlpha){
				rwStateCache.textureAlpha = alpha;
				if(!rwStateCache.vertexAlpha){
					setAlphaBlend(alpha);
					setAlphaTest(alpha);
				}
			}
		}
	}
}

void
setRasterStage(uint32 stage, Raster *raster)
{
	bool32 alpha;
	if(raster != rwStateCache.texstage[stage].raster){
		rwStateCache.texstage[stage].raster = raster;
		if(stage < 2) texDirty[stage] = true;
		if(raster){
			assert(raster->platform == PLATFORM_GL3);
			Gl3Raster *natras = GETGL3RASTEREXT(raster);
			alpha = natras->hasAlpha;
		}else
			alpha = 0;

		if(stage == 0){
			if(alpha != rwStateCache.textureAlpha){
				rwStateCache.textureAlpha = alpha;
				if(!rwStateCache.vertexAlpha){
					setAlphaBlend(alpha);
					setAlphaTest(alpha);
				}
			}
		}
	}
}

void
evictRaster(Raster *raster)
{
	int i;
	for(i = 0; i < MAXNUMSTAGES; i++){
		if(rwStateCache.texstage[i].raster != raster)
			continue;
		setRasterStage(i, nil);
	}
}

void
setTexture(int32 stage, Texture *tex)
{
	if(tex == nil || tex->raster == nil){
		setRasterStage(stage, nil);
		return;
	}
	setRasterStageOnly(stage, tex->raster);
	setFilterMode(stage, tex->getFilter(), tex->getMaxAnisotropy());
	setAddressU(stage, tex->getAddressU());
	setAddressV(stage, tex->getAddressV());
}

void
setRenderState(int32 state, void *pvalue)
{
	uint32 value = (uint32)(uintptr)pvalue;
	switch(state){
	case TEXTURERASTER:
		setRasterStage(0, (Raster*)pvalue);
		break;
	case TEXTUREADDRESS:
		setAddressU(0, value);
		setAddressV(0, value);
		break;
	case TEXTUREADDRESSU:
		setAddressU(0, value);
		break;
	case TEXTUREADDRESSV:
		setAddressV(0, value);
		break;
	case TEXTUREFILTER:
		setFilterMode(0, value);
		break;
	case VERTEXALPHA:
		setVertexAlpha(value);
		break;
	case SRCBLEND:
		rwStateCache.srcblend = value;
		break;
	case DESTBLEND:
		rwStateCache.destblend = value;
		break;
	case ZTESTENABLE:
		rwStateCache.ztest = value;
		break;
	case ZWRITEENABLE:
		rwStateCache.zwrite = value ? 1 : 0;
		break;
	case FOGENABLE:
		if(rwStateCache.fogEnable != value){
			rwStateCache.fogEnable = value;
			fogStateDirty = true;
		}
		break;
	case FOGCOLOR:{
		RGBA c;
		c.red = value;
		c.green = value>>8;
		c.blue = value>>16;
		c.alpha = value>>24;
		convColor(&uniformDraw.fogColor, &c);
		uniformDirty[UB_DRAW] = true;
		break;
	}
	case CULLMODE:
		rwStateCache.cullmode = value;
		break;

	case STENCILENABLE:
		rwStateCache.stencilenable = value;
		break;
	case STENCILFAIL:
		rwStateCache.stencilfail = value;
		break;
	case STENCILZFAIL:
		rwStateCache.stencilzfail = value;
		break;
	case STENCILPASS:
		rwStateCache.stencilpass = value;
		break;
	case STENCILFUNCTION:
		rwStateCache.stencilfunc = value;
		break;
	case STENCILFUNCTIONREF:
		rwStateCache.stencilref = value;
		break;
	case STENCILFUNCTIONMASK:
		rwStateCache.stencilmask = value;
		break;
	case STENCILFUNCTIONWRITEMASK:
		rwStateCache.stencilwritemask = value;
		break;

	case ALPHATESTFUNC:
		setAlphaTestFunction(value);
		break;
	case ALPHATESTREF:
		if(alphaRef != value/255.0f){
			alphaRef = value/255.0f;
			alphaStateDirty = true;
		}
		break;
	case GSALPHATEST:
		rwStateCache.gsalpha = value;
		break;
	case GSALPHATESTREF:
		rwStateCache.gsalpharef = value;
	}
}

void*
getRenderState(int32 state)
{
	uint32 val;
	RGBA rgba;
	switch(state){
	case TEXTURERASTER:
		return rwStateCache.texstage[0].raster;
	case TEXTUREADDRESS:
		if(rwStateCache.texstage[0].addressingU == rwStateCache.texstage[0].addressingV)
			val = rwStateCache.texstage[0].addressingU;
		else
			val = 0;	// invalid
		break;
	case TEXTUREADDRESSU:
		val = rwStateCache.texstage[0].addressingU;
		break;
	case TEXTUREADDRESSV:
		val = rwStateCache.texstage[0].addressingV;
		break;
	case TEXTUREFILTER:
		val = rwStateCache.texstage[0].filter;
		break;
	case VERTEXALPHA:
		val = rwStateCache.vertexAlpha;
		break;
	case SRCBLEND:
		val = rwStateCache.srcblend;
		break;
	case DESTBLEND:
		val = rwStateCache.destblend;
		break;
	case ZTESTENABLE:
		val = rwStateCache.ztest;
		break;
	case ZWRITEENABLE:
		val = rwStateCache.zwrite;
		break;
	case FOGENABLE:
		val = rwStateCache.fogEnable;
		break;
	case FOGCOLOR:
		convColor(&rgba, &uniformDraw.fogColor);
		val = RWRGBAINT(rgba.red, rgba.green, rgba.blue, rgba.alpha);
		break;
	case CULLMODE:
		val = rwStateCache.cullmode;
		break;
	case STENCILENABLE:
		val = rwStateCache.stencilenable;
		break;
	case STENCILFAIL:
		val = rwStateCache.stencilfail;
		break;
	case STENCILZFAIL:
		val = rwStateCache.stencilzfail;
		break;
	case STENCILPASS:
		val = rwStateCache.stencilpass;
		break;
	case STENCILFUNCTION:
		val = rwStateCache.stencilfunc;
		break;
	case STENCILFUNCTIONREF:
		val = rwStateCache.stencilref;
		break;
	case STENCILFUNCTIONMASK:
		val = rwStateCache.stencilmask;
		break;
	case STENCILFUNCTIONWRITEMASK:
		val = rwStateCache.stencilwritemask;
		break;
	case ALPHATESTFUNC:
		val = rwStateCache.alphaFunc;
		break;
	case ALPHATESTREF:
		val = (uint32)(alphaRef*255.0f);
		break;
	case GSALPHATEST:
		val = rwStateCache.gsalpha;
		break;
	case GSALPHATESTREF:
		val = rwStateCache.gsalpharef;
		break;
	default:
		val = 0;
	}
	return (void*)(uintptr)val;
}

static void
resetRenderState(void)
{
	rwStateCache.alphaFunc = ALPHAGREATEREQUAL;
	alphaFunc = 0;
	alphaRef = 10.0f/255.0f;
	uniformDraw.fogColor = { 1.0f, 1.0f, 1.0f, 1.0f };
	rwStateCache.fogEnable = 0;
	rwStateCache.gsalpha = 0;
	rwStateCache.gsalpharef = 128;
	rwStateCache.vertexAlpha = 0;
	rwStateCache.textureAlpha = 0;
	rwStateCache.alphaTestEnable = 0;
	rwStateCache.blendEnable = 0;
	rwStateCache.srcblend = BLENDSRCALPHA;
	rwStateCache.destblend = BLENDINVSRCALPHA;
	rwStateCache.zwrite = 1;
	rwStateCache.ztest = 1;
	rwStateCache.cullmode = CULLNONE;
	rwStateCache.stencilenable = 0;
	rwStateCache.stencilfail = STENCILKEEP;
	rwStateCache.stencilzfail = STENCILKEEP;
	rwStateCache.stencilpass = STENCILKEEP;
	rwStateCache.stencilfunc = STENCILALWAYS;
	rwStateCache.stencilref = 0;
	rwStateCache.stencilmask = 0xFFFFFFFF;
	rwStateCache.stencilwritemask = 0xFFFFFFFF;
	for(int i = 0; i < MAXNUMSTAGES; i++)
		rwStateCache.texstage[i].raster = nil;
	alphaStateDirty = true;
	fogStateDirty = true;
	for(int i = 0; i < UB_NUM; i++) uniformDirty[i] = true;
}

/*
 * Uniforms
 */

void
setWorldMatrix(Matrix *mat)
{
	convMatrix(&uniformObject.world, mat);
	uniformDirty[UB_OBJECT] = true;
}

int32
setLights(WorldLights *lightData)
{
	int i, n;
	Light *l;
	int32 bits;

	uniformObject.ambLight = lightData->ambient;
	bits = 0;
	if(lightData->numAmbients)
		bits |= VSLIGHT_AMBIENT;

	n = 0;
	for(i = 0; i < lightData->numDirectionals && i < 8; i++){
		l = lightData->directionals[i];
		uniformObject.lightParams[n].type = 1.0f;
		uniformObject.lightColor[n] = l->color;
		memcpy(&uniformObject.lightDirection[n], &l->getFrame()->getLTM()->at, sizeof(V3d));
		bits |= VSLIGHT_DIRECT;
		n++;
		if(n >= VK_MAX_LIGHTS)
			goto out;
	}

	for(i = 0; i < lightData->numLocals; i++){
		Light *l = lightData->locals[i];
		switch(l->getType()){
		case Light::POINT:
			uniformObject.lightParams[n].type = 2.0f;
			uniformObject.lightParams[n].radius = l->radius;
			uniformObject.lightColor[n] = l->color;
			memcpy(&uniformObject.lightPosition[n], &l->getFrame()->getLTM()->pos, sizeof(V3d));
			bits |= VSLIGHT_POINT;
			n++;
			if(n >= VK_MAX_LIGHTS)
				goto out;
			break;
		case Light::SPOT:
		case Light::SOFTSPOT:
			uniformObject.lightParams[n].type = 3.0f;
			uniformObject.lightParams[n].minusCosAngle = l->minusCosAngle;
			uniformObject.lightParams[n].radius = l->radius;
			uniformObject.lightColor[n] = l->color;
			memcpy(&uniformObject.lightPosition[n], &l->getFrame()->getLTM()->pos, sizeof(V3d));
			memcpy(&uniformObject.lightDirection[n], &l->getFrame()->getLTM()->at, sizeof(V3d));
			if(l->getType() == Light::SOFTSPOT)
				uniformObject.lightParams[n].hardSpot = 0.0f;
			else
				uniformObject.lightParams[n].hardSpot = 1.0f;
			bits |= VSLIGHT_SPOT;
			n++;
			if(n >= VK_MAX_LIGHTS)
				goto out;
			break;
		}
	}
	uniformObject.lightParams[n].type = 0.0f;
out:
	uniformDirty[UB_OBJECT] = true;
	return bits;
}

void
setProjectionMatrix(float32 *mat)
{
	memcpy(&uniformScene.proj, mat, 64);
	uniformDirty[UB_SCENE] = true;
}

void
setViewMatrix(float32 *mat)
{
	memcpy(&uniformScene.view, mat, 64);
	uniformDirty[UB_SCENE] = true;
}

void
setMaterial(const RGBA &color, const SurfaceProperties &surfaceprops, float extraSurfProp)
{
	convColor(&uniformDraw.matColor, &color);
	uniformDraw.surfProps[0] = surfaceprops.ambient;
	uniformDraw.surfProps[1] = surfaceprops.specular;
	uniformDraw.surfProps[2] = surfaceprops.diffuse;
	uniformDraw.surfProps[3] = extraSurfProp;
	uniformDirty[UB_DRAW] = true;
}

static void
updateStateUniforms(void)
{
	if(vkGsMode()){
		// 0x40 is what RW's PS2 driver tests against (TEST_1 = 0x5140b)
		float32 ref[3] = { gsTest == GSTEST_PASS ? 64.0f/128.0f : -1000.0f,
			gsTest == GSTEST_FAIL ? 64.0f/128.0f : 1000.0f,
			rwStateCache.texstage[0].raster ? 0.0f : 1.0f };
		// GSALPHATEST off: the game's own test
		if(!rwStateCache.gsalpha && rwStateCache.alphaTestEnable && alphaFunc == ALPHAGREATEREQUAL)
			ref[0] = alphaRef;
		if(memcmp(ref, uniformDraw.alphaRef, sizeof(ref)) != 0){
			memcpy(uniformDraw.alphaRef, ref, sizeof(ref));
			uniformDirty[UB_DRAW] = true;
		}
	}else if(alphaStateDirty){
		switch(alphaFunc){
		case ALPHAALWAYS:
		default:
			uniformDraw.alphaRef[0] = -1000.0f;
			uniformDraw.alphaRef[1] = 1000.0f;
			break;
		case ALPHAGREATEREQUAL:
			uniformDraw.alphaRef[0] = alphaRef;
			uniformDraw.alphaRef[1] = 1000.0f;
			break;
		case ALPHALESS:
			uniformDraw.alphaRef[0] = -1000.0f;
			uniformDraw.alphaRef[1] = alphaRef;
			break;
		}
		alphaStateDirty = false;
		uniformDirty[UB_DRAW] = true;
	}
	if(fogStateDirty){
		uniformDraw.fogData[0] = rwStateCache.fogStart;
		uniformDraw.fogData[1] = rwStateCache.fogEnd;
		uniformDraw.fogData[2] = 1.0f/(rwStateCache.fogStart - rwStateCache.fogEnd);
		uniformDraw.fogData[3] = rwStateCache.fogEnable ? 0.0f : 1.0f;
		fogStateDirty = false;
		uniformDirty[UB_DRAW] = true;
	}
}

/*
 * Camera matrices (from gl3device.cpp beginUpdate)
 */

void
beginUpdateMatrices(Camera *cam)
{
	float view[16], proj[16];
	Matrix inv;
	Matrix::invert(&inv, cam->getFrame()->getLTM());
	// Since we're looking into positive Z,
	// flip X to ge a left handed view space.
	view[0]  = -inv.right.x;
	view[1]  =  inv.right.y;
	view[2]  =  inv.right.z;
	view[3]  =  0.0f;
	view[4]  = -inv.up.x;
	view[5]  =  inv.up.y;
	view[6]  =  inv.up.z;
	view[7]  =  0.0f;
	view[8]  =  -inv.at.x;
	view[9]  =   inv.at.y;
	view[10] =  inv.at.z;
	view[11] =  0.0f;
	view[12] = -inv.pos.x;
	view[13] =  inv.pos.y;
	view[14] =  inv.pos.z;
	view[15] =  1.0f;
	memcpy(&cam->devView, &view, sizeof(RawMatrix));
	setViewMatrix(view);

	float32 invwx = 1.0f/cam->viewWindow.x;
	float32 invwy = 1.0f/cam->viewWindow.y;
	float32 invz = 1.0f/(cam->farPlane-cam->nearPlane);

	proj[0] = invwx;
	proj[1] = 0.0f;
	proj[2] = 0.0f;
	proj[3] = 0.0f;

	proj[4] = 0.0f;
	proj[5] = invwy;
	proj[6] = 0.0f;
	proj[7] = 0.0f;

	proj[8] = cam->viewOffset.x*invwx;
	proj[9] = cam->viewOffset.y*invwy;
	proj[12] = -proj[8];
	proj[13] = -proj[9];
	if(cam->projection == Camera::PERSPECTIVE){
		proj[10] = (cam->farPlane+cam->nearPlane)*invz;
		proj[11] = 1.0f;

		proj[14] = -2.0f*cam->nearPlane*cam->farPlane*invz;
		proj[15] = 0.0f;
	}else{
		proj[10] = 2.0f*invz;
		proj[11] = 0.0f;

		proj[14] = -(cam->farPlane+cam->nearPlane)*invz;
		proj[15] = 1.0f;
	}
	memcpy(&cam->devProj, &proj, sizeof(RawMatrix));
	setProjectionMatrix(proj);

	if(rwStateCache.fogStart != cam->fogPlane){
		rwStateCache.fogStart = cam->fogPlane;
		fogStateDirty = true;
	}
	if(rwStateCache.fogEnd != cam->farPlane){
		rwStateCache.fogEnd = cam->farPlane;
		fogStateDirty = true;
	}
}

/*
 * Shaders
 */

Shader *currentShader;
Shader *defaultShader, *defaultShader_noAT;
Shader *defaultShader_fullLight, *defaultShader_fullLight_noAT;
Shader *im2dShader, *im3dShader;
Shader *skinShader, *skinShader_noAT, *skinShader_fullLight, *skinShader_fullLight_noAT;
Shader *envShader, *envShader_noAT, *envShader_fullLight, *envShader_fullLight_noAT;
Shader *im2dOverrideShader;

// all shaders by id; built-in ones are 0..SH_NUM-1
static VkShaderData *shaderTable[VK_MAX_SHADERS];
static Shader builtinShaders[SH_NUM];
static VkShaderData builtinData[SH_NUM];
static int32 builtinLocations[SH_NUM][MAX_UNIFORMS];

VkShaderData*
vkGetShaderData(int32 id)
{
	return shaderTable[id];
}

int32
vkAllocShaderId(VkShaderData *sd)
{
	for(int32 i = SH_NUM; i < VK_MAX_SHADERS; i++)
		if(shaderTable[i] == nil){
			shaderTable[i] = sd;
			sd->id = i;
			return i;
		}
	return -1;
}

void
vkFreeShaderId(int32 id)
{
	if(id >= SH_NUM && id < VK_MAX_SHADERS)
		shaderTable[id] = nil;
}

void
Shader::use(void)
{
	if(this->vk->generic && this->vk->resolvedUniforms != uniformRegistry.numUniforms)
		vkResolveShaderUniforms(this);
	currentShader = this;
}

static VkShaderModule
makeModule(const uint32_t *code, size_t size)
{
	VkShaderModuleCreateInfo ci = {};
	ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	ci.codeSize = size;
	ci.pCode = code;
	VkShaderModule m;
	VKCHECK(vkCreateShaderModule(vkGlobals.device, &ci, nil, &m));
	return m;
}

#define MOD(x) makeModule(x, sizeof(x))

// the modules of the current mode
static void
loadBuiltinModules(void)
{
	bool gs = vkGsMode();
	VkShaderModule def = gs ? MOD(spv_default_gs_vs) : MOD(spv_default_vs);
	VkShaderModule defFL = gs ? MOD(spv_default_fl_gs_vs) : MOD(spv_default_fl_vs);
	VkShaderModule skin = gs ? MOD(spv_skin_gs_vs) : MOD(spv_skin_vs);
	VkShaderModule skinFL = gs ? MOD(spv_skin_fl_gs_vs) : MOD(spv_skin_fl_vs);
	VkShaderModule env = gs ? MOD(spv_env_gs_vs) : MOD(spv_env_vs);
	VkShaderModule envFL = gs ? MOD(spv_env_fl_gs_vs) : MOD(spv_env_fl_vs);
	VkShaderModule im2d = gs ? MOD(spv_im2d_gs_vs) : MOD(spv_im2d_vs);
	VkShaderModule im3d = gs ? MOD(spv_im3d_gs_vs) : MOD(spv_im3d_vs);
	VkShaderModule simple = gs ? MOD(spv_simple_gs_fs) : MOD(spv_simple_fs);
	VkShaderModule simpleNoAT = gs ? simple : MOD(spv_simple_noat_fs);
	VkShaderModule envfs = gs ? MOD(spv_env_gs_fs) : MOD(spv_env_fs);
	VkShaderModule envfsNoAT = gs ? envfs : MOD(spv_env_noat_fs);

	const uint32 IN_DEFAULT = 1<<0 | 1<<1 | 1<<2 | 1<<5;
	const uint32 IN_SKIN = IN_DEFAULT | 1<<3 | 1<<4;
	const uint32 IN_IM = 1<<0 | 1<<2 | 1<<5;
	struct { VkShaderModule vs, fs; uint32 in; } defs[SH_NUM] = {
		{ def, simple, IN_DEFAULT }, { def, simpleNoAT, IN_DEFAULT },
		{ defFL, simple, IN_DEFAULT }, { defFL, simpleNoAT, IN_DEFAULT },
		{ skin, simple, IN_SKIN }, { skin, simpleNoAT, IN_SKIN },
		{ skinFL, simple, IN_SKIN }, { skinFL, simpleNoAT, IN_SKIN },
		{ env, envfs, IN_DEFAULT }, { env, envfsNoAT, IN_DEFAULT },
		{ envFL, envfs, IN_DEFAULT }, { envFL, envfsNoAT, IN_DEFAULT },
		{ im2d, simple, IN_IM },
		{ im3d, simple, IN_IM },
	};
	for(int i = 0; i < SH_NUM; i++){
		builtinData[i].vs = defs[i].vs;
		builtinData[i].fs = defs[i].fs;
		builtinData[i].inputMask = defs[i].in;
	}
}

static void
destroyBuiltinModules(void)
{
	std::vector<VkShaderModule> mods;
	for(int i = 0; i < SH_NUM; i++){
		mods.push_back(builtinData[i].vs);
		mods.push_back(builtinData[i].fs);
	}
	for(size_t i = 0; i < mods.size(); i++){
		if(mods[i] == VK_NULL_HANDLE) continue;
		VkShaderModule m = mods[i];
		vkDestroyShaderModule(vkGlobals.device, m, nil);
		for(size_t j = i; j < mods.size(); j++)
			if(mods[j] == m) mods[j] = VK_NULL_HANDLE;
	}
}

// PS2 mode was switched on or off
void
vkReloadShaders(void)
{
	destroyBuiltinModules();
	loadBuiltinModules();
	alphaStateDirty = true;
}

void
vkCreateShaders(void)
{
	vkRegisterBuiltinUniforms();

	loadBuiltinModules();
	for(int i = 0; i < SH_NUM; i++){
		VkShaderData *sd = &builtinData[i];
		sd->id = i;
		sd->numTexStages = i >= SH_ENV && i <= SH_ENV_FL_NOAT ? 2 : 1;
		sd->generic = false;
		sd->blockSize = 0;
		sd->resolvedUniforms = 0;
		Shader *sh = &builtinShaders[i];
		sh->program = i;
		for(int j = 0; j < MAX_UNIFORMS; j++)
			builtinLocations[i][j] = -1;
		sh->uniformLocations = builtinLocations[i];
		sh->serialNums = nil;
		sh->numUniforms = MAX_UNIFORMS;
		sh->vk = sd;
		sd->shader = sh;
		shaderTable[i] = sd;
	}
	defaultShader = &builtinShaders[SH_DEFAULT];
	defaultShader_noAT = &builtinShaders[SH_DEFAULT_NOAT];
	defaultShader_fullLight = &builtinShaders[SH_DEFAULT_FL];
	defaultShader_fullLight_noAT = &builtinShaders[SH_DEFAULT_FL_NOAT];
	skinShader = &builtinShaders[SH_SKIN];
	skinShader_noAT = &builtinShaders[SH_SKIN_NOAT];
	skinShader_fullLight = &builtinShaders[SH_SKIN_FL];
	skinShader_fullLight_noAT = &builtinShaders[SH_SKIN_FL_NOAT];
	envShader = &builtinShaders[SH_ENV];
	envShader_noAT = &builtinShaders[SH_ENV_NOAT];
	envShader_fullLight = &builtinShaders[SH_ENV_FL];
	envShader_fullLight_noAT = &builtinShaders[SH_ENV_FL_NOAT];
	im2dShader = &builtinShaders[SH_IM2D];
	im3dShader = &builtinShaders[SH_IM3D];
	currentShader = defaultShader;

	resetRenderState();
}

// the final pass of PS2 mode, see recordOutput in vkdevice.cpp. The caller destroys them
VkShaderModule
vkOutputModule(bool vertex)
{
	return vertex ? MOD(spv_output_vs) : MOD(spv_output_fs);
}

void
vkDestroyShaders(void)
{
	// runtime compiled ones the user didn't destroy
	for(int i = SH_NUM; i < VK_MAX_SHADERS; i++)
		if(shaderTable[i])
			shaderTable[i]->shader->destroy();
	destroyBuiltinModules();
	for(int i = 0; i < SH_NUM; i++)
		shaderTable[i] = nil;
}

/*
 * Vertex layouts
 */

struct VertexLayout
{
	AttribDesc attribs[16];
	int32 numAttribs;
};
static std::vector<VertexLayout> vertexLayouts;

// GL style (type, size, normalized) to a VkFormat
static VkFormat
glAttribFormat(int32 type, int32 size, bool32 normalized)
{
	static const VkFormat f32[] = { VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT };
	static const VkFormat u8n[] = { VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R8G8B8A8_UNORM };
	static const VkFormat u8[] = { VK_FORMAT_R8_UINT, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8B8_UINT, VK_FORMAT_R8G8B8A8_UINT };
	static const VkFormat s8n[] = { VK_FORMAT_R8_SNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8B8_SNORM, VK_FORMAT_R8G8B8A8_SNORM };
	static const VkFormat s8[] = { VK_FORMAT_R8_SINT, VK_FORMAT_R8G8_SINT, VK_FORMAT_R8G8B8_SINT, VK_FORMAT_R8G8B8A8_SINT };
	static const VkFormat u16n[] = { VK_FORMAT_R16_UNORM, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16B16_UNORM, VK_FORMAT_R16G16B16A16_UNORM };
	static const VkFormat u16[] = { VK_FORMAT_R16_UINT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16B16_UINT, VK_FORMAT_R16G16B16A16_UINT };
	static const VkFormat s16n[] = { VK_FORMAT_R16_SNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16B16_SNORM, VK_FORMAT_R16G16B16A16_SNORM };
	static const VkFormat s16[] = { VK_FORMAT_R16_SINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16B16_SINT, VK_FORMAT_R16G16B16A16_SINT };
	static const VkFormat i32[] = { VK_FORMAT_R32_SINT, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32B32_SINT, VK_FORMAT_R32G32B32A32_SINT };
	static const VkFormat ui32[] = { VK_FORMAT_R32_UINT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32A32_UINT };
	if(size < 1 || size > 4) return VK_FORMAT_UNDEFINED;
	switch(type){
	case ATTRIBTYPE_FLOAT: return f32[size-1];
	case ATTRIBTYPE_UBYTE: return (normalized ? u8n : u8)[size-1];
	case ATTRIBTYPE_BYTE: return (normalized ? s8n : s8)[size-1];
	case ATTRIBTYPE_USHORT: return (normalized ? u16n : u16)[size-1];
	case ATTRIBTYPE_SHORT: return (normalized ? s16n : s16)[size-1];
	case ATTRIBTYPE_INT: return i32[size-1];
	case ATTRIBTYPE_UINT: return ui32[size-1];
	}
	return VK_FORMAT_UNDEFINED;
}

int32
vkRegisterVertexLayout(AttribDesc *attribs, int32 numAttribs)
{
	assert(numAttribs <= 16);
	AttribDesc conv[16];
	memcpy(conv, attribs, numAttribs*sizeof(AttribDesc));
	for(int32 i = 0; i < numAttribs; i++)
		if(conv[i].type >= ATTRIBTYPE_BYTE && conv[i].type <= ATTRIBTYPE_FLOAT){
			conv[i].type = glAttribFormat(conv[i].type, conv[i].size, conv[i].normalized);
			conv[i].size = 0;
			conv[i].normalized = 0;
		}
	attribs = conv;
	for(size_t i = 0; i < vertexLayouts.size(); i++){
		VertexLayout &l = vertexLayouts[i];
		if(l.numAttribs == numAttribs &&
		   memcmp(l.attribs, attribs, numAttribs*sizeof(AttribDesc)) == 0)
			return i;
	}
	VertexLayout l;
	memset(&l, 0, sizeof(l));
	memcpy(l.attribs, attribs, numAttribs*sizeof(AttribDesc));
	l.numAttribs = numAttribs;
	vertexLayouts.push_back(l);
	assert(vertexLayouts.size() < 256);
	return vertexLayouts.size()-1;
}

/*
 * Pipelines
 */

static std::unordered_map<uint64, VkPipeline> pipelines;
static VkPipeline boundPipelineRef(void);
static void resetBoundPipeline(void);

static VkBlendFactor blendMap[] = {
	VK_BLEND_FACTOR_ZERO,	// actually invalid
	VK_BLEND_FACTOR_ZERO,
	VK_BLEND_FACTOR_ONE,
	VK_BLEND_FACTOR_SRC_COLOR,
	VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
	VK_BLEND_FACTOR_SRC_ALPHA,
	VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
	VK_BLEND_FACTOR_DST_ALPHA,
	VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
	VK_BLEND_FACTOR_DST_COLOR,
	VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
	VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
};

static VkStencilOp stencilOpMap[] = {
	VK_STENCIL_OP_KEEP,	// actually invalid
	VK_STENCIL_OP_KEEP,
	VK_STENCIL_OP_ZERO,
	VK_STENCIL_OP_REPLACE,
	VK_STENCIL_OP_INCREMENT_AND_CLAMP,
	VK_STENCIL_OP_DECREMENT_AND_CLAMP,
	VK_STENCIL_OP_INVERT,
	VK_STENCIL_OP_INCREMENT_AND_WRAP,
	VK_STENCIL_OP_DECREMENT_AND_WRAP
};

static VkCompareOp stencilFuncMap[] = {
	VK_COMPARE_OP_NEVER,	// actually invalid
	VK_COMPARE_OP_NEVER,
	VK_COMPARE_OP_LESS,
	VK_COMPARE_OP_EQUAL,
	VK_COMPARE_OP_LESS_OR_EQUAL,
	VK_COMPARE_OP_GREATER,
	VK_COMPARE_OP_NOT_EQUAL,
	VK_COMPARE_OP_GREATER_OR_EQUAL,
	VK_COMPARE_OP_ALWAYS
};

// pipeline key bits
struct PipeKey
{
	uint32 shader : 7;
	uint32 topology : 3;
	uint32 layout : 8;
	uint32 blend : 1;
	uint32 src : 4;
	uint32 dst : 4;
	uint32 ztest : 1;
	uint32 zwrite : 1;
	uint32 cull : 2;
	uint32 stencil : 1;
	uint32 rt : 1;		// render to texture pass
	// stencil state, only meaningful with stencil == 1
	uint32 sfunc : 4;
	uint32 sfail : 4;
	uint32 szfail : 4;
	uint32 spass : 4;
	uint32 noColor : 1;	// only writes depth
};

static uint64
keyToInt(const PipeKey &k)
{
	uint64 v = 0;
	memcpy(&v, &k, sizeof(k) < 8 ? sizeof(k) : 8);
	return v;
}

// All a pipeline is made from, copied, so that another thread can make it
struct PipeDesc
{
	PipeKey k;
	VkShaderModule vs, fs;
	uint32 inputMask;
	bool generic;
	VertexLayout vl;
	VkRenderPass pass;
	VkSampleCountFlagBits samples;
};

static PipeDesc
describePipeline(const PipeKey &k)
{
	VkShaderData *sh = vkGetShaderData(k.shader);
	return PipeDesc{ k, sh->vs, sh->fs, sh->inputMask, sh->generic, vertexLayouts[k.layout],
		k.rt ? vkGlobals.targetPass : vkGlobals.renderPass,
		k.rt ? VK_SAMPLE_COUNT_1_BIT : vkGlobals.samples };
}

static VkPipeline
createPipeline(const PipeDesc &desc)
{
	const PipeKey &k = desc.k;
	const PipeDesc *sh = &desc;
	const VertexLayout &vl = desc.vl;

	// binding 0: the vertex data, binding 1: GL default attribute value
	VkVertexInputBindingDescription bind[2];
	bind[0].binding = 0;
	bind[0].stride = vl.numAttribs ? vl.attribs[0].stride : 0;
	bind[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	bind[1].binding = 1;
	bind[1].stride = 16;
	bind[1].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
	VkVertexInputAttributeDescription attr[16];
	uint32 numAttr = 0;
	uint32 have = 0;
	for(int i = 0; i < vl.numAttribs; i++){
		const AttribDesc *a = &vl.attribs[i];
		if((sh->inputMask & (1<<a->index)) == 0)
			continue;
		attr[numAttr].location = a->index;
		attr[numAttr].binding = 0;
		attr[numAttr].format = (VkFormat)a->type;
		attr[numAttr].offset = a->offset;
		numAttr++;
		have |= 1<<a->index;
	}
	bool needDummy = false;
	for(uint32 loc = 0; loc < 16; loc++){
		if((sh->inputMask & (1<<loc)) == 0 || (have & (1<<loc)))
			continue;
		attr[numAttr].location = loc;
		attr[numAttr].binding = 1;
		// indices are the only integer input of the built-in shaders; zero them.
		// The runtime compiled (GL style) shaders declare them as vec4: 16 zero bytes, read as float
		bool intIn = loc == ATTRIB_INDICES && !sh->generic;
		attr[numAttr].format = intIn ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT;
		attr[numAttr].offset = loc == ATTRIB_INDICES ? 16 : 0;
		numAttr++;
		needDummy = true;
	}
	VkPipelineVertexInputStateCreateInfo vi = {};
	vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vi.vertexBindingDescriptionCount = needDummy ? 2 : 1;
	vi.pVertexBindingDescriptions = bind;
	vi.vertexAttributeDescriptionCount = numAttr;
	vi.pVertexAttributeDescriptions = attr;

	VkPipelineRasterizationStateCreateInfo rs = {};
	rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rs.polygonMode = VK_POLYGON_MODE_FILL;
	rs.cullMode = k.cull == 0 ? VK_CULL_MODE_NONE :
		k.cull == 1 ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_FRONT_BIT;
	// with the negative viewport height this matches GL
	rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rs.lineWidth = 1.0f;

	VkPipelineDepthStencilStateCreateInfo ds = {};
	ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	// RW: no z test but z write means test always
	ds.depthTestEnable = k.ztest || k.zwrite;
	ds.depthWriteEnable = k.zwrite;
	ds.depthCompareOp = k.ztest ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_ALWAYS;
	ds.stencilTestEnable = k.stencil;
	VkStencilOpState so = {};
	so.failOp = stencilOpMap[k.sfail];
	so.passOp = stencilOpMap[k.spass];
	so.depthFailOp = stencilOpMap[k.szfail];
	so.compareOp = stencilFuncMap[k.sfunc];
	ds.front = so;
	ds.back = so;

	VkPipelineColorBlendAttachmentState cba = {};
	cba.blendEnable = k.blend;
	cba.srcColorBlendFactor = blendMap[k.src];
	cba.dstColorBlendFactor = blendMap[k.dst];
	cba.colorBlendOp = VK_BLEND_OP_ADD;
	cba.srcAlphaBlendFactor = blendMap[k.src];
	cba.dstAlphaBlendFactor = blendMap[k.dst];
	cba.alphaBlendOp = VK_BLEND_OP_ADD;
	cba.colorWriteMask = k.noColor ? 0 : 0xF;

	VkDynamicState dyn[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
		VK_DYNAMIC_STATE_STENCIL_WRITE_MASK
	};
	VkPipelineDynamicStateCreateInfo dy = {};
	dy.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dy.dynamicStateCount = 5;
	dy.pDynamicStates = dyn;

	RwvkPipeline state = {vkGlobals.pipeLayout, desc.pass,
	                      nil, sh->vs, sh->fs, (VkPrimitiveTopology)k.topology,
	                      desc.samples, &vi, &rs, &ds, &cba, &dy};
	VkPipeline p;
	VKCHECK(rwvkCreatePipeline(vkGlobals.device, vkGlobals.pipeCache, &state, &p));
	return p;
}

/*
 * Persistent pipelines: the driver's cache (pipelines.bin) and what pipelines were
 * used (pipelines.keys), so they can all be created at startup instead of in the
 * middle of a frame. Shader ids and layout indices aren't stable across runs, so
 * records name shaders by built-in id or source hash and contain the vertex layout.
 */

struct PipeRecord
{
	uint64 shaderHash;	// 0: built-in
	uint32 builtinId;
	uint32 numAttribs;
	uint64 keyBits;		// PipeKey with shader and layout 0
	AttribDesc attribs[16];
};
enum { PIPEREC_MAGIC = 0x50524b56, PIPEREC_VERSION = 1, MAX_PIPERECS = 8192 };	// "VKRP"

static std::vector<PipeRecord> pipeRecords;
static bool pipeRecordsLoaded;
static int32 newPipelines;	// since the last save
static int32 framesSinceSave;

static std::string
cacheFile(const char *name)
{
	return std::string(vkCacheDir()) + "/" + name;
}

static bool
readFile(const std::string &path, std::vector<uint8> *data)
{
	FILE *f = fopen(path.c_str(), "rb");
	if(f == nil)
		return false;
	fseek(f, 0, SEEK_END);
	long sz = ftell(f);
	fseek(f, 0, SEEK_SET);
	bool ok = sz > 0;
	if(ok){
		data->resize(sz);
		ok = fread(data->data(), 1, sz, f) == (size_t)sz;
	}
	fclose(f);
	return ok;
}

static bool
writeFile(const std::string &path, const void *data, size_t size)
{
	std::string tmp = path + ".tmp";
	FILE *f = fopen(tmp.c_str(), "wb");
	if(f == nil)
		return false;
	bool ok = fwrite(data, 1, size, f) == size;
	ok = fclose(f) == 0 && ok;
	if(ok)
		ok = rename(tmp.c_str(), path.c_str()) == 0;
	else
		remove(tmp.c_str());
	return ok;
}

// header of VkPipelineCache data, checked so a cache from another GPU/driver isn't passed on
void
vkLoadPipelineCacheData(std::vector<uint8> *data)
{
	data->clear();
	if(!readFile(cacheFile("pipelines.bin"), data))
		return;
	if(data->size() < 16 + VK_UUID_SIZE){
		data->clear();
		return;
	}
	uint32 hdr[4];
	memcpy(hdr, data->data(), 16);
	if(hdr[0] < 16 + VK_UUID_SIZE || hdr[1] != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
	   hdr[2] != vkGlobals.props.vendorID || hdr[3] != vkGlobals.props.deviceID ||
	   memcmp(data->data() + 16, vkGlobals.props.pipelineCacheUUID, VK_UUID_SIZE) != 0)
		data->clear();
}

static bool
warmEnabled(void)
{
	static const bool on = getenv("RW_VK_WARM") == nil || atoi(getenv("RW_VK_WARM")) != 0;
	return on;
}

#include "vkpipelist.inc"	// pipeDefaults
static void loadPipeFile(void);

static void
loadPipeRecords(void)
{
	pipeRecordsLoaded = true;
	loadPipeFile();
	if(!warmEnabled())
		return;
	// the shipped list: "shader-hash built-in-id key attributes", then six numbers each
	for(const char *line : pipeDefaults){
		PipeRecord r;
		memset(&r, 0, sizeof(r));
		unsigned long long hash, key;
		int used;
		if(sscanf(line, "%llx %u %llx %u%n", &hash, &r.builtinId, &key, &r.numAttribs, &used) != 4 || r.numAttribs > 16)
			continue;
		r.shaderHash = hash;
		r.keyBits = key;
		bool ok = true;
		for(uint32 i = 0; i < r.numAttribs && ok; i++){
			line += used;
			AttribDesc &a = r.attribs[i];
			ok = sscanf(line, "%u %d %d %d %u %u%n", &a.index, &a.type, &a.normalized, &a.size, &a.stride, &a.offset, &used) == 6;
		}
		for(PipeRecord &o : pipeRecords)
			ok = ok && memcmp(&o, &r, sizeof(r)) != 0;
		if(ok && pipeRecords.size() < MAX_PIPERECS)
			pipeRecords.push_back(r);
	}
}

static void
loadPipeFile(void)
{
	std::vector<uint8> d;
	if(!readFile(cacheFile("pipelines.keys"), &d) || d.size() < 12)
		return;
	uint32 hdr[3];
	memcpy(hdr, d.data(), 12);
	if(hdr[0] != PIPEREC_MAGIC || hdr[1] != PIPEREC_VERSION || hdr[2] > MAX_PIPERECS ||
	   d.size() != 12 + hdr[2]*sizeof(PipeRecord))
		return;
	pipeRecords.resize(hdr[2]);
	memcpy(pipeRecords.data(), d.data()+12, hdr[2]*sizeof(PipeRecord));
}

static PipeRecord
makeRecord(const PipeKey &k)
{
	PipeRecord r;
	memset(&r, 0, sizeof(r));
	VkShaderData *sd = vkGetShaderData(k.shader);
	r.shaderHash = sd->generic ? sd->hash : 0;
	r.builtinId = sd->generic ? 0 : sd->id;
	VertexLayout &vl = vertexLayouts[k.layout];
	r.numAttribs = vl.numAttribs;
	memcpy(r.attribs, vl.attribs, sizeof(r.attribs));
	PipeKey kk = k;
	kk.shader = 0;
	kk.layout = 0;
	r.keyBits = keyToInt(kk);
	return r;
}

static void
recordPipeline(const PipeKey &k)
{
	if(!pipeRecordsLoaded)
		loadPipeRecords();
	if(pipeRecords.size() >= MAX_PIPERECS)
		return;
	PipeRecord r = makeRecord(k);
	for(PipeRecord &o : pipeRecords)
		if(memcmp(&o, &r, sizeof(r)) == 0)
			return;
	pipeRecords.push_back(r);
	newPipelines++;
}

/*
 * Pipelines made ahead by a thread of their own: the ones recorded in earlier runs and the
 * shipped list's. A draw that needs one early takes it from the queue and makes it itself, or
 * waits for the one being made. The thread also writes the cache files, which take long on an SD card.
 * RW_VK_WARM=0: as before, the recorded ones at the start and everything else in the frame that needs it.
 */

struct WarmState
{
	struct Job { uint64 key; PipeDesc desc; };
	std::mutex mutex;
	std::condition_variable work, done;
	std::deque<Job> jobs;
	std::vector<std::pair<uint64, VkPipeline>> made;
	std::function<void(void)> save;
	uint64 building;
	bool busy, stop;
};
// never destroyed: an exit without a shutdown would destroy it under the thread
static WarmState &warm = *new WarmState();
static std::thread *warmThread;

static void
warmLoop(void)
{
#ifdef __linux__
	setpriority(PRIO_PROCESS, syscall(SYS_gettid), 5);	// the game comes first
#endif
	std::unique_lock<std::mutex> lock(warm.mutex);
	for(;;){
		warm.work.wait(lock, []{ return warm.stop || !warm.jobs.empty() || warm.save; });
		if(warm.stop)
			return;
		if(warm.jobs.empty()){
			std::function<void(void)> save;
			save.swap(warm.save);
			lock.unlock();
			save();
			lock.lock();
			continue;
		}
		WarmState::Job job = warm.jobs.front();
		warm.jobs.pop_front();
		warm.building = job.key;
		warm.busy = true;
		lock.unlock();
		VkPipeline p = createPipeline(job.desc);
		lock.lock();
		warm.busy = false;
		warm.made.push_back({ job.key, p });
		warm.done.notify_all();
	}
}

static void
warmStart(void)
{
	if(warmThread == nil)
		warmThread = new std::thread(warmLoop);
}

// with the mutex held
static void
warmTake(void)
{
	for(auto &m : warm.made){
		pipelines[m.first] = m.second;
		newPipelines++;	// the driver's cache has grown
	}
	warm.made.clear();
}

// The pipeline if it's made or being made. Else the caller makes it.
static VkPipeline
warmFind(uint64 key)
{
	if(warmThread == nil)
		return VK_NULL_HANDLE;
	std::unique_lock<std::mutex> lock(warm.mutex);
	warm.done.wait(lock, [key]{ return !(warm.busy && warm.building == key); });
	warmTake();
	auto it = pipelines.find(key);
	if(it != pipelines.end())
		return it->second;
	for(auto j = warm.jobs.begin(); j != warm.jobs.end(); ++j)
		if(j->key == key){
			warm.jobs.erase(j);
			break;
		}
	return VK_NULL_HANDLE;
}

// Forget the queued pipelines of a shader and wait for the one being made
static void
warmForget(int32 id)
{
	if(warmThread == nil)
		return;
	std::unique_lock<std::mutex> lock(warm.mutex);
	for(auto j = warm.jobs.begin(); j != warm.jobs.end();)
		if((int32)(j->key & 0x7F) == id)
			j = warm.jobs.erase(j);
		else
			++j;
	warm.done.wait(lock, [id]{ return !(warm.busy && (int32)(warm.building & 0x7F) == id); });
	warmTake();
}

static void
warmStop(void)
{
	if(warmThread == nil)
		return;
	{
		std::lock_guard<std::mutex> lock(warm.mutex);
		warm.jobs.clear();
		warm.stop = true;
		warm.work.notify_one();
	}
	warmThread->join();
	delete warmThread;
	warmThread = nil;
	warm.stop = false;
	if(warm.save){	// not written yet: the next save does it
		warm.save = nullptr;
		newPipelines++;
	}
	warmTake();
}

// create the recorded pipelines of a shader, or of all built-in shaders
void
vkPrewarmPipelines(VkShaderData *sd)
{
	if(!pipeRecordsLoaded)
		loadPipeRecords();
	int32 n = 0;
	for(PipeRecord &r : pipeRecords){
		int32 id;
		if(sd == nil){
			if(r.shaderHash != 0 || r.builtinId >= SH_NUM)
				continue;
			id = r.builtinId;
		}else{
			if(r.shaderHash != sd->hash)
				continue;
			id = sd->id;
		}
		if(r.numAttribs > 16)
			continue;
		PipeKey k;
		memset(&k, 0, sizeof(k));
		memcpy(&k, &r.keyBits, sizeof(k) < 8 ? sizeof(k) : 8);
		k.shader = id;
		k.layout = vkRegisterVertexLayout(r.attribs, r.numAttribs);
		uint64 key = keyToInt(k);
		if(pipelines.count(key))
			continue;
		n++;
		if(!warmEnabled()){
			pipelines[key] = createPipeline(describePipeline(k));
			continue;
		}
		warmStart();
		std::lock_guard<std::mutex> lock(warm.mutex);
		bool known = warm.busy && warm.building == key;
		for(auto &j : warm.jobs)
			known = known || j.key == key;
		for(auto &m : warm.made)
			known = known || m.first == key;
		if(!known)
			warm.jobs.push_back({ key, describePipeline(k) });
		warm.work.notify_one();
	}
	if(n && getenv("RW_VK_VERBOSE"))
		fprintf(stderr, "librw vulkan: %s %d pipelines\n", warmEnabled() ? "queued" : "prewarmed", n);
}

void
vkPrewarmAllPipelines(void)
{
	vkPrewarmPipelines(nil);
	for(int i = SH_NUM; i < VK_MAX_SHADERS; i++)
		if(shaderTable[i])
			vkPrewarmPipelines(shaderTable[i]);
}

static void
savePipelineState(const std::vector<PipeRecord> &records)
{
	size_t sz = 0;
	if(vkGetPipelineCacheData(vkGlobals.device, vkGlobals.pipeCache, &sz, nil) == VK_SUCCESS && sz){
		std::vector<uint8> d(sz);
		if(vkGetPipelineCacheData(vkGlobals.device, vkGlobals.pipeCache, &sz, d.data()) == VK_SUCCESS)
			writeFile(cacheFile("pipelines.bin"), d.data(), sz);
	}
	std::vector<uint8> d(12 + records.size()*sizeof(PipeRecord));
	uint32 hdr[3] = { PIPEREC_MAGIC, PIPEREC_VERSION, (uint32)records.size() };
	memcpy(d.data(), hdr, 12);
	memcpy(d.data()+12, records.data(), records.size()*sizeof(PipeRecord));
	writeFile(cacheFile("pipelines.keys"), d.data(), d.size());
}

void
vkSavePipelineState(void)
{
	warmStop();
	framesSinceSave = 0;
	if(newPipelines == 0)
		return;
	newPipelines = 0;
	savePipelineState(pipeRecords);
}

// games are often killed rather than closed, so save some time after new pipelines appeared
void
vkPipelineStateTick(void)
{
	if(warmThread){
		std::lock_guard<std::mutex> lock(warm.mutex);
		warmTake();
	}
	if(newPipelines == 0)
		return;
	if(++framesSinceSave >= 600){
		if(warmEnabled()){
			framesSinceSave = 0;
			newPipelines = 0;
			warmStart();
			std::lock_guard<std::mutex> lock(warm.mutex);
			warm.save = [records = pipeRecords]{ savePipelineState(records); };
			warm.work.notify_one();
		}else
			vkSavePipelineState();
	}
}

void
vkDestroyPipelinesOfShader(int32 id)
{
	warmForget(id);
	bool any = false;
	for(auto &kv : pipelines)
		if((int32)(kv.first & 0x7F) == id){
			any = true;
			break;
		}
	if(!any)
		return;
	// pipelines may still be in use
	vkFlushUploadsAndWait();
	VKCHECK(vkDeviceWaitIdle(vkGlobals.device));
	for(auto it = pipelines.begin(); it != pipelines.end();){
		if((int32)(it->first & 0x7F) == id){
			if(it->second == boundPipelineRef())
				resetBoundPipeline();
			vkDestroyPipeline(vkGlobals.device, it->second, nil);
			it = pipelines.erase(it);
		}else
			++it;
	}
}

void
vkDestroyPipelines(void)
{
	warmStop();
	for(auto &kv : pipelines)
		vkDestroyPipeline(vkGlobals.device, kv.second, nil);
	pipelines.clear();
}

/*
 * Drawing
 */

static VkPipeline boundPipeline;
static VkPipeline boundPipelineRef(void) { return boundPipeline; }
static void resetBoundPipeline(void) { boundPipeline = VK_NULL_HANDLE; }
static VkDescriptorSet boundUboSet;
static uint32 uboOffsets[UB_NUM_BINDINGS];
static bool uboOffsetsDirty;
static VkBuffer boundVbuf, boundIbuf;
static VkDeviceSize boundVoff, boundIoff;
static uint32 boundStencilRef, boundStencilMask, boundStencilWriteMask;
bool vkGsMode(void);
static VkViewport curViewport;

// called when the render pass begins: nothing is bound in a new command buffer
void
vkResetDrawState(void)
{
	boundPipeline = VK_NULL_HANDLE;
	boundUboSet = VK_NULL_HANDLE;
	boundTexSet[0] = boundTexSet[1] = VK_NULL_HANDLE;
	texDirty[0] = texDirty[1] = true;
	lastNumTexStages = 0;
	boundVbuf = boundIbuf = VK_NULL_HANDLE;
	boundStencilRef = boundStencilMask = boundStencilWriteMask = ~0u;
	for(int i = 0; i < UB_NUM; i++) uniformDirty[i] = true;
	uboOffsetsDirty = true;
	VkCommandBuffer cmd = vkGetDrawCmd();
	VkBuffer dummy = vkGlobals.dummyVbuf;
	VkDeviceSize zero = 0;
	vkCmdBindVertexBuffers(cmd, 1, 1, &dummy, &zero);
	if(curViewport.width > 0.0f)	// not set yet: width 0 is invalid
		vkCmdSetViewport(cmd, 0, 1, &curViewport);
}

void
vkSetViewportRect(int x, int y, int w, int h)
{
	// an empty viewport is invalid in Vulkan
	if(w < 1) w = 1;
	if(h < 1) h = 1;
	// negative height flips y to match GL
	curViewport.x = x;
	curViewport.y = y + h;
	curViewport.width = w;
	curViewport.height = -h;
	curViewport.minDepth = 0.0f;
	curViewport.maxDepth = 1.0f;
	if(vkGsMode()){
		// The GS samples at a pixel's corner, Vulkan at its centre
		static float t = getenv("RW_VK_PS2_OFS") ? atof(getenv("RW_VK_PS2_OFS")) : 0.5f;
		curViewport.x += t;
		curViewport.y += t;
	}
	VkCommandBuffer cmd = vkGetDrawCmd();
	vkCmdSetViewport(cmd, 0, 1, &curViewport);
	VkRect2D sc;
	sc.offset = { x < 0 ? 0 : x, y < 0 ? 0 : y };
	sc.extent = { (uint32)w, (uint32)h };
	vkCmdSetScissor(cmd, 0, 1, &sc);
}

void
vkSetVertexBuffers(VkBuffer vbuf, VkDeviceSize voff, VkBuffer ibuf, VkDeviceSize ioff)
{
	VkCommandBuffer cmd = vkGetDrawCmd();
	if(vbuf != boundVbuf || voff != boundVoff){
		vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &voff);
		boundVbuf = vbuf;
		boundVoff = voff;
	}
	if(ibuf && (ibuf != boundIbuf || ioff != boundIoff)){
		vkCmdBindIndexBuffer(cmd, ibuf, ioff, VK_INDEX_TYPE_UINT16);
		boundIbuf = ibuf;
		boundIoff = ioff;
	}
}

static uint32
samplerKey(int stage)
{
	RwRasterStateCache *ts = &rwStateCache.texstage[stage];
	int32 aniso = ts->maxAniso > 1 ? ts->maxAniso : 1;
	return ts->filter | ts->addressingU<<4 | ts->addressingV<<8 | aniso<<12;
}

static void
flushUniforms(VkCommandBuffer cmd, VkShaderData *sd)
{
	static const uint32 sizes[UB_NUM] = {
		sizeof(UniformScene), sizeof(UniformObject),
		sizeof(UniformDraw), sizeof(UniformBones)
	};
	const void *data[UB_NUM] = { &uniformScene, &uniformObject, &uniformDraw, &uniformBones };
	uint32 align = vkGlobals.props.limits.minUniformBufferOffsetAlignment;
	if(align < 16) align = 16;

	updateStateUniforms();
	// writing a block can move the ring to a new buffer which
	// makes everything dirty again
	for(;;){
		VkDescriptorSet set = VK_NULL_HANDLE;
		bool restart = false;
		bool generic = sd->generic && sd->blockSize;
		if(generic){
			// packed from the registry for every draw
			VkBuffer buf;
			VkDeviceSize off;
			VkDescriptorSet before = vkCurrentUboSet();
			uint8 *dst = (uint8*)vkRingAlloc(sd->blockSize, align, &buf, &off, VK_GENERIC_UBO_RANGE);
			if(vkCurrentUboSet() != before)
				uboOffsetsDirty = true;	// everything is dirty now and goes to the new chunk
			vkPackGenericUniforms(sd, dst);
			uboOffsets[UB_GENERIC] = off;
			uboOffsetsDirty = true;
		}
		for(int i = 0; i < UB_NUM; i++){
			if(!uniformDirty[i])
				continue;
			VkBuffer buf;
			VkDeviceSize off;
			VkDescriptorSet before = vkCurrentUboSet();
			void *dst = vkRingAlloc(sizes[i], align, &buf, &off);
			if(vkCurrentUboSet() != before && (i != 0 || generic)){
				restart = true;
				break;
			}
			memcpy(dst, data[i], sizes[i]);
			uniformDirty[i] = false;
			uboOffsets[i] = off;
			uboOffsetsDirty = true;
		}
		if(restart)
			continue;
		set = vkCurrentUboSet();
		if(set != boundUboSet || uboOffsetsDirty){
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vkGlobals.pipeLayout,
				0, 1, &set, UB_NUM_BINDINGS, uboOffsets);
			boundUboSet = set;
			uboOffsetsDirty = false;
		}
		break;
	}
}

static void
flushTextures(VkCommandBuffer cmd, int numStages)
{
	for(int i = 0; i < numStages; i++){
		if(!texDirty[i] && boundTexSet[i])
			continue;
		Raster *r = rwStateCache.texstage[i].raster;
		VkDescriptorSet set = r ? vkGetRasterSet(r, samplerKey(i)) : vkGetWhiteSet();
		if(set != boundTexSet[i]){
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vkGlobals.pipeLayout,
				1+i, 1, &set, 0, nil);
			boundTexSet[i] = set;
		}
		texDirty[i] = false;
	}
}

static int32 lastDrawLayout = -1;

static void
drawPass(VkPrimitiveTopology topo, int32 layout, uint32 count, uint32 first, bool indexed)
{
	VkCommandBuffer cmd = vkGetDrawCmd();
	VkShaderData *sh = currentShader->vk;

	PipeKey k;
	memset(&k, 0, sizeof(k));
	k.shader = sh->id;
	k.rt = vkRenderingToTarget() ? 1 : 0;
	k.topology = topo;
	k.layout = layout;
	k.blend = rwStateCache.blendEnable ? 1 : 0;
	if(k.blend){
		k.src = rwStateCache.srcblend;
		k.dst = rwStateCache.destblend;
	}
	k.ztest = rwStateCache.ztest ? 1 : 0;
	k.zwrite = rwStateCache.zwrite && gsTest != GSTEST_FAIL && !gsColorOnly ? 1 : 0;
	k.noColor = gsDepthOnly;
	k.cull = rwStateCache.cullmode == CULLBACK ? 1 :
		rwStateCache.cullmode == CULLFRONT ? 2 : 0;
	if(vkGsMode() || ps2::haveNativeGeometry)	// the GS can't cull, and PS2 models have faces of both windings
		k.cull = 0;
	k.stencil = rwStateCache.stencilenable ? 1 : 0;
	if(k.stencil){
		k.sfunc = rwStateCache.stencilfunc;
		k.sfail = rwStateCache.stencilfail;
		k.szfail = rwStateCache.stencilzfail;
		k.spass = rwStateCache.stencilpass;
	}
	uint64 key = keyToInt(k);
	VkPipeline p;
	auto it = pipelines.find(key);
	if(it == pipelines.end()){
		p = warmFind(key);
		if(p == VK_NULL_HANDLE)
			p = createPipeline(describePipeline(k));
		pipelines[key] = p;
		recordPipeline(k);
	}else
		p = it->second;
	if(p != boundPipeline){
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
		boundPipeline = p;
	}
	if(k.stencil){
		if(boundStencilRef != rwStateCache.stencilref){
			vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, rwStateCache.stencilref);
			boundStencilRef = rwStateCache.stencilref;
		}
		if(boundStencilMask != rwStateCache.stencilmask){
			vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, rwStateCache.stencilmask);
			boundStencilMask = rwStateCache.stencilmask;
		}
		if(boundStencilWriteMask != rwStateCache.stencilwritemask){
			vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, rwStateCache.stencilwritemask);
			boundStencilWriteMask = rwStateCache.stencilwritemask;
		}
	}else if(boundStencilRef == ~0u){
		// pipelines declare these dynamic, so they need some value
		vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
		vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, ~0u);
		vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, ~0u);
		boundStencilRef = 0;
		boundStencilMask = boundStencilWriteMask = ~0u;
	}

	flushUniforms(cmd, sh);
	// The Mali blob builds a draw's texture table only up to the pipeline's
	// texture count and reuses it while no set is rebound: going from a one-texture
	// pipeline to a two-texture one without a rebind leaves texture 1 empty
	// (DATA_INVALID_FAULT). Rebind whenever the count changes.
	if(sh->numTexStages != lastNumTexStages){
		boundTexSet[0] = boundTexSet[1] = VK_NULL_HANDLE;
		lastNumTexStages = sh->numTexStages;
	}
	flushTextures(cmd, sh->numTexStages);

	rwvkRecordDraw(cmd, nil, VK_NULL_HANDLE, 0, first, count, indexed);
	lastDrawLayout = layout;
}

void
vkDraw(VkPrimitiveTopology topo, int32 layout, uint32 count, uint32 first, bool indexed)
{
	if(!vkBeginRendering())
		return;
	// On the PS2 pixels that fail the alpha test are still drawn, they only don't write
	// depth (AFAIL = FB_ONLY). That takes two draws, unless there's nothing to fail or
	// no depth is written anyway. The game's own (PC) alpha test isn't used,
	// unless GSALPHATEST is off.
	gsTest = GSTEST_ALWAYS;
	if(vkGsMode() && rwStateCache.gsalpha && rwStateCache.alphaTestEnable && rwStateCache.zwrite && !rwStateCache.stencilenable){
		if(vkFlatDraw){
			// Text is drawn with its shadow. The split above would put faint pixels of
			// the shadow over the letters, so do the colours in order, then the depth.
			gsColorOnly = true;
			drawPass(topo, layout, count, first, indexed);
			gsColorOnly = false;
			gsTest = GSTEST_PASS;
			gsDepthOnly = true;
			drawPass(topo, layout, count, first, indexed);
			gsDepthOnly = false;
			gsTest = GSTEST_ALWAYS;
			return;
		}
		gsTest = GSTEST_PASS;
		drawPass(topo, layout, count, first, indexed);
		gsTest = GSTEST_FAIL;
	}
	drawPass(topo, layout, count, first, indexed);
	gsTest = GSTEST_ALWAYS;
}

}
}

#endif
