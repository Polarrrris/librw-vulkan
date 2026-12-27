// librw GL3 platform on Vulkan: rasters (textures), samplers, texture descriptor sets.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <vector>
#include <unordered_map>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#ifdef RW_VULKAN

#include "rwvkimpl.h"

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace gl3 {

int32 nativeRasterOffset;
int32 vkLosslessTextures;	// > 0: textures written now must not be transcoded to ASTC

// Everything is stored as RGBA8, like the GL3 backend does on GLES.
// Locked level data is 4 bytes per pixel.

// natras->internalFormat holds the VkFormat of compressed rasters, 0 otherwise
static int32
minDimension(Raster *raster)
{
	return GETGL3RASTEREXT(raster)->isCompressed ? 4 : 1;
}

// a DXT texture whose image is in another format
static bool
convertedDxt(Gl3Raster *natras)
{
	return natras->isCompressed && natras->vk->format != (VkFormat)natras->internalFormat;
}

static uint32
getLevelSize(Raster *raster, int32 level)
{
	int i;
	int w = raster->originalWidth;
	int h = raster->originalHeight;
	int s = raster->originalStride;
	int minDim = minDimension(raster);
	for(i = 0; i < level; i++){
		if(w > minDim){
			w /= 2;
			s /= 2;
		}
		if(h > minDim)
			h /= 2;
	}
	return s*h;
}

/*
 * Samplers
 */

// key: filter | addrU<<4 | addrV<<8 | maxAniso<<12, plus a bit for mipmapped images
static std::unordered_map<uint32, VkSampler> samplers;

static VkSampler
getSampler(uint32 key, bool mip)
{
	uint32 filter = key & 0xF;
	uint32 addrU = (key>>4) & 0xF;
	uint32 addrV = (key>>8) & 0xF;
	uint32 aniso = (key>>12) & 0x1F;
	uint32 fullKey = key | (mip ? 0x80000000u : 0);
	auto it = samplers.find(fullKey);
	if(it != samplers.end())
		return it->second;

	static const VkSamplerAddressMode addrMap[] = {
		VK_SAMPLER_ADDRESS_MODE_REPEAT,	// GL default
		VK_SAMPLER_ADDRESS_MODE_REPEAT,
		VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
		VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
	};
	if(addrU > 4) addrU = 0;
	if(addrV > 4) addrV = 0;

	VkSamplerCreateInfo sci = {};
	sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	// see filterConvMap_NoMIP/MIP in gl3device.cpp
	bool linear = filter == 0 || filter == Texture::LINEAR || filter == Texture::MIPLINEAR ||
		filter == Texture::LINEARMIPLINEAR;
	sci.magFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
	sci.minFilter = sci.magFilter;
	sci.addressModeU = addrMap[addrU];
	sci.addressModeV = addrMap[addrV];
	sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
	sci.minLod = 0.0f;
	if(mip && filter >= Texture::MIPNEAREST){
		sci.mipmapMode = filter == Texture::LINEARMIPNEAREST || filter == Texture::LINEARMIPLINEAR ?
			VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
		sci.maxLod = VK_LOD_CLAMP_NONE;
	}else{
		sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
		sci.maxLod = 0.0f;
	}
	if(aniso > 1 && vkGlobals.features.samplerAnisotropy){
		sci.anisotropyEnable = VK_TRUE;
		float m = vkGlobals.props.limits.maxSamplerAnisotropy;
		sci.maxAnisotropy = aniso < m ? aniso : m;
	}
	VkSampler smp;
	VKCHECK(vkCreateSampler(vkGlobals.device, &sci, nil, &smp));
	samplers[fullKey] = smp;
	return smp;
}

void
vkDestroySamplers(void)
{
	for(auto &kv : samplers)
		vkDestroySampler(vkGlobals.device, kv.second, nil);
	samplers.clear();
}

/*
 * Images
 */

static void makeImage(VkRasterData *vr);

static VkRasterData*
createImage(int32 width, int32 height, int32 numLevels, bool opaque = false,
	VkFormat format = VK_FORMAT_R8G8B8A8_UNORM, bool renderable = false)
{
	VkRasterData *vr = rwNewT(VkRasterData, 1, MEMDUR_EVENT | ID_DRIVER);
	memset(vr, 0, sizeof(*vr));
	vr->width = width;
	vr->height = height;
	vr->numLevels = numLevels;
	vr->format = format;
	vr->renderable = renderable;
	vr->opaque = opaque;
	makeImage(vr);
	return vr;
}

// (re)creates image and view of vr from its description
static void
makeImage(VkRasterData *vr)
{
	int32 width = vr->width, height = vr->height, numLevels = vr->numLevels;
	VkFormat format = vr->format;
	vr->layout = VK_IMAGE_LAYOUT_UNDEFINED;

	VkImageCreateInfo ici = {};
	ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent = { (uint32)width, (uint32)height, 1 };
	ici.mipLevels = numLevels;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	if(vr->renderable)
		ici.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &vr->image, &vr->alloc, nil));

	VkImageViewCreateInfo vci = {};
	vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	vci.image = vr->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = format;
	if(vr->opaque)	// like GL_RGB textures: alpha reads as 1
		vci.components.a = VK_COMPONENT_SWIZZLE_ONE;
	vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32)numLevels, 0, 1 };
	VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &vr->view));

	// make sure it's in a sampleable layout even if nothing gets uploaded
	vkTransitionForUpload(vkGetUploadCmd(), vr);
}

static void
freeSets(VkRasterData *vr)
{
	for(int i = 0; i < vr->numSets; i++)
		vkDeferFreeSet(vr->sets[i]);
	vr->numSets = 0;
	vr->nextSet = 0;
}

void
vkReplaceImage(VkRasterData *vr, VkFormat format)
{
	vkRemovePending(vr);
	freeSets(vr);
	vkDeferDestroyImage(vr->image, vr->view, vr->alloc);
	vr->format = format;
	makeImage(vr);
}

static void
destroyImage(VkRasterData *vr)
{
	vkForgetTarget(vr);
	vkAstcForget(vr);
	vkRemovePending(vr);
	freeSets(vr);
	vkDeferDestroyImage(vr->image, vr->view, vr->alloc);
	rwFree(vr);
}

void
vkDestroyRasterData(Raster *raster)
{
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	if(natras->vk){
		destroyImage(natras->vk);
		natras->vk = nil;
	}
}

VkDescriptorSet
vkGetRasterSet(Raster *raster, uint32 key)
{
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	VkRasterData *vr = natras->vk;
	if(vr == nil)
		return vkGetWhiteSet();
	for(int i = 0; i < vr->numSets; i++)
		if(vr->setKeys[i] == key)
			return vr->sets[i];

	int slot;
	if(vr->numSets < VkRasterData::MAXSETS)
		slot = vr->numSets++;
	else{
		// replace one, the old set may still be in use by the GPU
		slot = vr->nextSet;
		vr->nextSet = (vr->nextSet+1) % VkRasterData::MAXSETS;
		vkDeferFreeSet(vr->sets[slot]);
	}

	VkDescriptorSetAllocateInfo dai = {};
	dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	dai.descriptorPool = vkGlobals.descPool;
	dai.descriptorSetCount = 1;
	dai.pSetLayouts = &vkGlobals.texSetLayout;
	VKCHECK(vkAllocateDescriptorSets(vkGlobals.device, &dai, &vr->sets[slot]));
	vr->setKeys[slot] = key;

	VkDescriptorImageInfo ii;
	ii.sampler = getSampler(key, vr->numLevels > 1);
	ii.imageView = vr->view;
	ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkWriteDescriptorSet w = {};
	w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	w.dstSet = vr->sets[slot];
	w.dstBinding = 0;
	w.descriptorCount = 1;
	w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w.pImageInfo = &ii;
	vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
	return vr->sets[slot];
}

static VkRasterData *whiteTex;
static VkDescriptorSet whiteSet;

static void uploadLevel(VkRasterData *vr, int32 level, int32 w, int32 h, uint8 *pixels, uint32 size = 0);

void
vkCreateWhiteTexture(void)
{
	whiteTex = createImage(1, 1, 1);
	uint8 white[4] = { 0xFF, 0xFF, 0xFF, 0xFF };
	uploadLevel(whiteTex, 0, 1, 1, white);
	whiteSet = VK_NULL_HANDLE;
}

void
vkDestroyWhiteTexture(void)
{
	if(whiteSet) vkDeferFreeSet(whiteSet);
	whiteSet = VK_NULL_HANDLE;
	destroyImage(whiteTex);
	whiteTex = nil;
}

VkDescriptorSet
vkGetWhiteSet(void)
{
	if(whiteSet)
		return whiteSet;
	VkDescriptorSetAllocateInfo dai = {};
	dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	dai.descriptorPool = vkGlobals.descPool;
	dai.descriptorSetCount = 1;
	dai.pSetLayouts = &vkGlobals.texSetLayout;
	VKCHECK(vkAllocateDescriptorSets(vkGlobals.device, &dai, &whiteSet));
	VkDescriptorImageInfo ii;
	ii.sampler = getSampler(Texture::NEAREST | Texture::WRAP<<4 | Texture::WRAP<<8, false);
	ii.imageView = whiteTex->view;
	ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkWriteDescriptorSet w = {};
	w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	w.dstSet = whiteSet;
	w.dstBinding = 0;
	w.descriptorCount = 1;
	w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w.pImageInfo = &ii;
	vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
	return whiteSet;
}

// extent of a mip level in the image (RW keeps compressed levels at least 4x4)
static void
levelExtent(VkRasterData *vr, int32 level, int32 *w, int32 *h)
{
	int32 lw = vr->width >> level, lh = vr->height >> level;
	if(lw < 1) lw = 1;
	if(lh < 1) lh = 1;
	if(*w > lw) *w = lw;
	if(*h > lh) *h = lh;
}

static void
uploadLevel(VkRasterData *vr, int32 level, int32 w, int32 h, uint8 *pixels, uint32 size)
{
	if(size == 0)
		size = w*h*4;
	VkBuffer buf;
	VkDeviceSize offset;
	memcpy(vkStage(size, &buf, &offset), pixels, size);

	levelExtent(vr, level, &w, &h);
	VkCommandBuffer cmd = vkGetUploadCmd();
	vkTransitionForUpload(cmd, vr);
	VkBufferImageCopy c = {};
	c.bufferOffset = offset;
	c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32)level, 0, 1 };
	c.imageExtent = { (uint32)w, (uint32)h, 1 };
	vkCmdCopyBufferToImage(cmd, buf, vr->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
}

void
vkUploadLevelData(VkRasterData *vr, int32 level, const uint8 *data, uint32 size)
{
	int32 w = vr->width, h = vr->height;
	uploadLevel(vr, level, w, h, (uint8*)data, size);
}

static void
generateMipmaps(VkRasterData *vr)
{
	VkCommandBuffer cmd = vkGetUploadCmd();
	vkTransitionForUpload(cmd, vr);
	int32 w = vr->width, h = vr->height;
	for(int32 i = 1; i < vr->numLevels; i++){
		VkImageMemoryBarrier b = {};
		b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = vr->image;
		b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32)i-1, 1, 0, 1 };
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			0, 0, nil, 0, nil, 1, &b);
		int32 nw = w > 1 ? w/2 : 1;
		int32 nh = h > 1 ? h/2 : 1;
		VkImageBlit blit = {};
		blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32)i-1, 0, 1 };
		blit.srcOffsets[1] = { w, h, 1 };
		blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32)i, 0, 1 };
		blit.dstOffsets[1] = { nw, nh, 1 };
		vkCmdBlitImage(cmd, vr->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			vr->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
		// back to DST so the whole image has one layout
		b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
			0, 0, nil, 0, nil, 1, &b);
		w = nw;
		h = nh;
	}
}

// synchronous readback, slow. Copies in the main command buffer when it is recording
// so what was drawn into (or blitted to) the image this frame is included.
static void
readbackLevel(VkRasterData *vr, int32 level, int32 w, int32 h, uint8 *dst, uint32 size = 0)
{
	if(size == 0)
		size = w*h*4;
	VkBufferCreateInfo bci = {};
	bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bci.size = size;
	bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VkBuffer buf;
	VmaAllocation alloc;
	VmaAllocationInfo ai;
	VKCHECK(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci, &buf, &alloc, &ai));

	// LCS: what was drawn into it is in the main cmd, which runs after the upload cmd
	if(vr->pending && vr->renderable)
		vkFlushUploadsAndWait();

	bool main;
	VkCommandBuffer cmd;
	if(vr->pending){
		// uploaded this frame: everything happens in the upload cmd
		cmd = vkGetUploadCmd();
		main = false;
	}else
		cmd = vkGetTransferCmd(&main);
	VkImageLayout old = vr->pending ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : vr->layout;
	VkImageMemoryBarrier b = {};
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b.oldLayout = old;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = vr->image;
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32)vr->numLevels, 0, 1 };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 0, nil, 0, nil, 1, &b);
	levelExtent(vr, level, &w, &h);
	VkBufferImageCopy c = {};
	c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32)level, 0, 1 };
	c.imageExtent = { (uint32)w, (uint32)h, 1 };
	vkCmdCopyImageToBuffer(cmd, vr->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &c);
	if(main){
		// straight back to sampling
		b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
		b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
			0, 0, nil, 0, nil, 1, &b);
		vr->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}else{
		// goes back to SHADER_READ with the pending transitions at submit
		vr->layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		vkTransitionForUpload(cmd, vr);
	}

	vkFlushUploadsAndWait();
	vmaInvalidateAllocation(vkGlobals.allocator, alloc, 0, VK_WHOLE_SIZE);
	memcpy(dst, ai.pMappedData, size);
	vmaDestroyBuffer(vkGlobals.allocator, buf, alloc);
}

/*
 * Raster interface
 */

VkFormat vkNewTextureFormat = VK_FORMAT_R8G8B8A8_UNORM;	// vkastc.cpp: ASTC, when the blocks are at hand

static Raster*
rasterCreateTexture(Raster *raster)
{
	if(raster->format & (Raster::PAL4 | Raster::PAL8)){
		RWERROR((ERR_NOTEXTURE));
		return nil;
	}
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C8888:
		natras->hasAlpha = 1;
		raster->depth = 32;
		break;
	case Raster::C888:
		natras->hasAlpha = 0;
		raster->depth = 24;
		break;
	case Raster::C1555:
		natras->hasAlpha = 1;
		raster->depth = 16;
		break;
	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}
	natras->internalFormat = 0;
	natras->format = 0;
	natras->type = 0;
	natras->bpp = 4;
	raster->stride = raster->width*natras->bpp;

	int32 fullLevels = 1;
	{
		int w = raster->width, h = raster->height;
		while(w != 1 || h != 1){
			fullLevels++;
			if(w > 1) w /= 2;
			if(h > 1) h /= 2;
		}
	}
	if(raster->format & Raster::MIPMAP)
		natras->numLevels = fullLevels;
	natras->autogenMipmap = (raster->format & (Raster::MIPMAP|Raster::AUTOMIPMAP)) == (Raster::MIPMAP|Raster::AUTOMIPMAP);
	// unlike GL we allocate the full chain for autogen and expose only level 0 to RW
	natras->vk = createImage(raster->width, raster->height,
		natras->autogenMipmap ? fullLevels : natras->numLevels, false, vkNewTextureFormat);
	if(natras->autogenMipmap)
		natras->numLevels = 1;

	natras->filterMode = 0;
	natras->addressU = 0;
	natras->addressV = 0;
	natras->maxAnisotropy = 1;
	return raster;
}

// Render target, and target of rasterRenderFast (framebuffer copies).
static Raster*
rasterCreateCameraTexture(Raster *raster)
{
	if(raster->format & (Raster::PAL4 | Raster::PAL8)){
		RWERROR((ERR_NOTEXTURE));
		return nil;
	}
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C8888:
	case Raster::C1555:
		natras->hasAlpha = 1;
		break;
	case Raster::C888:
	default:
		natras->hasAlpha = 0;
		break;
	}
	natras->internalFormat = 0;
	natras->format = 0;
	natras->type = 0;
	natras->bpp = 4;
	raster->stride = raster->width*natras->bpp;
	natras->autogenMipmap = 0;
	natras->vk = createImage(raster->width, raster->height, 1, !natras->hasAlpha,
		VK_FORMAT_R8G8B8A8_UNORM, true);
	natras->filterMode = 0;
	natras->addressU = 0;
	natras->addressV = 0;
	natras->maxAnisotropy = 1;
	return raster;
}

static Raster*
rasterCreateCamera(Raster *raster)
{
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	raster->format = Raster::C888;
	natras->hasAlpha = 0;
	natras->bpp = 3;
	natras->autogenMipmap = 0;
	natras->vk = nil;
	return raster;
}

Raster*
rasterCreate(Raster *raster)
{
	Gl3Raster *natras = GETGL3RASTEREXT(raster);

	natras->isCompressed = 0;
	natras->hasAlpha = 0;
	natras->numLevels = 1;

	Raster *ret = raster;

	if(raster->width == 0 || raster->height == 0){
		raster->flags |= Raster::DONTALLOCATE;
		raster->stride = 0;
		goto ret;
	}
	if(raster->flags & Raster::DONTALLOCATE)
		goto ret;

	switch(raster->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
		ret = rasterCreateTexture(raster);
		break;
	case Raster::CAMERATEXTURE:
		ret = rasterCreateCameraTexture(raster);
		break;
	case Raster::ZBUFFER:
		// the main camera's depth buffer belongs to the swapchain;
		// a depth image is only made when it's used for render to texture
		natras->vk = nil;
		break;
	case Raster::CAMERA:
		ret = rasterCreateCamera(raster);
		break;
	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}

ret:
	raster->originalWidth = raster->width;
	raster->originalHeight = raster->height;
	raster->originalStride = raster->stride;
	raster->originalPixels = raster->pixels;
	return ret;
}

uint8*
rasterLock(Raster *raster, int32 level, int32 lockMode)
{
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	uint8 *px;
	uint32 allocSz;
	int i;

	assert(raster->privateFlags == 0);

	switch(raster->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
	case Raster::CAMERATEXTURE:
		for(i = 0; i < level; i++){
			if(raster->width > minDimension(raster)){
				raster->width /= 2;
				raster->stride /= 2;
			}
			if(raster->height > minDimension(raster))
				raster->height /= 2;
		}

		allocSz = getLevelSize(raster, level);
		px = (uint8*)rwMalloc(allocSz, MEMDUR_EVENT | ID_DRIVER);
		assert(raster->pixels == nil);
		raster->pixels = px;

		if(lockMode & Raster::LOCKREAD || !(lockMode & Raster::LOCKNOFETCH)){
			if(natras->vk && convertedDxt(natras)){
				// the blocks are gone. Nothing reads them
				static bool warned;
				if(!warned) fprintf(stderr, "librw vulkan: can't read back a converted DXT texture\n");
				warned = true;
				memset(px, 0, allocSz);
			}else if(natras->vk && vkIsAstcFormat(natras->vk->format)){
				if(!vkAstcReadLevel(natras->vk, level, px))
					memset(px, 0, allocSz);
			}else if(natras->vk)
				readbackLevel(natras->vk, level, raster->width, raster->height, px,
					natras->isCompressed ? allocSz : 0);
			else
				memset(px, 0, allocSz);
		}

		raster->privateFlags = lockMode;
		break;

	case Raster::CAMERA:
		if(lockMode & Raster::PRIVATELOCK_WRITE)
			assert(0 && "can't lock framebuffer for writing");
		raster->width = vkGetFramebufferWidth();
		raster->height = vkGetFramebufferHeight();
		raster->stride = raster->width*natras->bpp;
		assert(natras->bpp == 3);
		allocSz = raster->height*raster->stride;
		px = (uint8*)rwMalloc(allocSz, MEMDUR_EVENT | ID_DRIVER);
		vkReadFramebuffer(px, raster->width, raster->height);
		assert(raster->pixels == nil);
		raster->pixels = px;
		raster->privateFlags = lockMode;
		break;

	default:
		assert(0 && "cannot lock this type of raster yet");
		return nil;
	}

	return px;
}

void
rasterUnlock(Raster *raster, int32 level)
{
	Gl3Raster *natras = GETGL3RASTEREXT(raster);

	assert(raster->pixels);

	switch(raster->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
	case Raster::CAMERATEXTURE:
		if(raster->privateFlags & Raster::LOCKWRITE && natras->vk){
			VkRasterData *vr = natras->vk;
			if(convertedDxt(natras)){
				vkAstcUploadDxt(vr, level, (VkFormat)natras->internalFormat, raster->width, raster->height,
					raster->pixels, getLevelSize(raster, level));
				break;
			}
			// written again after it was transcoded
			if(vkIsAstcFormat(vr->format))
				vkAstcRevert(vr);
			uploadLevel(vr, level, raster->width, raster->height, raster->pixels,
				natras->isCompressed ? getLevelSize(raster, level) : 0);
			if(level == 0 && natras->autogenMipmap && !natras->isCompressed)
				generateMipmaps(vr);
			if(raster->type == Raster::TEXTURE && !natras->isCompressed && vkAstcActive() && vkLosslessTextures == 0)
				vkAstcLevelWritten(vr, level, raster->pixels, raster->width, raster->height,
					natras->autogenMipmap);
		}
		break;

	case Raster::CAMERA:
		break;
	}

	rwFree(raster->pixels);
	raster->pixels = nil;
	raster->width = raster->originalWidth;
	raster->height = raster->originalHeight;
	raster->stride = raster->originalStride;
	raster->pixels = raster->originalPixels;
	raster->privateFlags = 0;
}

int32
rasterNumLevels(Raster *raster)
{
	return GETGL3RASTEREXT(raster)->numLevels;
}

// Almost the same as d3d9 and ps2 function
bool32
imageFindRasterFormat(Image *img, int32 type,
	int32 *pWidth, int32 *pHeight, int32 *pDepth, int32 *pFormat)
{
	int32 width, height, depth, format;

	assert((type&0xF) == Raster::TEXTURE);

	width = img->width;
	height = img->height;
	depth = img->depth;

	if(depth <= 8)
		depth = 32;

	switch(depth){
	case 32:
		if(img->hasAlpha())
			format = Raster::C8888;
		else{
			format = Raster::C888;
			depth = 24;
		}
		break;
	case 24:
		format = Raster::C888;
		break;
	case 16:
		format = Raster::C1555;
		break;

	case 8:
	case 4:
	default:
		RWERROR((ERR_INVRASTER));
		return 0;
	}

	format |= type;

	*pWidth = width;
	*pHeight = height;
	*pDepth = depth;
	*pFormat = format;

	return 1;
}

bool32
rasterFromImage(Raster *raster, Image *image)
{
	if((raster->type&0xF) != Raster::TEXTURE)
		return 0;

	void (*conv)(uint8 *out, uint8 *in) = nil;

	// Unpalettize image if necessary but don't change original
	Image *truecolimg = nil;
	if(image->depth <= 8){
		truecolimg = Image::create(image->width, image->height, image->depth);
		truecolimg->pixels = image->pixels;
		truecolimg->stride = image->stride;
		truecolimg->palette = image->palette;
		truecolimg->unpalettize();
		image = truecolimg;
	}

	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	switch(image->depth){
	case 32:
		conv = conv_RGBA8888_from_RGBA8888;
		break;
	case 24:
		conv = conv_RGBA8888_from_RGB888;
		break;
	case 16:
		conv = conv_RGBA8888_from_ARGB1555;
		break;
	default:
		RWERROR((ERR_INVRASTER));
		return 0;
	}

	natras->hasAlpha = image->hasAlpha();

	bool unlock = false;
	if(raster->pixels == nil){
		raster->lock(0, Raster::LOCKWRITE|Raster::LOCKNOFETCH);
		unlock = true;
	}

	uint8 *pixels = raster->pixels;
	assert(pixels);
	uint8 *imgpixels = image->pixels + (image->height-1)*image->stride;

	int x, y;
	assert(image->width == raster->width);
	assert(image->height == raster->height);
	for(y = 0; y < image->height; y++){
		uint8 *imgrow = imgpixels;
		uint8 *rasrow = pixels;
		for(x = 0; x < image->width; x++){
			conv(rasrow, imgrow);
			imgrow += image->bpp;
			rasrow += natras->bpp;
		}
		imgpixels -= image->stride;
		pixels += raster->stride;
	}
	if(unlock)
		raster->unlock(0);

	if(truecolimg)
		truecolimg->destroy();

	return 1;
}

Image*
rasterToImage(Raster *raster)
{
	int32 depth;
	Image *image;

	bool unlock = false;
	if(raster->pixels == nil){
		raster->lock(0, Raster::LOCKREAD);
		unlock = true;
	}

	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	void (*conv)(uint8 *out, uint8 *in) = nil;
	switch(raster->format & 0xF00){
	case Raster::C1555:
	case Raster::C8888:
		depth = 32;
		conv = conv_RGBA8888_from_RGBA8888;
		break;
	case Raster::C888:
		depth = 24;
		conv = conv_RGB888_from_RGB888;
		break;
	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}

	if(raster->format & Raster::PAL4 ||
	   raster->format & Raster::PAL8){
		RWERROR((ERR_INVRASTER));
		return nil;
	}

	image = Image::create(raster->width, raster->height, depth);
	image->allocate();

	uint8 *imgpixels = image->pixels + (image->height-1)*image->stride;
	uint8 *pixels = raster->pixels;

	int x, y;
	for(y = 0; y < image->height; y++){
		uint8 *imgrow = imgpixels;
		uint8 *rasrow = pixels;
		for(x = 0; x < image->width; x++){
			conv(imgrow, rasrow);
			imgrow += image->bpp;
			rasrow += natras->bpp;
		}
		imgpixels -= image->stride;
		pixels += raster->stride;
	}

	if(unlock)
		raster->unlock(0);

	return image;
}

void
allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha)
{
	assert(raster->type == Raster::TEXTURE);
	assert(gl3Caps.dxtSupported || vkAstcTakesDxt());

	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	VkFormat fmt;
	switch(dxt){
	case 1:
		fmt = hasAlpha ? VK_FORMAT_BC1_RGBA_UNORM_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
		// bogus, but stride*height should be the size of the image
		// 4x4 in 8 bytes
		raster->stride = raster->width/2;
		break;
	case 3:
		fmt = VK_FORMAT_BC2_UNORM_BLOCK;
		raster->stride = raster->width;
		break;
	case 5:
		fmt = VK_FORMAT_BC3_UNORM_BLOCK;
		raster->stride = raster->width;
		break;
	default:
		assert(0 && "invalid DXT format");
		return;
	}
	natras->internalFormat = fmt;
	natras->format = 0;
	natras->type = 0;
	natras->hasAlpha = hasAlpha;
	natras->bpp = 2;
	raster->depth = 16;

	natras->isCompressed = 1;
	natras->numLevels = 1;
	if(raster->format & Raster::MIPMAP)
		natras->numLevels = numLevels;
	natras->autogenMipmap = (raster->format & (Raster::MIPMAP|Raster::AUTOMIPMAP)) == (Raster::MIPMAP|Raster::AUTOMIPMAP);
	if(natras->autogenMipmap)
		natras->numLevels = 1;	// can't generate compressed levels

	// compressed images need dimensions in whole blocks for the mip chain
	natras->vk = createImage(raster->width, raster->height, natras->numLevels, false,
		gl3Caps.dxtSupported ? fmt : vkAstcDxtFormat());
	natras->filterMode = 0;
	natras->addressU = 0;
	natras->addressV = 0;
	natras->maxAnisotropy = 1;

	raster->originalStride = raster->stride;
}

static void*
createNativeRaster(void *object, int32 offset, int32)
{
	Gl3Raster *ras = PLUGINOFFSET(Gl3Raster, object, offset);
	ras->texid = 0;
	ras->fbo = 0;
	ras->fboMate = nil;
	ras->backingStore = nil;
	ras->vk = nil;
	return object;
}

static void*
destroyNativeRaster(void *object, int32 offset, int32)
{
	Raster *raster = (Raster*)object;
	Gl3Raster *natras = PLUGINOFFSET(Gl3Raster, object, offset);
	evictRaster(raster);
	vkForgetSecond(raster);
	if(natras->vk){
		destroyImage(natras->vk);
		natras->vk = nil;
	}
	free(natras->backingStore);
	natras->backingStore = nil;
	return object;
}

static void*
copyNativeRaster(void *dst, void *, int32 offset, int32)
{
	Gl3Raster *d = PLUGINOFFSET(Gl3Raster, dst, offset);
	d->texid = 0;
	d->fbo = 0;
	d->fboMate = nil;
	d->backingStore = nil;
	d->vk = nil;
	return dst;
}

Texture*
readNativeTexture(Stream *stream)
{
	uint32 platform;
	if(!findChunk(stream, ID_STRUCT, nil, nil)){
		RWERROR((ERR_CHUNK, "STRUCT"));
		return nil;
	}
	platform = stream->readU32();
	if(platform != PLATFORM_GL3){
		RWERROR((ERR_PLATFORM, platform));
		return nil;
	}
	Texture *tex = Texture::create(nil);
	if(tex == nil)
		return nil;

	tex->filterAddressing = stream->readU32();
	stream->read8(tex->name, 32);
	stream->read8(tex->mask, 32);

	uint32 format = stream->readU32();
	int32 width = stream->readI32();
	int32 height = stream->readI32();
	int32 depth = stream->readI32();
	int32 numLevels = stream->readI32();

	int32 subplatform = stream->readI32();
	int32 flags = stream->readI32();
	int32 compression = stream->readI32();

	// we store GLES-style (RGBA8) data
	if(subplatform != gl3Caps.gles){
		tex->destroy();
		RWERROR((ERR_PLATFORM, platform));
		return nil;
	}

	Raster *raster;
	if(flags & 2){
		if(!gl3Caps.dxtSupported && !vkAstcTakesDxt()){
			tex->destroy();
			RWERROR((ERR_FORMAT_UNSUPPORTED));
			return nil;
		}
		raster = Raster::create(width, height, depth, format | Raster::TEXTURE | Raster::DONTALLOCATE, PLATFORM_GL3);
		allocateDXT(raster, compression, numLevels, flags & 1);
	}else
		raster = Raster::create(width, height, depth, format | Raster::TEXTURE, PLATFORM_GL3);
	assert(raster);
	tex->raster = raster;

	uint32 size;
	uint8 *data;
	for(int32 i = 0; i < numLevels; i++){
		size = stream->readU32();
		data = raster->lock(i, Raster::LOCKWRITE|Raster::LOCKNOFETCH);
		stream->read8(data, size);
		raster->unlock(i);
	}
	return tex;
}

void
writeNativeTexture(Texture *tex, Stream *stream)
{
	Raster *raster = tex->raster;
	Gl3Raster *natras = GETGL3RASTEREXT(raster);

	int32 chunksize = getSizeNativeTexture(tex);
	writeChunkHeader(stream, ID_STRUCT, chunksize-12);
	stream->writeU32(PLATFORM_GL3);

	stream->writeU32(tex->filterAddressing);
	stream->write8(tex->name, 32);
	stream->write8(tex->mask, 32);

	int32 numLevels = natras->numLevels;
	stream->writeI32(raster->format);
	stream->writeI32(raster->width);
	stream->writeI32(raster->height);
	stream->writeI32(raster->depth);
	stream->writeI32(numLevels);

	int32 flags = 0;
	int32 compression = 0;
	if(natras->hasAlpha)
		flags |= 1;
	if(natras->isCompressed){
		flags |= 2;
		switch(natras->internalFormat){
		case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
		case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: compression = 1; break;
		case VK_FORMAT_BC2_UNORM_BLOCK: compression = 3; break;
		case VK_FORMAT_BC3_UNORM_BLOCK: compression = 5; break;
		}
	}
	stream->writeI32(gl3Caps.gles);
	stream->writeI32(flags);
	stream->writeI32(compression);

	uint32 size;
	uint8 *data;
	for(int32 i = 0; i < numLevels; i++){
		size = getLevelSize(raster, i);
		stream->writeU32(size);
		data = raster->lock(i, Raster::LOCKREAD);
		stream->write8(data, size);
		raster->unlock(i);
	}
}

uint32
getSizeNativeTexture(Texture *tex)
{
	uint32 size = 12 + 72 + 32;
	int32 levels = tex->raster->getNumLevels();
	for(int32 i = 0; i < levels; i++)
		size += 4 + getLevelSize(tex->raster, i);
	return size;
}

void registerNativeRaster(void)
{
	nativeRasterOffset = Raster::registerPlugin(sizeof(Gl3Raster),
	                                            ID_RASTERGL3,
	                                            createNativeRaster,
	                                            destroyNativeRaster,
	                                            copyNativeRaster);
}

}
}

#endif
