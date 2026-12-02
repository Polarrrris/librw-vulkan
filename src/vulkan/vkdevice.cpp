// librw GL3 platform on Vulkan: instance, device, swapchain, frames.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <vector>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"

#ifdef RW_VULKAN

#include <SDL.h>
#include <SDL_vulkan.h>

#include "rwvkimpl.h"

#define PLUGIN_ID 0

namespace rw {
namespace gl3 {

Gl3Caps gl3Caps;
bool32 needToReadBackTextures;
VkGlobals vkGlobals;

void
vkFail(const char *what, VkResult r, const char *file, int line)
{
	fprintf(stderr, "Vulkan error %d in %s (%s:%d)\n", (int)r, what, file, line);
	abort();
}

/*
 * Window and video modes (same as the GL3 SDL2 code)
 */

struct DisplayMode
{
	SDL_DisplayMode mode;
	int32 depth;
	uint32 flags;
};

static struct {
	SDL_Window **pWindow;
	SDL_Window *window;
	int numMonitors;
	int currentMonitor;
	DisplayMode *modes;
	int numModes;
	int currentMode;
	int winWidth, winHeight;
	const char *winTitle;
} win;

static void
addVideoMode(int displayIndex, int modeIndex)
{
	int i;
	SDL_DisplayMode mode;
	SDL_GetDisplayMode(displayIndex, modeIndex, &mode);
	for(i = 1; i < win.numModes; i++){
		if(win.modes[i].mode.w == mode.w &&
		   win.modes[i].mode.h == mode.h &&
		   win.modes[i].mode.format == mode.format){
			if(mode.refresh_rate > win.modes[i].mode.refresh_rate)
				win.modes[i].mode.refresh_rate = mode.refresh_rate;
			return;
		}
	}
	win.modes[win.numModes].mode = mode;
	win.modes[win.numModes].flags = VIDEOMODEEXCLUSIVE;
	win.numModes++;
}

static void
makeVideoModeList(int displayIndex)
{
	int i, num, depth;
	num = SDL_GetNumDisplayModes(displayIndex);
	rwFree(win.modes);
	win.modes = rwNewT(DisplayMode, num+1, ID_DRIVER | MEMDUR_EVENT);
	SDL_GetCurrentDisplayMode(displayIndex, &win.modes[0].mode);
	win.modes[0].flags = 0;
	win.numModes = 1;
	for(i = 0; i < num; i++)
		addVideoMode(displayIndex, i);
	for(i = 0; i < win.numModes; i++){
		depth = SDL_BITSPERPIXEL(win.modes[i].mode.format);
		for(win.modes[i].depth = 1; win.modes[i].depth < depth; win.modes[i].depth <<= 1);
	}
}

/*
 * Frames, ring buffers and deferred destruction
 */

enum { RING_CHUNK_SIZE = 4*1024*1024 };

struct RingChunk
{
	VkBuffer buf;
	VmaAllocation alloc;
	uint8 *mapped;
	VkDescriptorSet uboSet;	// set 0, the 4 dynamic UBOs pointing into this chunk
};

struct Garbage
{
	enum { BUFFER, IMAGE, SET } type;
	VkBuffer buf;
	VkImage img;
	VkImageView view;
	VmaAllocation alloc;
	VkDescriptorSet set;
};

struct Frame
{
	VkCommandPool pool;
	VkCommandBuffer cmd, uploadCmd;
	VkFence fence;
	VkSemaphore acquireSem;
	bool submitted;		// fence will be signalled
	std::vector<RingChunk> chunks;
	int curChunk;
	uint32 ringOffset;
	std::vector<Garbage> garbage;
};

static Frame frames[VK_NUM_FRAMES];
static int curFrame;
static int lastSubmitted = -1;
static bool frameActive;	// curFrame waited on and reset
static bool uploadRecording;
static bool rendering;		// main cmd recording, render pass begun
static bool swapchainBroken;

static std::vector<VkRasterData*> pendingImages;

// swapchain
static VkSwapchainKHR swapchain;
static VkFormat swapFormat;
static VkExtent2D swapExtent;
static uint32 numSwapImages;
static VkImage swapImages[VK_MAX_SWAPIMAGES];
static VkImageView swapViews[VK_MAX_SWAPIMAGES];
static VkFramebuffer framebuffers[VK_MAX_SWAPIMAGES];
static VkSemaphore renderSems[VK_MAX_SWAPIMAGES];
static uint32 curImage;
static VkFormat depthFormat;
static VkImage depthImage;
static VmaAllocation depthAlloc;
static VkImageView depthView;
static bool wantVsync = true, haveVsync = true;

static void
freeGarbage(Frame *f)
{
	for(Garbage &g : f->garbage){
		switch(g.type){
		case Garbage::BUFFER:
			vmaDestroyBuffer(vkGlobals.allocator, g.buf, g.alloc);
			break;
		case Garbage::IMAGE:
			if(g.view) vkDestroyImageView(vkGlobals.device, g.view, nil);
			vmaDestroyImage(vkGlobals.allocator, g.img, g.alloc);
			break;
		case Garbage::SET:
			vkFreeDescriptorSets(vkGlobals.device, vkGlobals.descPool, 1, &g.set);
			break;
		}
	}
	f->garbage.clear();
}

// Garbage must outlive every frame that may have used it:
// attach it to the frame being recorded, or else the last submitted one.
static Frame*
garbageFrame(void)
{
	if(frameActive || lastSubmitted < 0)
		return &frames[curFrame];
	return &frames[lastSubmitted];
}

void
vkDeferDestroyBuffer(VkBuffer buf, VmaAllocation alloc)
{
	if(buf == VK_NULL_HANDLE) return;
	Garbage g = {};
	g.type = Garbage::BUFFER;
	g.buf = buf;
	g.alloc = alloc;
	garbageFrame()->garbage.push_back(g);
}

void
vkDeferDestroyImage(VkImage img, VkImageView view, VmaAllocation alloc)
{
	if(img == VK_NULL_HANDLE) return;
	Garbage g = {};
	g.type = Garbage::IMAGE;
	g.img = img;
	g.view = view;
	g.alloc = alloc;
	garbageFrame()->garbage.push_back(g);
}

void
vkDeferFreeSet(VkDescriptorSet set)
{
	if(set == VK_NULL_HANDLE) return;
	Garbage g = {};
	g.type = Garbage::SET;
	g.set = set;
	garbageFrame()->garbage.push_back(g);
}

static void
uboSetWrite(RingChunk *c)
{
	static const uint32 sizes[UB_NUM] = {
		sizeof(UniformScene), sizeof(UniformObject),
		sizeof(UniformDraw), sizeof(UniformBones)
	};
	VkDescriptorBufferInfo bi[UB_NUM];
	VkWriteDescriptorSet w[UB_NUM];
	for(int i = 0; i < UB_NUM; i++){
		bi[i].buffer = c->buf;
		bi[i].offset = 0;
		bi[i].range = sizes[i];
		w[i] = {};
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = c->uboSet;
		w[i].dstBinding = i;
		w[i].descriptorCount = 1;
		w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		w[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, UB_NUM, w, 0, nil);
}

static void
addRingChunk(Frame *f)
{
	RingChunk c;
	VkBufferCreateInfo bci = {};
	bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bci.size = RING_CHUNK_SIZE;
	bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
		VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo ai;
	VKCHECK(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci, &c.buf, &c.alloc, &ai));
	c.mapped = (uint8*)ai.pMappedData;

	VkDescriptorSetAllocateInfo dai = {};
	dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	dai.descriptorPool = vkGlobals.descPool;
	dai.descriptorSetCount = 1;
	dai.pSetLayouts = &vkGlobals.uboSetLayout;
	VKCHECK(vkAllocateDescriptorSets(vkGlobals.device, &dai, &c.uboSet));
	uboSetWrite(&c);
	f->chunks.push_back(c);
}

static void
beginFrameSlot(void)
{
	if(frameActive)
		return;
	Frame *f = &frames[curFrame];
	if(f->submitted){
		VKCHECK(vkWaitForFences(vkGlobals.device, 1, &f->fence, VK_TRUE, UINT64_MAX));
		f->submitted = false;
	}
	freeGarbage(f);
	VKCHECK(vkResetCommandPool(vkGlobals.device, f->pool, 0));
	f->curChunk = 0;
	f->ringOffset = 0;
	if(f->chunks.empty())
		addRingChunk(f);
	frameActive = true;
	uploadRecording = false;
	rendering = false;
}

static void
beginCmd(VkCommandBuffer cmd)
{
	VkCommandBufferBeginInfo bi = {};
	bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VKCHECK(vkBeginCommandBuffer(cmd, &bi));
}

VkCommandBuffer
vkGetUploadCmd(void)
{
	beginFrameSlot();
	Frame *f = &frames[curFrame];
	if(!uploadRecording){
		beginCmd(f->uploadCmd);
		uploadRecording = true;
	}
	return f->uploadCmd;
}

VkCommandBuffer
vkGetDrawCmd(void)
{
	return frames[curFrame].cmd;
}

void*
vkRingAlloc(uint32 size, uint32 align, VkBuffer *buf, VkDeviceSize *offset)
{
	beginFrameSlot();
	Frame *f = &frames[curFrame];
	assert(size <= RING_CHUNK_SIZE);
	uint32 off = (f->ringOffset + align-1) & ~(align-1);
	if(off + size > RING_CHUNK_SIZE){
		// next chunk. this needs a rebind of set 0 since it points to the buffer
		f->curChunk++;
		if(f->curChunk >= (int)f->chunks.size())
			addRingChunk(f);
		off = 0;
		for(int i = 0; i < UB_NUM; i++) uniformDirty[i] = true;
	}
	f->ringOffset = off + size;
	RingChunk *c = &f->chunks[f->curChunk];
	*buf = c->buf;
	*offset = off;
	return c->mapped + off;
}

VkDescriptorSet
vkCurrentUboSet(void)
{
	Frame *f = &frames[curFrame];
	return f->chunks[f->curChunk].uboSet;
}

/*
 * Pending image layout transitions (TRANSFER_DST/UNDEFINED -> SHADER_READ)
 */

void
vkTransitionForUpload(VkCommandBuffer cmd, VkRasterData *vr)
{
	if(vr->layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
		return;
	VkImageMemoryBarrier b = {};
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask = 0;
	b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b.oldLayout = vr->layout;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = vr->image;
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32)vr->numLevels, 0, 1 };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
		VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &b);
	vr->layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	if(!vr->pending){
		vr->pending = true;
		pendingImages.push_back(vr);
	}
}

void
vkRemovePending(VkRasterData *vr)
{
	if(!vr->pending) return;
	for(size_t i = 0; i < pendingImages.size(); i++)
		if(pendingImages[i] == vr){
			pendingImages[i] = pendingImages.back();
			pendingImages.pop_back();
			break;
		}
	vr->pending = false;
}

static void
flushPendingImages(VkCommandBuffer cmd)
{
	if(pendingImages.empty())
		return;
	std::vector<VkImageMemoryBarrier> bs;
	for(VkRasterData *vr : pendingImages){
		VkImageMemoryBarrier b = {};
		b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		b.oldLayout = vr->layout;
		b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b.image = vr->image;
		b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32)vr->numLevels, 0, 1 };
		bs.push_back(b);
		vr->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		vr->pending = false;
	}
	pendingImages.clear();
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nil, 0, nil, bs.size(), bs.data());
}

// Submit whatever is recorded for this slot. Main cmd only if rendering.
static void
submitFrame(bool present)
{
	Frame *f = &frames[curFrame];
	VkCommandBuffer cmds[2];
	uint32 numCmds = 0;

	if(uploadRecording || !pendingImages.empty()){
		VkCommandBuffer up = vkGetUploadCmd();
		flushPendingImages(up);
		VKCHECK(vkEndCommandBuffer(up));
		cmds[numCmds++] = up;
		uploadRecording = false;
	}
	if(rendering){
		vkCmdEndRenderPass(f->cmd);
		VKCHECK(vkEndCommandBuffer(f->cmd));
		cmds[numCmds++] = f->cmd;
	}

	VkSubmitInfo si = {};
	si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	si.commandBufferCount = numCmds;
	si.pCommandBuffers = cmds;
	VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	if(rendering){
		si.waitSemaphoreCount = 1;
		si.pWaitSemaphores = &f->acquireSem;
		si.pWaitDstStageMask = &waitStage;
		si.signalSemaphoreCount = 1;
		si.pSignalSemaphores = &renderSems[curImage];
	}
	VKCHECK(vkResetFences(vkGlobals.device, 1, &f->fence));
	VKCHECK(vkQueueSubmit(vkGlobals.queue, 1, &si, f->fence));
	f->submitted = true;

	if(rendering && present){
		VkPresentInfoKHR pi = {};
		pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
		pi.waitSemaphoreCount = 1;
		pi.pWaitSemaphores = &renderSems[curImage];
		pi.swapchainCount = 1;
		pi.pSwapchains = &swapchain;
		pi.pImageIndices = &curImage;
		VkResult r = vkQueuePresentKHR(vkGlobals.queue, &pi);
		if(r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR)
			swapchainBroken = true;
		else if(r != VK_SUCCESS)
			vkFail("vkQueuePresentKHR", r, __FILE__, __LINE__);
	}

	rendering = false;
	frameActive = false;
	lastSubmitted = curFrame;
	curFrame = (curFrame+1) % VK_NUM_FRAMES;
}

void
vkFlushUploadsAndWait(void)
{
	if(!frameActive)
		return;
	if(rendering){
		// can't split a frame, just wait for everything after it
		// TODO: this would need the render pass restarted
		return;
	}
	submitFrame(false);
	VKCHECK(vkDeviceWaitIdle(vkGlobals.device));
}

/*
 * Swapchain
 */

static void
destroySwapchainResources(void)
{
	for(uint32 i = 0; i < numSwapImages; i++){
		vkDestroyFramebuffer(vkGlobals.device, framebuffers[i], nil);
		vkDestroyImageView(vkGlobals.device, swapViews[i], nil);
		vkDestroySemaphore(vkGlobals.device, renderSems[i], nil);
	}
	if(depthView){
		vkDestroyImageView(vkGlobals.device, depthView, nil);
		vmaDestroyImage(vkGlobals.allocator, depthImage, depthAlloc);
		depthView = VK_NULL_HANDLE;
	}
}

static VkPresentModeKHR
choosePresentMode(bool vsync)
{
	if(vsync)
		return VK_PRESENT_MODE_FIFO_KHR;
	uint32 n = 0;
	vkGetPhysicalDeviceSurfacePresentModesKHR(vkGlobals.physDevice, vkGlobals.surface, &n, nil);
	std::vector<VkPresentModeKHR> modes(n);
	vkGetPhysicalDeviceSurfacePresentModesKHR(vkGlobals.physDevice, vkGlobals.surface, &n, modes.data());
	for(VkPresentModeKHR m : modes) if(m == VK_PRESENT_MODE_MAILBOX_KHR) return m;
	for(VkPresentModeKHR m : modes) if(m == VK_PRESENT_MODE_IMMEDIATE_KHR) return m;
	return VK_PRESENT_MODE_FIFO_KHR;
}

static bool
createSwapchain(void)
{
	VkSurfaceCapabilitiesKHR caps;
	VKCHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vkGlobals.physDevice, vkGlobals.surface, &caps));
	VkExtent2D ext = caps.currentExtent;
	if(ext.width == 0xFFFFFFFF){
		int w, h;
		SDL_Vulkan_GetDrawableSize(win.window, &w, &h);
		ext.width = w;
		ext.height = h;
	}
	if(ext.width == 0 || ext.height == 0)
		return false;	// minimized

	uint32 numImages = caps.minImageCount + 1;
	if(numImages < 3) numImages = 3;
	if(caps.maxImageCount && numImages > caps.maxImageCount) numImages = caps.maxImageCount;
	if(numImages > VK_MAX_SWAPIMAGES) numImages = VK_MAX_SWAPIMAGES;

	VkSwapchainKHR old = swapchain;
	VkSwapchainCreateInfoKHR sci = {};
	sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
	sci.surface = vkGlobals.surface;
	sci.minImageCount = numImages;
	sci.imageFormat = swapFormat;
	sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	sci.imageExtent = ext;
	sci.imageArrayLayers = 1;
	sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	sci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ?
		VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform;
	sci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ?
		VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
	sci.presentMode = choosePresentMode(wantVsync);
	sci.clipped = VK_TRUE;
	sci.oldSwapchain = old;
	VKCHECK(vkCreateSwapchainKHR(vkGlobals.device, &sci, nil, &swapchain));
	if(old)
		vkDestroySwapchainKHR(vkGlobals.device, old, nil);
	haveVsync = wantVsync;
	swapExtent = ext;

	numSwapImages = 0;
	vkGetSwapchainImagesKHR(vkGlobals.device, swapchain, &numSwapImages, nil);
	if(numSwapImages > VK_MAX_SWAPIMAGES) numSwapImages = VK_MAX_SWAPIMAGES;
	vkGetSwapchainImagesKHR(vkGlobals.device, swapchain, &numSwapImages, swapImages);

	// depth
	VkImageCreateInfo ici = {};
	ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = depthFormat;
	ici.extent = { ext.width, ext.height, 1 };
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &depthImage, &depthAlloc, nil));
	VkImageViewCreateInfo vci = {};
	vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	vci.image = depthImage;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = depthFormat;
	bool hasStencil = depthFormat == VK_FORMAT_D24_UNORM_S8_UINT ||
		depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT || depthFormat == VK_FORMAT_D16_UNORM_S8_UINT;
	vci.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT | (hasStencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u), 0, 1, 0, 1 };
	VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &depthView));

	for(uint32 i = 0; i < numSwapImages; i++){
		vci.image = swapImages[i];
		vci.format = swapFormat;
		vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &swapViews[i]));

		VkImageView atts[2] = { swapViews[i], depthView };
		VkFramebufferCreateInfo fci = {};
		fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
		fci.renderPass = vkGlobals.renderPass;
		fci.attachmentCount = 2;
		fci.pAttachments = atts;
		fci.width = ext.width;
		fci.height = ext.height;
		fci.layers = 1;
		VKCHECK(vkCreateFramebuffer(vkGlobals.device, &fci, nil, &framebuffers[i]));

		VkSemaphoreCreateInfo sci2 = {};
		sci2.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
		VKCHECK(vkCreateSemaphore(vkGlobals.device, &sci2, nil, &renderSems[i]));
	}
	swapchainBroken = false;
	return true;
}

static bool
recreateSwapchain(void)
{
	VKCHECK(vkDeviceWaitIdle(vkGlobals.device));
	destroySwapchainResources();
	return createSwapchain();
}

static void
createRenderPass(void)
{
	VkAttachmentDescription att[2] = {};
	att[0].format = swapFormat;
	att[0].samples = VK_SAMPLE_COUNT_1_BIT;
	att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	att[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	att[1].format = depthFormat;
	att[1].samples = VK_SAMPLE_COUNT_1_BIT;
	att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

	VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
	VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
	VkSubpassDescription sub = {};
	sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	sub.colorAttachmentCount = 1;
	sub.pColorAttachments = &cref;
	sub.pDepthStencilAttachment = &dref;

	VkSubpassDependency dep = {};
	dep.srcSubpass = VK_SUBPASS_EXTERNAL;
	dep.dstSubpass = 0;
	dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
	dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
	dep.srcAccessMask = 0;
	dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

	VkRenderPassCreateInfo rpci = {};
	rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
	rpci.attachmentCount = 2;
	rpci.pAttachments = att;
	rpci.subpassCount = 1;
	rpci.pSubpasses = &sub;
	rpci.dependencyCount = 1;
	rpci.pDependencies = &dep;
	VKCHECK(vkCreateRenderPass(vkGlobals.device, &rpci, nil, &vkGlobals.renderPass));
}

void vkResetDrawState(void);	// vkdraw.cpp
void vkSetViewportRect(int x, int y, int w, int h);	// vkdraw.cpp

bool
vkBeginRendering(void)
{
	if(rendering)
		return true;
	beginFrameSlot();
	Frame *f = &frames[curFrame];

	if(swapchainBroken || haveVsync != wantVsync)
		if(!recreateSwapchain())
			return false;

	VkResult r;
	for(;;){
		r = vkAcquireNextImageKHR(vkGlobals.device, swapchain, UINT64_MAX, f->acquireSem, VK_NULL_HANDLE, &curImage);
		if(r == VK_ERROR_OUT_OF_DATE_KHR){
			if(!recreateSwapchain())
				return false;
			continue;
		}
		if(r == VK_SUBOPTIMAL_KHR)
			swapchainBroken = true;
		else if(r != VK_SUCCESS)
			vkFail("vkAcquireNextImageKHR", r, __FILE__, __LINE__);
		break;
	}

	beginCmd(f->cmd);
	VkClearValue clear[2];
	clear[0].color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
	clear[1].depthStencil = { 1.0f, 0 };
	VkRenderPassBeginInfo rbi = {};
	rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	rbi.renderPass = vkGlobals.renderPass;
	rbi.framebuffer = framebuffers[curImage];
	rbi.renderArea.extent = swapExtent;
	rbi.clearValueCount = 2;
	rbi.pClearValues = clear;
	vkCmdBeginRenderPass(f->cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	rendering = true;
	vkResetDrawState();
	return true;
}

/*
 * Camera
 */

void beginUpdateMatrices(Camera *cam);	// vkdraw.cpp

static Rect
getFramebufferRect(Raster *frameBuffer)
{
	Rect r;
	Raster *fb = frameBuffer->parent;
	if(fb->type == Raster::CAMERA){
		r.w = swapExtent.width;
		r.h = swapExtent.height;
	}else{
		r.w = fb->width;
		r.h = fb->height;
	}
	r.x = 0;
	r.y = 0;
	// Got a subraster. Vulkan's y is from the top like RW's
	if(frameBuffer != fb){
		r.x = frameBuffer->offsetX;
		r.y = frameBuffer->offsetY;
		r.w = frameBuffer->width;
		r.h = frameBuffer->height;
	}
	return r;
}

static void
beginUpdate(Camera *cam)
{
	beginUpdateMatrices(cam);
	Raster *fbuf = cam->frameBuffer->parent;
	if(fbuf->type != Raster::CAMERA){
		// TODO: render to texture
		static bool warned;
		if(!warned){ fprintf(stderr, "librw vulkan: render to texture not implemented yet\n"); warned = true; }
	}
	if(!vkBeginRendering())
		return;
	Rect r = getFramebufferRect(cam->frameBuffer);
	vkSetViewportRect(r.x, r.y, r.w, r.h);
}

static void
endUpdate(Camera *cam)
{
}

static void
clearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	if(!vkBeginRendering())
		return;
	Rect r = getFramebufferRect(cam->frameBuffer);
	if(r.x < 0) { r.w += r.x; r.x = 0; }
	if(r.y < 0) { r.h += r.y; r.y = 0; }
	if(r.x + r.w > (int)swapExtent.width) r.w = swapExtent.width - r.x;
	if(r.y + r.h > (int)swapExtent.height) r.h = swapExtent.height - r.y;
	if(r.w <= 0 || r.h <= 0)
		return;

	VkClearAttachment ca[2];
	uint32 n = 0;
	if(mode & Camera::CLEARIMAGE){
		RGBAf colf;
		convColor(&colf, col);
		ca[n].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		ca[n].colorAttachment = 0;
		ca[n].clearValue.color = { { colf.red, colf.green, colf.blue, colf.alpha } };
		n++;
	}
	VkImageAspectFlags ds = 0;
	if(mode & Camera::CLEARZ)
		ds |= VK_IMAGE_ASPECT_DEPTH_BIT;
	if((mode & Camera::CLEARSTENCIL) &&
	   (depthFormat == VK_FORMAT_D24_UNORM_S8_UINT || depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT ||
	    depthFormat == VK_FORMAT_D16_UNORM_S8_UINT))
		ds |= VK_IMAGE_ASPECT_STENCIL_BIT;
	if(ds){
		ca[n].aspectMask = ds;
		ca[n].colorAttachment = 0;
		ca[n].clearValue.depthStencil = { 1.0f, 0 };
		n++;
	}
	if(n == 0)
		return;
	VkClearRect cr;
	cr.rect.offset = { r.x, r.y };
	cr.rect.extent = { (uint32)r.w, (uint32)r.h };
	cr.baseArrayLayer = 0;
	cr.layerCount = 1;
	vkCmdClearAttachments(frames[curFrame].cmd, n, ca, 1, &cr);
}

static void
showRaster(Raster *raster, uint32 flags)
{
	wantVsync = !!(flags & Raster::FLIPWAITVSYNCH);
	if(!frameActive)
		return;
	submitFrame(true);
}

static bool32
rasterRenderFast(Raster *raster, int32 x, int32 y)
{
	// TODO: copy framebuffer to texture
	return 0;
}

/*
 * Device creation
 */

static int
openSDL2(EngineOpenParams *openparams)
{
	win.winWidth = openparams->width;
	win.winHeight = openparams->height;
	win.winTitle = openparams->windowtitle;
	win.pWindow = openparams->window;

	memset(&gl3Caps, 0, sizeof(gl3Caps));
	// we store everything as RGBA8 like GLES does
	gl3Caps.gles = 1;
	gl3Caps.glversion = 30;
	gl3Caps.dxtSupported = false;
	gl3Caps.astcSupported = false;
	gl3Caps.maxAnisotropy = 1.0f;

	if(SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMECONTROLLER | SDL_INIT_JOYSTICK)){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}
	win.numMonitors = SDL_GetNumVideoDisplays();
	makeVideoModeList(0);
	return 1;
}

static int
closeSDL2(void)
{
	SDL_QuitSubSystem(SDL_INIT_VIDEO);
	return 1;
}

static bool
hasLayer(const char *name)
{
	uint32 n = 0;
	vkEnumerateInstanceLayerProperties(&n, nil);
	std::vector<VkLayerProperties> layers(n);
	vkEnumerateInstanceLayerProperties(&n, layers.data());
	for(VkLayerProperties &l : layers)
		if(strcmp(l.layerName, name) == 0)
			return true;
	return false;
}

static int
startVulkan(void)
{
	DisplayMode *mode = &win.modes[win.currentMode];
	SDL_Window *w;
	if(mode->flags & VIDEOMODEEXCLUSIVE){
		w = SDL_CreateWindow(win.winTitle, SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
			mode->mode.w, mode->mode.h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN | SDL_WINDOW_FULLSCREEN);
		if(w) SDL_SetWindowDisplayMode(w, &mode->mode);
	}else{
		w = SDL_CreateWindow(win.winTitle, SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED,
			win.winWidth, win.winHeight, SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN);
		if(w) SDL_SetWindowDisplayMode(w, nil);
	}
	if(w == nil){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}
	win.window = w;
	*win.pWindow = w;

	// instance
	uint32 numExt = 0;
	SDL_Vulkan_GetInstanceExtensions(w, &numExt, nil);
	std::vector<const char*> exts(numExt);
	SDL_Vulkan_GetInstanceExtensions(w, &numExt, exts.data());
	std::vector<const char*> layers;
	const char *val = getenv("RW_VK_VALIDATE");
	if(val && atoi(val)){
		if(hasLayer("VK_LAYER_KHRONOS_validation"))
			layers.push_back("VK_LAYER_KHRONOS_validation");
		else
			fprintf(stderr, "librw vulkan: validation layer not installed\n");
	}

	VkApplicationInfo app = {};
	app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	app.pApplicationName = win.winTitle;
	app.pEngineName = "librw";
	app.apiVersion = VK_API_VERSION_1_1;
	VkInstanceCreateInfo ici = {};
	ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	ici.pApplicationInfo = &app;
	ici.enabledExtensionCount = exts.size();
	ici.ppEnabledExtensionNames = exts.data();
	ici.enabledLayerCount = layers.size();
	ici.ppEnabledLayerNames = layers.data();
	VKCHECK(vkCreateInstance(&ici, nil, &vkGlobals.instance));

	if(!SDL_Vulkan_CreateSurface(w, vkGlobals.instance, &vkGlobals.surface)){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}

	// physical device with a graphics queue that can present
	uint32 numDev = 0;
	vkEnumeratePhysicalDevices(vkGlobals.instance, &numDev, nil);
	std::vector<VkPhysicalDevice> devs(numDev);
	vkEnumeratePhysicalDevices(vkGlobals.instance, &numDev, devs.data());
	vkGlobals.physDevice = VK_NULL_HANDLE;
	for(VkPhysicalDevice pd : devs){
		uint32 nq = 0;
		vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nil);
		std::vector<VkQueueFamilyProperties> qs(nq);
		vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qs.data());
		for(uint32 i = 0; i < nq; i++){
			VkBool32 present = VK_FALSE;
			vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, vkGlobals.surface, &present);
			if((qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present){
				vkGlobals.physDevice = pd;
				vkGlobals.queueFamily = i;
				break;
			}
		}
		if(vkGlobals.physDevice)
			break;
	}
	if(vkGlobals.physDevice == VK_NULL_HANDLE){
		RWERROR((ERR_GENERAL, "no Vulkan device can present to this window"));
		return 0;
	}
	vkGetPhysicalDeviceProperties(vkGlobals.physDevice, &vkGlobals.props);
	printf("Vulkan device: %s (API %d.%d.%d, driver %x)\n", vkGlobals.props.deviceName,
		VK_VERSION_MAJOR(vkGlobals.props.apiVersion), VK_VERSION_MINOR(vkGlobals.props.apiVersion),
		VK_VERSION_PATCH(vkGlobals.props.apiVersion), vkGlobals.props.driverVersion);

	// device
	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci = {};
	qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	qci.queueFamilyIndex = vkGlobals.queueFamily;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;
	const char *devExts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
	VkDeviceCreateInfo dci = {};
	dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	dci.enabledExtensionCount = 1;
	dci.ppEnabledExtensionNames = devExts;
	VKCHECK(vkCreateDevice(vkGlobals.physDevice, &dci, nil, &vkGlobals.device));
	vkGetDeviceQueue(vkGlobals.device, vkGlobals.queueFamily, 0, &vkGlobals.queue);

	VmaAllocatorCreateInfo aci = {};
	aci.vulkanApiVersion = VK_API_VERSION_1_1;
	aci.physicalDevice = vkGlobals.physDevice;
	aci.device = vkGlobals.device;
	aci.instance = vkGlobals.instance;
	VKCHECK(vmaCreateAllocator(&aci, &vkGlobals.allocator));

	// formats
	uint32 nf = 0;
	vkGetPhysicalDeviceSurfaceFormatsKHR(vkGlobals.physDevice, vkGlobals.surface, &nf, nil);
	std::vector<VkSurfaceFormatKHR> fmts(nf);
	vkGetPhysicalDeviceSurfaceFormatsKHR(vkGlobals.physDevice, vkGlobals.surface, &nf, fmts.data());
	swapFormat = fmts[0].format;
	for(VkSurfaceFormatKHR &f : fmts)
		if(f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM){
			swapFormat = f.format;
			break;
		}
	static const VkFormat depthFormats[] = {
		VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT,
		VK_FORMAT_D16_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM
	};
	depthFormat = VK_FORMAT_UNDEFINED;
	for(VkFormat df : depthFormats){
		VkFormatProperties fp;
		vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, df, &fp);
		if(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT){
			depthFormat = df;
			break;
		}
	}
	assert(depthFormat != VK_FORMAT_UNDEFINED);

	createRenderPass();

	// frames
	for(int i = 0; i < VK_NUM_FRAMES; i++){
		Frame *f = &frames[i];
		VkCommandPoolCreateInfo pci = {};
		pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		pci.queueFamilyIndex = vkGlobals.queueFamily;
		VKCHECK(vkCreateCommandPool(vkGlobals.device, &pci, nil, &f->pool));
		VkCommandBufferAllocateInfo cai = {};
		cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		cai.commandPool = f->pool;
		cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		cai.commandBufferCount = 1;
		VKCHECK(vkAllocateCommandBuffers(vkGlobals.device, &cai, &f->cmd));
		VKCHECK(vkAllocateCommandBuffers(vkGlobals.device, &cai, &f->uploadCmd));
		VkFenceCreateInfo fci = {};
		fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
		VKCHECK(vkCreateFence(vkGlobals.device, &fci, nil, &f->fence));
		VkSemaphoreCreateInfo sci = {};
		sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
		VKCHECK(vkCreateSemaphore(vkGlobals.device, &sci, nil, &f->acquireSem));
		f->submitted = false;
	}
	curFrame = 0;
	lastSubmitted = -1;
	frameActive = false;

	if(!createSwapchain()){
		RWERROR((ERR_GENERAL, "can't create swapchain"));
		return 0;
	}
	return 1;
}

static void
createLayoutsAndPools(void)
{
	VkDescriptorSetLayoutBinding ub[UB_NUM];
	for(int i = 0; i < UB_NUM; i++){
		ub[i] = {};
		ub[i].binding = i;
		ub[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		ub[i].descriptorCount = 1;
		ub[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	VkDescriptorSetLayoutCreateInfo lci = {};
	lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	lci.bindingCount = UB_NUM;
	lci.pBindings = ub;
	VKCHECK(vkCreateDescriptorSetLayout(vkGlobals.device, &lci, nil, &vkGlobals.uboSetLayout));

	VkDescriptorSetLayoutBinding tb = {};
	tb.binding = 0;
	tb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	tb.descriptorCount = 1;
	tb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	lci.bindingCount = 1;
	lci.pBindings = &tb;
	VKCHECK(vkCreateDescriptorSetLayout(vkGlobals.device, &lci, nil, &vkGlobals.texSetLayout));

	VkDescriptorSetLayout sets[3] = { vkGlobals.uboSetLayout, vkGlobals.texSetLayout, vkGlobals.texSetLayout };
	VkPipelineLayoutCreateInfo plci = {};
	plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	plci.setLayoutCount = 3;
	plci.pSetLayouts = sets;
	VKCHECK(vkCreatePipelineLayout(vkGlobals.device, &plci, nil, &vkGlobals.pipeLayout));

	VkDescriptorPoolSize ps[2];
	ps[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	ps[0].descriptorCount = 64*UB_NUM;
	ps[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	ps[1].descriptorCount = 16384;
	VkDescriptorPoolCreateInfo dpci = {};
	dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
	dpci.maxSets = 16384 + 64;
	dpci.poolSizeCount = 2;
	dpci.pPoolSizes = ps;
	VKCHECK(vkCreateDescriptorPool(vkGlobals.device, &dpci, nil, &vkGlobals.descPool));

	VkPipelineCacheCreateInfo pcci = {};
	pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
	VKCHECK(vkCreatePipelineCache(vkGlobals.device, &pcci, nil, &vkGlobals.pipeCache));

	// dummy vertex data for attributes a mesh doesn't have:
	// GL's default attribute value (0,0,0,1)
	VkBufferCreateInfo bci = {};
	bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bci.size = 32;
	bci.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo ai;
	VKCHECK(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci, &vkGlobals.dummyVbuf, &vkGlobals.dummyValloc, &ai));
	float dummy[8] = { 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f };
	memcpy(ai.pMappedData, dummy, sizeof(dummy));
	vmaFlushAllocation(vkGlobals.allocator, vkGlobals.dummyValloc, 0, VK_WHOLE_SIZE);
}

void vkCreateWhiteTexture(void);	// vkraster.cpp
void vkDestroyWhiteTexture(void);
void vkDestroySamplers(void);

static int
initVulkan(void)
{
	createLayoutsAndPools();
	vkCreateShaders();
	vkCreateWhiteTexture();
	openIm2D();
	openIm3D();
	return 1;
}

static int
termVulkan(void)
{
	if(frameActive)
		submitFrame(false);
	VKCHECK(vkDeviceWaitIdle(vkGlobals.device));
	for(int i = 0; i < VK_NUM_FRAMES; i++)
		freeGarbage(&frames[i]);
	closeIm3D();
	closeIm2D();
	vkDestroyWhiteTexture();
	for(int i = 0; i < VK_NUM_FRAMES; i++)
		freeGarbage(&frames[i]);
	vkDestroyPipelines();
	vkDestroyShaders();
	vkDestroySamplers();
	return 1;
}

static int
stopVulkan(void)
{
	VkDevice dev = vkGlobals.device;
	destroySwapchainResources();
	vkDestroySwapchainKHR(dev, swapchain, nil);
	swapchain = VK_NULL_HANDLE;
	for(int i = 0; i < VK_NUM_FRAMES; i++){
		Frame *f = &frames[i];
		for(RingChunk &c : f->chunks)
			vmaDestroyBuffer(vkGlobals.allocator, c.buf, c.alloc);
		f->chunks.clear();
		vkDestroyFence(dev, f->fence, nil);
		vkDestroySemaphore(dev, f->acquireSem, nil);
		vkDestroyCommandPool(dev, f->pool, nil);
	}
	vmaDestroyBuffer(vkGlobals.allocator, vkGlobals.dummyVbuf, vkGlobals.dummyValloc);
	vkDestroyPipelineCache(dev, vkGlobals.pipeCache, nil);
	vkDestroyDescriptorPool(dev, vkGlobals.descPool, nil);
	vkDestroyPipelineLayout(dev, vkGlobals.pipeLayout, nil);
	vkDestroyDescriptorSetLayout(dev, vkGlobals.texSetLayout, nil);
	vkDestroyDescriptorSetLayout(dev, vkGlobals.uboSetLayout, nil);
	vkDestroyRenderPass(dev, vkGlobals.renderPass, nil);
	vmaDestroyAllocator(vkGlobals.allocator);
	vkDestroyDevice(dev, nil);
	vkDestroySurfaceKHR(vkGlobals.instance, vkGlobals.surface, nil);
	vkDestroyInstance(vkGlobals.instance, nil);
	SDL_DestroyWindow(win.window);
	return 1;
}

static int
deviceSystemSDL2(DeviceReq req, void *arg, int32 n)
{
	VideoMode *rwmode;

	switch(req){
	case DEVICEOPEN:
		return openSDL2((EngineOpenParams*)arg);
	case DEVICECLOSE:
		return closeSDL2();
	case DEVICEINIT:
		return startVulkan() && initVulkan();
	case DEVICETERM:
		return termVulkan() && stopVulkan();
	case DEVICEFINALIZE:
		return 1;

	case DEVICEGETNUMSUBSYSTEMS:
		return win.numMonitors;
	case DEVICEGETCURRENTSUBSYSTEM:
		return win.currentMonitor;
	case DEVICESETSUBSYSTEM:
		if(n >= win.numMonitors)
			return 0;
		win.currentMonitor = n;
		return 1;
	case DEVICEGETSUBSSYSTEMINFO:
		if(n >= win.numMonitors)
			return 0;
		strncpy(((SubSystemInfo*)arg)->name, SDL_GetDisplayName(n), sizeof(SubSystemInfo::name));
		return 1;

	case DEVICEGETNUMVIDEOMODES:
		return win.numModes;
	case DEVICEGETCURRENTVIDEOMODE:
		return win.currentMode;
	case DEVICESETVIDEOMODE:
		if(n >= win.numModes)
			return 0;
		win.currentMode = n;
		return 1;
	case DEVICEGETVIDEOMODEINFO:
		rwmode = (VideoMode*)arg;
		rwmode->width = win.modes[n].mode.w;
		rwmode->height = win.modes[n].mode.h;
		rwmode->depth = win.modes[n].depth;
		rwmode->flags = win.modes[n].flags;
		return 1;

	case DEVICEGETMAXMULTISAMPLINGLEVELS:
	case DEVICEGETMULTISAMPLINGLEVELS:
		return 1;
	case DEVICESETMULTISAMPLINGLEVELS:
		return 1;
	default:
		assert(0 && "not implemented");
		return 0;
	}
	return 1;
}

void setRenderState(int32 state, void *pvalue);	// vkdraw.cpp
void *getRenderState(int32 state);

Device renderdevice = {
	-1.0f, 1.0f,
	gl3::beginUpdate,
	gl3::endUpdate,
	gl3::clearCamera,
	gl3::showRaster,
	gl3::rasterRenderFast,
	gl3::setRenderState,
	gl3::getRenderState,
	gl3::im2DRenderLine,
	gl3::im2DRenderTriangle,
	gl3::im2DRenderPrimitive,
	gl3::im2DRenderIndexedPrimitive,
	gl3::im3DTransform,
	gl3::im3DRenderPrimitive,
	gl3::im3DRenderIndexedPrimitive,
	gl3::im3DEnd,
	gl3::deviceSystemSDL2
};

/*
 * Driver plugin
 */

ObjPipeline *makeDefaultPipeline(void);	// vkpipe.cpp
extern int32 nativeRasterOffset;
void registerNativeRaster(void);

static void*
driverOpen(void *o, int32, int32)
{
	engine->driver[PLATFORM_GL3]->defaultPipeline = makeDefaultPipeline();
	engine->driver[PLATFORM_GL3]->rasterNativeOffset = nativeRasterOffset;
	engine->driver[PLATFORM_GL3]->rasterCreate       = rasterCreate;
	engine->driver[PLATFORM_GL3]->rasterLock         = rasterLock;
	engine->driver[PLATFORM_GL3]->rasterUnlock       = rasterUnlock;
	engine->driver[PLATFORM_GL3]->rasterNumLevels    = rasterNumLevels;
	engine->driver[PLATFORM_GL3]->imageFindRasterFormat = imageFindRasterFormat;
	engine->driver[PLATFORM_GL3]->rasterFromImage    = rasterFromImage;
	engine->driver[PLATFORM_GL3]->rasterToImage      = rasterToImage;
	return o;
}

static void*
driverClose(void *o, int32, int32)
{
	return o;
}

void
registerPlatformPlugins(void)
{
	Driver::registerPlugin(PLATFORM_GL3, 0, PLATFORM_GL3,
	                       driverOpen, driverClose);
	registerNativeRaster();
}

}
}

#endif
