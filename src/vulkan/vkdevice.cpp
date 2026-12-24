// librw GL3 platform on Vulkan: instance, device, swapchain, frames.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <vector>
#include <string>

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
	enum { BUFFER, IMAGE, SET, FRAMEBUFFER, VIEW } type;
	VkBuffer buf;
	VkImage img;
	VkImageView view;
	VmaAllocation alloc;
	VkDescriptorSet set;
	VkFramebuffer fb;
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
static bool cmdRecording;	// main cmd begun
static bool swapAcquired;	// swapchain image acquired this frame
static bool acquireWaited;	// a submit already waited on the acquire semaphore
static bool swapPassBegun;	// swapchain pass begun this frame; later begins load
static bool passActive;		// a render pass is open on the main cmd
static VkRasterData *passTarget;	// raster rendered to by the open pass, nil: swapchain
static VkRasterData *passDepth;
static VkRasterData *wantTarget;	// where draws go (camera's frame buffer), nil: swapchain
static VkRasterData *wantDepth;
static bool swapchainBroken;
static Rect swapRect;		// viewport of the last camera on the swapchain
static bool haveSwapRect;

static std::vector<VkRasterData*> pendingImages;

// swapchain
static VkSwapchainKHR swapchain;
static VkFormat swapFormat;
static VkExtent2D swapExtent;
static int lastDrawableW, lastDrawableH;
static uint32 numSwapImages;
static VkImage swapImages[VK_MAX_SWAPIMAGES];
static VkImageView swapViews[VK_MAX_SWAPIMAGES];
static VkFramebuffer framebuffers[VK_MAX_SWAPIMAGES];
static VkSemaphore renderSems[VK_MAX_SWAPIMAGES];
static uint32 curImage;
static VkFormat depthFormat;
static VkImageAspectFlags
depthAspect(void)
{
	bool stencil = depthFormat == VK_FORMAT_D24_UNORM_S8_UINT ||
		depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT || depthFormat == VK_FORMAT_D16_UNORM_S8_UINT;
	return VK_IMAGE_ASPECT_DEPTH_BIT | (stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
}
static VkImage depthImage;
static VmaAllocation depthAlloc;
static VkImageView depthView;
static bool wantVsync = true, haveVsync = true;
// Render pass variants, all compatible with vkGlobals.renderPass (clear, depth not stored).
// Copying the framebuffer mid-frame (rasterRenderFast) ends the pass and resumes with rpLoad;
// depth is only stored when the previous frame needed a break, to save bandwidth on Mali.
static VkRenderPass rpClearStore, rpLoad;
static VkRenderPass rpTarget;	// render to texture (RGBA8 + depth, load/store)
static bool canCopyFb;		// swapchain images usable as blit source
static bool canReadFb;		// swapchain images usable as copy source
// multisampling of the swapchain passes
static uint32 wantSamples = 1;
static VkSampleCountFlagBits msaaSamples = VK_SAMPLE_COUNT_1_BIT;
static VkImage msaaImage;
static VmaAllocation msaaAlloc;
static VkImageView msaaView;
static bool breakThisFrame, breakLastFrame;

// PS2 mode (RW_VK_PS2=1): the main camera renders to an offscreen image of the PS2's
// resolution, which a final pass scales to the swapchain. When it's off, scene->extent is
// swapExtent and cameras render straight to the swapchain.
static bool sceneMode;
static bool sceneNative;	// RW_VK_PS2_RES=native: offscreen, but at the window's size
static uint32 sceneW = 640, sceneH = 448;
static bool sceneNearest;	// RW_VK_PS2_FILTER=nearest
static bool sceneGs;		// the GS's math and alpha test. RW_VK_PS2_GS=0: off
static bool sceneFlicker;	// blend neighbouring lines like the PS2's video output. RW_VK_PS2_FLICKER=0: off
static bool sceneNoGs;
static PS2Options ps2Wanted = { 0, 640, 448, 1, 0, 0, 0.0f };
static bool ps2Changed;		// ps2Wanted isn't in effect yet
static bool scene16Bit;		// RW_VK_PS2_16BIT=1: dithered 16 bit frame buffer
// What cameras render to. The first is the game's, the second as large as the picture in the
// window, for menus (setPS2Menu). They are swapped between frames.
struct Scene
{
	VkExtent2D extent;
	VkImage image, depth;
	VmaAllocation alloc, depthAlloc;
	VkImageView view, depthView;
	VkFramebuffer fb;
	VkPipeline outputPipe;
	VkDescriptorSet outputSet;
	bool outputSetDirty;
};
static Scene scenes[2];
static Scene *scene = &scenes[0];
static bool ps2Menu;
static VkPipeline overlayPipe;	// the first scene's outputPipe for drawing to the second
static VkRenderPass rpOutput;
static VkPipelineLayout outputLayout;
static VkSampler outputSampler;
static bool outputDone;		// the final pass is recorded: the frame is in the swapchain image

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
		case Garbage::FRAMEBUFFER:
			vkDestroyFramebuffer(vkGlobals.device, g.fb, nil);
			break;
		case Garbage::VIEW:
			vkDestroyImageView(vkGlobals.device, g.view, nil);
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
vkDeferDestroyFramebuffer(VkFramebuffer fb)
{
	if(fb == VK_NULL_HANDLE) return;
	Garbage g = {};
	g.type = Garbage::FRAMEBUFFER;
	g.fb = fb;
	garbageFrame()->garbage.push_back(g);
}

void
vkDeferDestroyView(VkImageView view)
{
	if(view == VK_NULL_HANDLE) return;
	Garbage g = {};
	g.type = Garbage::VIEW;
	g.view = view;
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
	static const uint32 sizes[UB_NUM_BINDINGS] = {
		sizeof(UniformScene), sizeof(UniformObject),
		sizeof(UniformDraw), sizeof(UniformBones), VK_GENERIC_UBO_RANGE
	};
	VkDescriptorBufferInfo bi[UB_NUM_BINDINGS];
	VkWriteDescriptorSet w[UB_NUM_BINDINGS];
	for(int i = 0; i < UB_NUM_BINDINGS; i++){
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
	vkUpdateDescriptorSets(vkGlobals.device, UB_NUM_BINDINGS, w, 0, nil);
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

static void changeSceneMode(void);

static void
beginFrameSlot(void)
{
	if(frameActive)
		return;
	if(ps2Changed)
		changeSceneMode();
	scene = &scenes[sceneMode && ps2Menu];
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
	cmdRecording = false;
	swapAcquired = false;
	acquireWaited = false;
	swapPassBegun = false;
	outputDone = false;
	passActive = false;
	passTarget = nil;
	passDepth = nil;
}

static void
beginCmd(VkCommandBuffer cmd)
{
	VkCommandBufferBeginInfo bi = {};
	bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VKCHECK(vkBeginCommandBuffer(cmd, &bi));
}

static void
ensureCmd(void)
{
	beginFrameSlot();
	if(!cmdRecording){
		beginCmd(frames[curFrame].cmd);
		cmdRecording = true;
	}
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
vkRingAlloc(uint32 size, uint32 align, VkBuffer *buf, VkDeviceSize *offset, uint32 reserve)
{
	beginFrameSlot();
	Frame *f = &frames[curFrame];
	assert(size <= RING_CHUNK_SIZE);
	// reserve: the space a descriptor's range covers from here on
	uint32 need = reserve > size ? reserve : size;
	uint32 off = (f->ringOffset + align-1) & ~(align-1);
	if(off + need > RING_CHUNK_SIZE){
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

static void finishTarget(VkCommandBuffer cmd, VkRasterData *vr);

// End the open render pass. A swapchain pass that ends before the frame is done
// has to be resumed with a load pass, so the next frame keeps depth for that.
static void
endPass(bool final)
{
	if(!passActive) return;
	VkCommandBuffer cmd = frames[curFrame].cmd;
	vkCmdEndRenderPass(cmd);
	if(passTarget)
		finishTarget(cmd, passTarget);
	else if(!final)
		breakThisFrame = true;
	passActive = false;
	passTarget = nil;
	passDepth = nil;
}

// Submit what is recorded for this slot. At the end of a frame this presents and
// moves to the next slot; otherwise it waits for the GPU and recording continues
// in the same slot (the command buffers are reset when begun again).
static void
submitCmds(bool endOfFrame, bool present)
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
	if(cmdRecording){
		endPass(endOfFrame);
		VKCHECK(vkEndCommandBuffer(f->cmd));
		cmds[numCmds++] = f->cmd;
		cmdRecording = false;
	}

	bool doPresent = endOfFrame && present && swapAcquired;
	VkSubmitInfo si = {};
	si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	si.commandBufferCount = numCmds;
	si.pCommandBuffers = cmds;
	VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
	if(swapAcquired && !acquireWaited){
		si.waitSemaphoreCount = 1;
		si.pWaitSemaphores = &f->acquireSem;
		si.pWaitDstStageMask = &waitStage;
		acquireWaited = true;
	}
	if(doPresent){
		si.signalSemaphoreCount = 1;
		si.pSignalSemaphores = &renderSems[curImage];
	}
	VKCHECK(vkResetFences(vkGlobals.device, 1, &f->fence));
	VKCHECK(vkQueueSubmit(vkGlobals.queue, 1, &si, f->fence));
	f->submitted = true;

	if(doPresent){
		breakLastFrame = breakThisFrame;
		breakThisFrame = false;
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

	if(endOfFrame){
		frameActive = false;
		lastSubmitted = curFrame;
		curFrame = (curFrame+1) % VK_NUM_FRAMES;
	}else{
		VKCHECK(vkWaitForFences(vkGlobals.device, 1, &f->fence, VK_TRUE, UINT64_MAX));
		f->submitted = false;
	}
}

static void
submitFrame(bool present)
{
	submitCmds(true, present);
}

// Make everything recorded so far happen, e.g. before reading back.
// Rendering continues afterwards (render passes are resumed).
void
vkFlushUploadsAndWait(void)
{
	if(!frameActive)
		return;
	submitCmds(false, false);
}

// Command buffer for copies that must see what was drawn so far:
// the main one (outside a render pass) if it is recording, else the upload one.
VkCommandBuffer
vkGetTransferCmd(bool *isMain)
{
	beginFrameSlot();
	if(cmdRecording){
		endPass(false);
		*isMain = true;
		return frames[curFrame].cmd;
	}
	*isMain = false;
	return vkGetUploadCmd();
}

/*
 * Swapchain
 */

// where the picture is in the window
static VkRect2D
pictureRect(void)
{
	VkRect2D r = { { 0, 0 }, swapExtent };
	if(ps2Wanted.aspect > 0.0f){
		r.extent.width = std::min(swapExtent.width, (uint32)(swapExtent.height*ps2Wanted.aspect + 0.5f));
		r.extent.height = std::min(swapExtent.height, (uint32)(swapExtent.width/ps2Wanted.aspect + 0.5f));
		r.offset.x = (swapExtent.width - r.extent.width)/2;
		r.offset.y = (swapExtent.height - r.extent.height)/2;
	}
	return r;
}

static void
destroySwapchainResources(void)
{
	for(uint32 i = 0; i < numSwapImages; i++){
		vkDestroyFramebuffer(vkGlobals.device, framebuffers[i], nil);
		vkDestroyImageView(vkGlobals.device, swapViews[i], nil);
		vkDestroySemaphore(vkGlobals.device, renderSems[i], nil);
	}
	for(Scene &sc : scenes)
		if(sc.view){
			vkDestroyFramebuffer(vkGlobals.device, sc.fb, nil);
			vkDestroyImageView(vkGlobals.device, sc.view, nil);
			vmaDestroyImage(vkGlobals.allocator, sc.image, sc.alloc);
			vkDestroyImageView(vkGlobals.device, sc.depthView, nil);
			vmaDestroyImage(vkGlobals.allocator, sc.depth, sc.depthAlloc);
			sc.view = VK_NULL_HANDLE;
		}
	if(depthView){
		vkDestroyImageView(vkGlobals.device, depthView, nil);
		vmaDestroyImage(vkGlobals.allocator, depthImage, depthAlloc);
		depthView = VK_NULL_HANDLE;
	}
	if(msaaView){
		vkDestroyImageView(vkGlobals.device, msaaView, nil);
		vmaDestroyImage(vkGlobals.allocator, msaaImage, msaaAlloc);
		msaaView = VK_NULL_HANDLE;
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
	int w = 0, h = 0;
	SDL_Vulkan_GetDrawableSize(win.window, &w, &h);
	if(w <= 0 || h <= 0)
		return false;
	VkExtent2D ext = caps.currentExtent;
	if(ext.width == 0xFFFFFFFF){
		ext.width = std::min(caps.maxImageExtent.width, std::max(caps.minImageExtent.width, uint32(w)));
		ext.height = std::min(caps.maxImageExtent.height, std::max(caps.minImageExtent.height, uint32(h)));
	}
	if(ext.width == 0 || ext.height == 0)
		return false;	// minimized

	uint32 numImages = caps.minImageCount + 1;
	if(numImages < 3) numImages = 3;
	if(caps.maxImageCount && numImages > caps.maxImageCount) numImages = caps.maxImageCount;
	if(numImages > VK_MAX_SWAPIMAGES) numImages = VK_MAX_SWAPIMAGES;

	VkSwapchainKHR old = swapchain;
	// Keep the old resources intact until the surface has a usable extent.
	if(old){
		VKCHECK(vkDeviceWaitIdle(vkGlobals.device));
		destroySwapchainResources();
	}
	VkSwapchainCreateInfoKHR sci = {};
	sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
	sci.surface = vkGlobals.surface;
	sci.minImageCount = numImages;
	sci.imageFormat = swapFormat;
	sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	sci.imageExtent = ext;
	sci.imageArrayLayers = 1;
	sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	canReadFb = !!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
	if(canReadFb)
		sci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
	{
		VkFormatProperties fp;
		vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, swapFormat, &fp);
		canCopyFb = canReadFb && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT);
		if(!canCopyFb){
			static bool warned;
			if(!warned){ fprintf(stderr, "librw vulkan: can't blit from swapchain, no framebuffer copies\n"); warned = true; }
		}
	}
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
	scenes[0].extent = scenes[1].extent = sceneMode ? pictureRect().extent : ext;
	if(sceneMode && !sceneNative)
		scenes[0].extent = { sceneW, sceneH };
	lastDrawableW = w;
	lastDrawableH = h;
	haveSwapRect = false;
	if(getenv("RW_VK_TRACE_SIZE"))
		fprintf(stderr, "Vulkan drawable %dx%d, swapchain %ux%u\n", w, h, ext.width, ext.height);

	numSwapImages = 0;
	vkGetSwapchainImagesKHR(vkGlobals.device, swapchain, &numSwapImages, nil);
	if(numSwapImages > VK_MAX_SWAPIMAGES) numSwapImages = VK_MAX_SWAPIMAGES;
	vkGetSwapchainImagesKHR(vkGlobals.device, swapchain, &numSwapImages, swapImages);

	// depth
	VkImageCreateInfo ici = {};
	ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = depthFormat;
	ici.extent = { swapExtent.width, swapExtent.height, 1 };
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = msaaSamples;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if(!sceneMode)
		VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &depthImage, &depthAlloc, nil));
	VkImageViewCreateInfo vci = {};
	vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	vci.image = depthImage;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = depthFormat;
	vci.subresourceRange = { depthAspect(), 0, 1, 0, 1 };
	if(!sceneMode)
		VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &depthView));

	if(msaaSamples != VK_SAMPLE_COUNT_1_BIT){
		ici.format = swapFormat;
		ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
		VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &msaaImage, &msaaAlloc, nil));
		vci.image = msaaImage;
		vci.format = swapFormat;
		vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &msaaView));
	}

	for(int i = 0; i < 2 && sceneMode; i++){
		Scene *sc = &scenes[i];
		ici.extent = { sc->extent.width, sc->extent.height, 1 };
		ici.format = depthFormat;
		ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
		VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &sc->depth, &sc->depthAlloc, nil));
		vci.image = sc->depth;
		vci.format = depthFormat;
		vci.subresourceRange = { depthAspect(), 0, 1, 0, 1 };
		VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &sc->depthView));
		ici.format = swapFormat;
		ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
		VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &sc->image, &sc->alloc, nil));
		vci.image = sc->image;
		vci.format = swapFormat;
		vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &sc->view));
		VkImageView atts[2] = { sc->view, sc->depthView };
		VkFramebufferCreateInfo fci = {};
		fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
		fci.renderPass = vkGlobals.renderPass;
		fci.attachmentCount = 2;
		fci.pAttachments = atts;
		fci.width = sc->extent.width;
		fci.height = sc->extent.height;
		fci.layers = 1;
		VKCHECK(vkCreateFramebuffer(vkGlobals.device, &fci, nil, &sc->fb));
		sc->outputSetDirty = true;
		// framebuffer copies read the scene image
		VkFormatProperties fp;
		vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, swapFormat, &fp);
		canCopyFb = !!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT);
	}

	for(uint32 i = 0; i < numSwapImages; i++){
		vci.image = swapImages[i];
		vci.format = swapFormat;
		vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &swapViews[i]));

		VkImageView atts[3] = { swapViews[i], depthView, VK_NULL_HANDLE };
		if(msaaView){
			atts[0] = msaaView;
			atts[2] = swapViews[i];
		}
		VkFramebufferCreateInfo fci = {};
		fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
		fci.renderPass = sceneMode ? rpOutput : vkGlobals.renderPass;
		fci.attachmentCount = sceneMode ? 1 : msaaView ? 3 : 2;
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
	swapchainBroken = true;
	return createSwapchain();
}

// layout between passes of the image the main camera renders to
static VkImageLayout
mainLayout(void)
{
	return sceneMode ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
}

// The final pass of PS2 mode: the scene image drawn to the whole swapchain image
static VkRenderPass
makeOutputPass(void)
{
	VkAttachmentDescription att = {};
	att.format = swapFormat;
	att.samples = VK_SAMPLE_COUNT_1_BIT;
	att.loadOp = ps2Wanted.aspect > 0.0f ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
	VkSubpassDescription sub = {};
	sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	sub.colorAttachmentCount = 1;
	sub.pColorAttachments = &cref;
	VkSubpassDependency dep = {};
	dep.srcSubpass = VK_SUBPASS_EXTERNAL;
	dep.dstSubpass = 0;
	dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	VkRenderPassCreateInfo rpci = {};
	rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
	rpci.attachmentCount = 1;
	rpci.pAttachments = &att;
	rpci.subpassCount = 1;
	rpci.pSubpasses = &sub;
	rpci.dependencyCount = 1;
	rpci.pDependencies = &dep;
	VkRenderPass rp;
	VKCHECK(vkCreateRenderPass(vkGlobals.device, &rpci, nil, &rp));
	return rp;
}

// Swapchain passes: color (the swapchain image, or the multisample image resolved
// into it), depth. Target passes render to an RGBA8 texture and its depth.
// All variants of one kind are compatible, so pipelines only depend on the kind.
static VkRenderPass
makeRenderPass(bool target, bool load, bool store)
{
	VkSampleCountFlagBits samples = target ? VK_SAMPLE_COUNT_1_BIT : msaaSamples;
	bool msaa = samples != VK_SAMPLE_COUNT_1_BIT;
	VkAttachmentDescription att[3] = {};
	att[0].format = target ? VK_FORMAT_R8G8B8A8_UNORM : swapFormat;
	att[0].samples = samples;
	att[0].loadOp = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
	att[0].storeOp = msaa && !store ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
	att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	if(target){
		att[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	}else if(msaa){
		att[0].initialLayout = load ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
		att[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	}else{
		att[0].initialLayout = load ? mainLayout() : VK_IMAGE_LAYOUT_UNDEFINED;
		att[0].finalLayout = mainLayout();
	}
	att[1].format = depthFormat;
	att[1].samples = samples;
	att[1].loadOp = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
	att[1].storeOp = store ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
	att[1].stencilLoadOp = att[1].loadOp;
	att[1].stencilStoreOp = att[1].storeOp;
	att[1].initialLayout = load ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
	att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	// resolve target, completely overwritten
	att[2].format = swapFormat;
	att[2].samples = VK_SAMPLE_COUNT_1_BIT;
	att[2].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	att[2].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	att[2].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	att[2].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	att[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	att[2].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

	VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
	VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
	VkAttachmentReference rref = { 2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
	VkSubpassDescription sub = {};
	sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	sub.colorAttachmentCount = 1;
	sub.pColorAttachments = &cref;
	sub.pResolveAttachments = msaa ? &rref : nil;
	sub.pDepthStencilAttachment = &dref;

	VkSubpassDependency dep = {};
	dep.srcSubpass = VK_SUBPASS_EXTERNAL;
	dep.dstSubpass = 0;
	dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	// the same dependency in every variant: render passes with different dependencies
	// are not compatible, and the variants share pipelines and framebuffers
	dep.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
		VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

	VkRenderPassCreateInfo rpci = {};
	rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
	rpci.attachmentCount = msaa ? 3 : 2;
	rpci.pAttachments = att;
	rpci.subpassCount = 1;
	rpci.pSubpasses = &sub;
	rpci.dependencyCount = 1;
	rpci.pDependencies = &dep;
	VkRenderPass rp;
	VKCHECK(vkCreateRenderPass(vkGlobals.device, &rpci, nil, &rp));
	return rp;
}

static void
createRenderPass(void)
{
	vkGlobals.renderPass = makeRenderPass(false, false, false);
	rpClearStore = makeRenderPass(false, false, true);
	rpLoad = makeRenderPass(false, true, true);
	rpTarget = makeRenderPass(true, true, true);
	vkGlobals.targetPass = rpTarget;
	vkGlobals.samples = msaaSamples;
	if(sceneMode)
		rpOutput = makeOutputPass();
}

static void
destroyRenderPasses(void)
{
	vkDestroyRenderPass(vkGlobals.device, vkGlobals.renderPass, nil);
	vkDestroyRenderPass(vkGlobals.device, rpClearStore, nil);
	vkDestroyRenderPass(vkGlobals.device, rpLoad, nil);
	vkDestroyRenderPass(vkGlobals.device, rpTarget, nil);
	if(rpOutput) vkDestroyRenderPass(vkGlobals.device, rpOutput, nil);
	rpOutput = VK_NULL_HANDLE;
}

// what follows from ps2Wanted
static void
chooseSceneMode(void)
{
	ps2Changed = false;
	sceneMode = !!ps2Wanted.enabled;
	int32 max = vkGlobals.props.limits.maxImageDimension2D;
	sceneNative = ps2Wanted.width == 0 || ps2Wanted.height == 0;
	sceneW = std::min(max, std::max(64, ps2Wanted.width));
	sceneH = std::min(max, std::max(64, ps2Wanted.height));
	sceneGs = sceneMode && !sceneNoGs;
	sceneFlicker = !!ps2Wanted.flicker;
	scene16Bit = !!ps2Wanted.dither16;
	sceneNearest = !!ps2Wanted.nearest;

	// multisampling: the largest supported count not above what was asked for
	{
		VkSampleCountFlags ok = vkGlobals.props.limits.framebufferColorSampleCounts &
			vkGlobals.props.limits.framebufferDepthSampleCounts;
		msaaSamples = VK_SAMPLE_COUNT_1_BIT;
		for(uint32 c = 2; c <= 16 && c <= wantSamples && !sceneMode; c *= 2)
			if(ok & c)
				msaaSamples = (VkSampleCountFlagBits)c;
	}

	createRenderPass();
	if(sceneMode)
		fprintf(stderr, "librw vulkan: PS2 mode, scene %s\n", sceneNative ? "at window size" :
			(std::to_string(sceneW) + "x" + std::to_string(sceneH)).c_str());
}

void
setPS2Options(const PS2Options *opt)
{
	const PS2Options &w = ps2Wanted;
	if(opt->enabled == w.enabled && opt->width == w.width && opt->height == w.height &&
	   opt->flicker == w.flicker && opt->dither16 == w.dither16 &&
	   opt->nearest == w.nearest && opt->aspect == w.aspect)
		return;
	ps2Wanted = *opt;
	ps2Changed = true;
}

void
setPS2Menu(bool32 menu)
{
	ps2Menu = !!menu;
}

void
getPS2Options(PS2Options *opt)
{
	*opt = ps2Wanted;
}

static void createOutput(void);
static void destroyOutput(void);

// Between two frames: rebuild all that depends on the mode
static void
changeSceneMode(void)
{
	VKCHECK(vkDeviceWaitIdle(vkGlobals.device));
	destroyOutput();
	vkDestroyPipelines();
	destroyRenderPasses();
	chooseSceneMode();
	vkReloadShaders();
	createOutput();
	// everything is drawn only once this has worked, acquireImage tries again
	recreateSwapchain();
	vkPrewarmAllPipelines();
}

void vkResetDrawState(void);	// vkdraw.cpp
void vkSetViewportRect(int x, int y, int w, int h);	// vkdraw.cpp

bool vkRenderingToTarget(void) { return passTarget != nil; }
bool vkPs2Mode(void) { return sceneMode; }
bool vkGsMode(void) { return sceneGs; }

bool32
ps2FrameSize(int32 *width, int32 *height)
{
	*width = scene->extent.width;
	*height = scene->extent.height;
	return sceneGs;
}

static bool
acquireImage(void)
{
	Frame *f = &frames[curFrame];
	// Wayland can keep presenting an old-sized buffer without OUT_OF_DATE.
	int w = 0, h = 0;
	SDL_Vulkan_GetDrawableSize(win.window, &w, &h);
	if(w <= 0 || h <= 0)
		return false;
	if(swapchainBroken || haveVsync != wantVsync || w != lastDrawableW || h != lastDrawableH)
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
	swapAcquired = true;
	return true;
}

/*
 * Render targets
 */

static VkRasterData*
createDepthTarget(int32 width, int32 height)
{
	VkRasterData *vr = rwNewT(VkRasterData, 1, MEMDUR_EVENT | ID_DRIVER);
	memset(vr, 0, sizeof(*vr));
	vr->width = width;
	vr->height = height;
	vr->numLevels = 1;
	vr->isDepth = true;
	vr->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	VkImageCreateInfo ici = {};
	ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = depthFormat;
	ici.extent = { (uint32)width, (uint32)height, 1 };
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &vr->image, &vr->alloc, nil));
	VkImageViewCreateInfo vci = {};
	vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	vci.image = vr->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = depthFormat;
	vci.subresourceRange = { depthAspect(), 0, 1, 0, 1 };
	VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &vr->view));
	return vr;
}

VkRasterData*
vkCreateDepthRaster(int32 width, int32 height)
{
	return createDepthTarget(width, height);
}

void
vkForgetTarget(VkRasterData *vr)
{
	if(passActive && (passTarget == vr || passDepth == vr))
		endPass(false);
	if(wantTarget == vr || wantDepth == vr){
		wantTarget = nil;
		wantDepth = nil;
	}
	if(vr->fb) vkDeferDestroyFramebuffer(vr->fb);
	if(vr->rtView) vkDeferDestroyView(vr->rtView);
	vr->fb = VK_NULL_HANDLE;
	vr->rtView = VK_NULL_HANDLE;
	if(vr->ownDepth){
		VkRasterData *d = vr->ownDepth;
		vkDeferDestroyImage(d->image, d->view, d->alloc);
		rwFree(d);
		vr->ownDepth = nil;
	}
}

static void
beginTarget(VkCommandBuffer cmd, VkRasterData *vr, VkRasterData *depth, VkRenderPassBeginInfo *rbi)
{
	if(depth == nil){
		if(vr->ownDepth == nil)
			vr->ownDepth = createDepthTarget(vr->width, vr->height);
		depth = vr->ownDepth;
	}
	if(vr->rtView == VK_NULL_HANDLE){
		// attachments need an identity swizzle
		VkImageViewCreateInfo vci = {};
		vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		vci.image = vr->image;
		vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
		vci.format = VK_FORMAT_R8G8B8A8_UNORM;
		vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &vr->rtView));
	}
	if(vr->fb == VK_NULL_HANDLE || vr->fbDepth != depth->view){
		if(vr->fb) vkDeferDestroyFramebuffer(vr->fb);
		VkImageView atts[2] = { vr->rtView, depth->view };
		VkFramebufferCreateInfo fci = {};
		fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
		fci.renderPass = rpTarget;
		fci.attachmentCount = 2;
		fci.pAttachments = atts;
		fci.width = vr->width;
		fci.height = vr->height;
		fci.layers = 1;
		VKCHECK(vkCreateFramebuffer(vkGlobals.device, &fci, nil, &vr->fb));
		vr->fbDepth = depth->view;
	}

	VkImageMemoryBarrier b[2] = {};
	uint32 nb = 0;
	b[nb].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b[nb].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
	b[nb].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	// a pending image is made SHADER_READ by the upload cmd, which runs before this one
	b[nb].oldLayout = vr->pending ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : vr->layout;
	b[nb].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	b[nb].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b[nb].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b[nb].image = vr->image;
	b[nb].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32)vr->numLevels, 0, 1 };
	nb++;
	if(depth->layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL){
		b[nb] = b[0];
		b[nb].srcAccessMask = 0;
		b[nb].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		b[nb].oldLayout = depth->layout;
		b[nb].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
		b[nb].image = depth->image;
		b[nb].subresourceRange = { depthAspect(), 0, 1, 0, 1 };
		nb++;
		depth->layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	}
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
		VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
		0, 0, nil, 0, nil, nb, b);
	if(!vr->pending)
		vr->layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

	rbi->renderPass = rpTarget;
	rbi->framebuffer = vr->fb;
	rbi->renderArea.extent = { (uint32)vr->width, (uint32)vr->height };
	rbi->clearValueCount = 0;
	passDepth = depth == vr->ownDepth ? nil : depth;
}

static void
finishTarget(VkCommandBuffer cmd, VkRasterData *vr)
{
	VkImageMemoryBarrier b = {};
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
	b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = vr->image;
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32)vr->numLevels, 0, 1 };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 0, nil, 0, nil, 1, &b);
	if(!vr->pending)
		vr->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

// Make sure a render pass for the current target is open.
bool
vkBeginRendering(void)
{
	if(passActive && passTarget == wantTarget && passDepth == wantDepth)
		return true;
	beginFrameSlot();
	if(wantTarget == nil && !swapAcquired)
		if(!acquireImage())
			return false;
	ensureCmd();
	endPass(false);
	VkCommandBuffer cmd = frames[curFrame].cmd;

	VkClearValue clear[3];
	clear[0].color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
	clear[1].depthStencil = { 1.0f, 0 };
	clear[2].color = clear[0].color;
	VkRenderPassBeginInfo rbi = {};
	rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	if(wantTarget == nil){
		rbi.renderPass = swapPassBegun ? rpLoad : breakLastFrame ? rpClearStore : vkGlobals.renderPass;
		rbi.framebuffer = sceneMode ? scene->fb : framebuffers[curImage];
		rbi.renderArea.extent = scene->extent;
		rbi.clearValueCount = msaaView ? 3 : 2;
		rbi.pClearValues = clear;
		swapPassBegun = true;
		passDepth = nil;
	}else
		beginTarget(cmd, wantTarget, wantDepth, &rbi);
	vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	passActive = true;
	passTarget = wantTarget;
	vkResetDrawState();
	if(passTarget == nil && haveSwapRect)
		vkSetViewportRect(swapRect.x, swapRect.y, swapRect.w, swapRect.h);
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
		r.w = scene->extent.width;
		r.h = scene->extent.height;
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
		if(sceneMode && fb->type == Raster::CAMERA && fb->width > 0 && fb->height > 0){
			// the game's coordinates are the window's
			int32 x1 = (r.x + r.w)*(int32)scene->extent.width/fb->width;
			int32 y1 = (r.y + r.h)*(int32)scene->extent.height/fb->height;
			r.x = r.x*(int32)scene->extent.width/fb->width;
			r.y = r.y*(int32)scene->extent.height/fb->height;
			r.w = x1 - r.x;
			r.h = y1 - r.y;
		}
	}
	return r;
}

// color and depth target of a camera, nil color for the swapchain
static void clearCameraPass(Camera *cam, RGBA *col, uint32 mode);

static void
cameraTarget(Camera *cam, VkRasterData **target, VkRasterData **depth)
{
	Raster *fbuf = cam->frameBuffer->parent;
	*target = nil;
	*depth = nil;
	if(fbuf->type == Raster::CAMERA)
		return;
	VkRasterData *vr = GETGL3RASTEREXT(fbuf)->vk;
	if(vr == nil || vr->isDepth || !vr->renderable){
		static bool warned;
		if(!warned){ fprintf(stderr, "librw vulkan: can't render to raster type %d\n", fbuf->type); warned = true; }
		return;
	}
	*target = vr;
	// the camera's z raster if it fits
	Raster *z = cam->zBuffer ? cam->zBuffer->parent : nil;
	if(z && z->type == Raster::ZBUFFER &&
	   z->width == fbuf->width && z->height == fbuf->height){
		Gl3Raster *zras = GETGL3RASTEREXT(z);
		if(zras->vk == nil)
			zras->vk = createDepthTarget(z->width, z->height);
		*depth = zras->vk;
	}
}

static void
beginUpdate(Camera *cam)
{
	beginUpdateMatrices(cam);
	cameraTarget(cam, &wantTarget, &wantDepth);
	if(!vkBeginRendering())
		return;
	Rect r = getFramebufferRect(cam->frameBuffer);
	vkSetViewportRect(r.x, r.y, r.w, r.h);
	if(wantTarget == nil){
		swapRect = r;
		haveSwapRect = true;
	}
}

static void
endUpdate(Camera *cam)
{
	// finish a texture so it can be sampled; later draws go to the swapchain
	if(wantTarget){
		if(passActive && passTarget == wantTarget)
			endPass(false);
		wantTarget = nil;
		wantDepth = nil;
	}
}

static void
clearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	// clears the camera's own framebuffer, which needn't be the one being rendered to
	// (cameras are often cleared before BeginUpdate)
	VkRasterData *prevTarget = wantTarget, *prevDepth = wantDepth;
	cameraTarget(cam, &wantTarget, &wantDepth);
	bool ok = vkBeginRendering();
	if(ok)
		clearCameraPass(cam, col, mode);
	wantTarget = prevTarget;
	wantDepth = prevDepth;
}

static void
clearCameraPass(Camera *cam, RGBA *col, uint32 mode)
{
	int32 maxW = passTarget ? passTarget->width : scene->extent.width;
	int32 maxH = passTarget ? passTarget->height : scene->extent.height;
	Rect r = getFramebufferRect(cam->frameBuffer);
	if(r.x < 0) { r.w += r.x; r.x = 0; }
	if(r.y < 0) { r.h += r.y; r.y = 0; }
	if(r.x + r.w > maxW) r.w = maxW - r.x;
	if(r.y + r.h > maxH) r.h = maxH - r.y;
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
	if((mode & Camera::CLEARSTENCIL) && (depthAspect() & VK_IMAGE_ASPECT_STENCIL_BIT))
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

// debugging: RW_VK_DUMP=n,m,... writes the framebuffer of those frames to vkdump-n.ppm
const char *vkDumpNextFrame;	// or this file, set by a test

static void
debugDump(void)
{
	static const char *spec = getenv("RW_VK_DUMP");
	static int32 frame;
	frame++;
	if(spec == nil && vkDumpNextFrame == nil)
		return;
	char num[16];
	snprintf(num, sizeof(num), "%d", frame);
	const char *p = spec;
	bool want = false;
	while(p && *p){
		if(strncmp(p, num, strlen(num)) == 0 && (p[strlen(num)] == ',' || p[strlen(num)] == '\0'))
			want = true;
		p = strchr(p, ',');
		if(p) p++;
	}
	if(!want && vkDumpNextFrame == nil)
		return;
	// in PS2 mode the output pass is done: this is what gets presented
	int32 w = swapExtent.width, h = swapExtent.height;
	uint8 *rgb = (uint8*)malloc(w*h*3);
	vkReadFramebuffer(rgb, w, h);
	char name[64];
	snprintf(name, sizeof(name), "vkdump-%d.ppm", frame);
	if(vkDumpNextFrame)
		snprintf(name, sizeof(name), "%s", vkDumpNextFrame);
	vkDumpNextFrame = nil;
	FILE *f = fopen(name, "wb");
	if(f){
		fprintf(f, "P6\n%d %d\n255\n", w, h);
		for(int32 y = h-1; y >= 0; y--)	// readback is bottom-up
			fwrite(rgb + y*w*3, 1, w*3, f);
		fclose(f);
	}
	free(rgb);
}

// PS2 mode: record the final pass, which draws the scene image to the swapchain image
// makes what was drawn to the scene readable for its outputPipe
static void
beginSceneRead(VkCommandBuffer cmd)
{
	if(scene->outputSet == VK_NULL_HANDLE){
		VkDescriptorSetAllocateInfo dai = {};
		dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		dai.descriptorPool = vkGlobals.descPool;
		dai.descriptorSetCount = 1;
		dai.pSetLayouts = &vkGlobals.texSetLayout;
		VKCHECK(vkAllocateDescriptorSets(vkGlobals.device, &dai, &scene->outputSet));
		scene->outputSetDirty = true;
	}
	if(scene->outputSetDirty){
		// only after the swapchain was (re)created, when the device was idle
		VkDescriptorImageInfo ii = { outputSampler, scene->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		VkWriteDescriptorSet w = {};
		w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w.dstSet = scene->outputSet;
		w.descriptorCount = 1;
		w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		w.pImageInfo = &ii;
		vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
		scene->outputSetDirty = false;
	}

	VkImageMemoryBarrier b = {};
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.oldLayout = mainLayout();
	b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = scene->image;
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nil, 0, nil, 1, &b);
}

static void
recordOutput(void)
{
	if(!sceneMode || outputDone || !swapAcquired || !swapPassBegun)
		return;
	ensureCmd();
	endPass(true);
	VkCommandBuffer cmd = frames[curFrame].cmd;

	beginSceneRead(cmd);

	VkRenderPassBeginInfo rbi = {};
	rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	VkClearValue black = {};
	rbi.clearValueCount = 1;
	rbi.pClearValues = &black;
	rbi.renderPass = rpOutput;
	rbi.framebuffer = framebuffers[curImage];
	rbi.renderArea.extent = swapExtent;
	vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
	VkRect2D sc = pictureRect();
	VkViewport vp = { (float)sc.offset.x, (float)sc.offset.y, (float)sc.extent.width, (float)sc.extent.height, 0.0f, 1.0f };
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &sc);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scene->outputPipe);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, outputLayout, 0, 1, &scene->outputSet, 0, nil);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	vkCmdEndRenderPass(cmd);
	outputDone = true;
}

// The picture goes to the second scene the way it would go to the window, what is drawn
// after this isn't touched by the video output.
void
beginPS2Overlay(void)
{
	if(!sceneMode || scene != &scenes[0] || !swapAcquired || !swapPassBegun || outputDone || wantTarget)
		return;
	if(!sceneFlicker && !scene16Bit && scenes[0].extent.width == scenes[1].extent.width &&
	   scenes[0].extent.height == scenes[1].extent.height)
		return;
	ensureCmd();
	endPass(true);
	VkCommandBuffer cmd = frames[curFrame].cmd;
	beginSceneRead(cmd);

	Scene *from = scene;
	scene = &scenes[1];
	swapPassBegun = false;
	bool hadRect = haveSwapRect;
	haveSwapRect = false;
	vkBeginRendering();
	VkRect2D sc = { { 0, 0 }, scene->extent };
	VkViewport vp = { 0.0f, 0.0f, (float)sc.extent.width, (float)sc.extent.height, 0.0f, 1.0f };
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &sc);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, overlayPipe);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, outputLayout, 0, 1, &from->outputSet, 0, nil);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	vkResetDrawState();
	// the camera's viewport in the new size
	haveSwapRect = hadRect;
	Camera *cam = (Camera*)engine->currentCamera;
	if(cam){
		swapRect = getFramebufferRect(cam->frameBuffer);
		haveSwapRect = true;
	}
	if(haveSwapRect)
		vkSetViewportRect(swapRect.x, swapRect.y, swapRect.w, swapRect.h);
}

static void
showRaster(Raster *raster, uint32 flags)
{
	wantVsync = !!(flags & Raster::FLIPWAITVSYNCH);
	if(!frameActive)
		return;
	recordOutput();
	debugDump();
	submitFrame(true);
	vkPipelineStateTick();
	vkAstcTick();
}

// Swapchain image as transfer source, outside of a render pass. Returns false if there's nothing.
static VkImage
readImage(void)
{
	return sceneMode && !outputDone ? scene->image : swapImages[curImage];
}

static VkImageLayout
readLayout(void)
{
	return outputDone ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : mainLayout();
}

static bool
beginSwapRead(VkCommandBuffer *pcmd)
{
	if(!swapAcquired){
		// nothing drawn this frame: start the pass so there is an image
		if(wantTarget || !vkBeginRendering())
			return false;
	}
	ensureCmd();
	endPass(false);
	VkCommandBuffer cmd = frames[curFrame].cmd;
	VkImageMemoryBarrier b = {};
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b.oldLayout = readLayout();
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = readImage();
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &b);
	*pcmd = cmd;
	return true;
}

static void
endSwapRead(VkCommandBuffer cmd)
{
	VkImageMemoryBarrier b = {};
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b.newLayout = readLayout();
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = readImage();
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
		VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nil, 0, nil, 1, &b);
}

// Copy the framebuffer into the current context raster, like glCopyTexSubImage2D in gl3:
// texture rows are bottom-up (GL convention), the swapchain image is top-down, so the blit flips.
static bool32
rasterRenderFast(Raster *raster, int32 x, int32 y)
{
	Raster *src = raster;
	Raster *dst = Raster::getCurrentContext();
	static bool noCopy = getenv("RW_VK_NOCOPY") != nil;	// debugging: measure what copies cost
	if(noCopy || !canCopyFb || dst == nil || src->parent->type != Raster::CAMERA)
		return 0;
	switch(dst->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
	case Raster::CAMERATEXTURE:
		break;
	default:
		return 0;
	}
	VkRasterData *vr = GETGL3RASTEREXT(dst)->vk;
	if(vr == nil || vr->isDepth || vr->format != VK_FORMAT_R8G8B8A8_UNORM)
		return 0;

	int32 srcW = src->width, srcH = src->height;
	// PS2 mode: the game's coordinates are the window's, the copy scales
	bool scale = scene->extent.width != swapExtent.width || scene->extent.height != swapExtent.height;
	if(!scale && srcW > (int32)swapExtent.width) srcW = swapExtent.width;
	if(!scale && srcH > (int32)swapExtent.height) srcH = swapExtent.height;
	int32 dstW = vr->width, dstH = vr->height;
	// texture row t holds framebuffer row (from the bottom) t-base
	int32 base = dstH - srcH - y;
	int32 t0 = base < 0 ? 0 : base;
	int32 t1 = base+srcH > dstH ? dstH : base+srcH;
	int32 c0 = x < 0 ? 0 : x;
	int32 c1 = x+srcW > dstW ? dstW : x+srcW;
	if(t1 <= t0 || c1 <= c0)
		return 1;

	VkCommandBuffer cmd;
	if(!beginSwapRead(&cmd))
		return 0;

	VkImageMemoryBarrier b = {};
	b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	// a pending image is made SHADER_READ by the upload cmd, which runs before this one
	b.oldLayout = vr->pending ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : vr->layout;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = vr->image;
	b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32)vr->numLevels, 0, 1 };
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 1, &b);

	VkImageBlit blit = {};
	blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	blit.srcOffsets[0] = { c0-x, srcH-(t1-base), 0 };
	blit.srcOffsets[1] = { c1-x, srcH-(t0-base), 1 };
	if(scale)
		for(int i = 0; i < 2; i++){
			blit.srcOffsets[i].x = blit.srcOffsets[i].x*(int32)scene->extent.width/srcW;
			blit.srcOffsets[i].y = blit.srcOffsets[i].y*(int32)scene->extent.height/srcH;
		}
	blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	blit.dstOffsets[0] = { c0, t1, 0 };
	blit.dstOffsets[1] = { c1, t0, 1 };
	vkCmdBlitImage(cmd, readImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		vr->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);

	b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nil, 0, nil, 1, &b);
	if(!vr->pending)
		vr->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	endSwapRead(cmd);
	// the next draw resumes the swapchain pass
	return 1;
}

// Read the framebuffer as RGB, rows bottom-up like glReadPixels. Waits for the GPU.
void
vkReadFramebuffer(uint8 *rgb, int32 width, int32 height)
{
	memset(rgb, 0, width*height*3);
	bool offscreen = sceneMode && !outputDone;
	if(!(canReadFb || offscreen) || !frameActive)
		return;
	VkExtent2D ext = offscreen ? scene->extent : swapExtent;
	if(width > (int32)ext.width) width = ext.width;
	if(height > (int32)ext.height) height = ext.height;
	VkCommandBuffer cmd;
	if(!beginSwapRead(&cmd))
		return;
	VkBufferCreateInfo bci = {};
	bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bci.size = width*height*4;
	bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VkBuffer buf;
	VmaAllocation alloc;
	VmaAllocationInfo ai;
	VKCHECK(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci, &buf, &alloc, &ai));
	VkBufferImageCopy c = {};
	c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	c.imageExtent = { (uint32)width, (uint32)height, 1 };
	vkCmdCopyImageToBuffer(cmd, readImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &c);
	endSwapRead(cmd);
	vkFlushUploadsAndWait();
	vmaInvalidateAllocation(vkGlobals.allocator, alloc, 0, VK_WHOLE_SIZE);
	bool bgr = swapFormat == VK_FORMAT_B8G8R8A8_UNORM || swapFormat == VK_FORMAT_B8G8R8A8_SRGB;
	uint8 *src = (uint8*)ai.pMappedData;
	for(int32 y = 0; y < height; y++){
		uint8 *s = src + (height-1-y)*width*4;
		uint8 *d = rgb + y*width*3;
		for(int32 x = 0; x < width; x++){
			d[0] = s[bgr ? 2 : 0];
			d[1] = s[1];
			d[2] = s[bgr ? 0 : 2];
			s += 4;
			d += 3;
		}
	}
	vmaDestroyBuffer(vkGlobals.allocator, buf, alloc);
}

int32 vkGetFramebufferWidth(void) { return scene->extent.width; }
int32 vkGetFramebufferHeight(void) { return scene->extent.height; }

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
	VkPhysicalDeviceFeatures avail, feats = {};
	vkGetPhysicalDeviceFeatures(vkGlobals.physDevice, &avail);
	feats.samplerAnisotropy = avail.samplerAnisotropy;
	feats.textureCompressionBC = avail.textureCompressionBC && getenv("RW_VK_NO_BC") == nil;
	feats.textureCompressionASTC_LDR = avail.textureCompressionASTC_LDR;
	vkGlobals.features = feats;
	gl3Caps.dxtSupported = !!feats.textureCompressionBC;
	gl3Caps.astcSupported = !!feats.textureCompressionASTC_LDR;
	gl3Caps.maxAnisotropy = feats.samplerAnisotropy ? vkGlobals.props.limits.maxSamplerAnisotropy : 1.0f;
	VkDeviceCreateInfo dci = {};
	dci.pEnabledFeatures = &feats;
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

	{
		// only the first time, the options may have been changed when the engine restarts
		static bool envDone;
		const char *e = envDone ? nil : getenv("RW_VK_PS2");
		if(e) ps2Wanted.enabled = atoi(e) != 0;
		e = envDone ? nil : getenv("RW_VK_PS2_RES");
		unsigned w, h;
		if(e && strcmp(e, "native") == 0)
			ps2Wanted.width = ps2Wanted.height = 0;
		else if(e && sscanf(e, "%ux%u", &w, &h) == 2){
			ps2Wanted.width = w;
			ps2Wanted.height = h;
		}
		e = envDone ? nil : getenv("RW_VK_PS2_FLICKER");
		if(e) ps2Wanted.flicker = atoi(e) != 0;
		e = envDone ? nil : getenv("RW_VK_PS2_FILTER");
		if(e) ps2Wanted.nearest = strcmp(e, "nearest") == 0;
		e = envDone ? nil : getenv("RW_VK_PS2_16BIT");
		if(e) ps2Wanted.dither16 = atoi(e) != 0;
		envDone = true;
		e = getenv("RW_VK_PS2_GS");
		sceneNoGs = e && atoi(e) == 0;
	}
	chooseSceneMode();

	// frames
	for(int i = 0; i < VK_NUM_FRAMES; i++){
		Frame *f = &frames[i];
		VkCommandPoolCreateInfo pci = {};
		pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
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
	VkDescriptorSetLayoutBinding ub[UB_NUM_BINDINGS];
	for(int i = 0; i < UB_NUM_BINDINGS; i++){
		ub[i] = {};
		ub[i].binding = i;
		ub[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		ub[i].descriptorCount = 1;
		ub[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	VkDescriptorSetLayoutCreateInfo lci = {};
	lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	lci.bindingCount = UB_NUM_BINDINGS;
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
	ps[0].descriptorCount = 64*UB_NUM_BINDINGS;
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
	std::vector<uint8> cacheData;
	vkLoadPipelineCacheData(&cacheData);
	pcci.initialDataSize = cacheData.size();
	pcci.pInitialData = cacheData.empty() ? nil : cacheData.data();
	if(vkCreatePipelineCache(vkGlobals.device, &pcci, nil, &vkGlobals.pipeCache) != VK_SUCCESS){
		pcci.initialDataSize = 0;
		pcci.pInitialData = nil;
		VKCHECK(vkCreatePipelineCache(vkGlobals.device, &pcci, nil, &vkGlobals.pipeCache));
	}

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

VkShaderModule vkOutputModule(bool vertex);	// vkdraw.cpp

static void
createOutput(void)
{
	if(!sceneMode)
		return;
	VkSamplerCreateInfo smp = {};
	smp.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	smp.magFilter = smp.minFilter = sceneNearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
	smp.addressModeU = smp.addressModeV = smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	VKCHECK(vkCreateSampler(vkGlobals.device, &smp, nil, &outputSampler));
	VkPipelineLayoutCreateInfo plci = {};
	plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	plci.setLayoutCount = 1;
	plci.pSetLayouts = &vkGlobals.texSetLayout;
	VKCHECK(vkCreatePipelineLayout(vkGlobals.device, &plci, nil, &outputLayout));

	VkPipelineShaderStageCreateInfo st[2] = {};
	for(int i = 0; i < 2; i++){
		st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		st[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
		st[i].module = vkOutputModule(i == 0);
		st[i].pName = "main";
	}
	VkBool32 consts[2][3] = { { sceneFlicker, scene16Bit, sceneNearest }, { 0, 0, 0 } };	// output.frag
	VkSpecializationMapEntry ents[3] = { { 0, 0, 4 }, { 1, 4, 4 }, { 2, 8, 4 } };
	VkSpecializationInfo spec = { 3, ents, sizeof(consts[0]), consts[0] };
	st[1].pSpecializationInfo = &spec;
	VkPipelineVertexInputStateCreateInfo vi = {};
	vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	VkPipelineInputAssemblyStateCreateInfo ia = {};
	ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkPipelineViewportStateCreateInfo vp = {};
	vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	vp.viewportCount = vp.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rs = {};
	rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rs.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo ms = {};
	ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineColorBlendAttachmentState cba = {};
	cba.colorWriteMask = 0xF;
	VkPipelineColorBlendStateCreateInfo cb = {};
	cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	cb.attachmentCount = 1;
	cb.pAttachments = &cba;
	VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo dy = {};
	dy.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dy.dynamicStateCount = 2;
	dy.pDynamicStates = dyn;
	VkGraphicsPipelineCreateInfo pci = {};
	pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pci.stageCount = 2;
	pci.pStages = st;
	pci.pVertexInputState = &vi;
	pci.pInputAssemblyState = &ia;
	pci.pViewportState = &vp;
	pci.pRasterizationState = &rs;
	pci.pMultisampleState = &ms;
	pci.pColorBlendState = &cb;
	pci.pDynamicState = &dy;
	pci.layout = outputLayout;
	pci.renderPass = rpOutput;
	for(int i = 0; i < 2; i++){
		spec.pData = consts[i];
		VKCHECK(vkCreateGraphicsPipelines(vkGlobals.device, vkGlobals.pipeCache, 1, &pci, nil, &scenes[i].outputPipe));
	}
	VkPipelineDepthStencilStateCreateInfo ds = {};
	ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	pci.pDepthStencilState = &ds;
	pci.renderPass = vkGlobals.renderPass;
	spec.pData = consts[0];
	VKCHECK(vkCreateGraphicsPipelines(vkGlobals.device, vkGlobals.pipeCache, 1, &pci, nil, &overlayPipe));
	for(int i = 0; i < 2; i++)
		vkDestroyShaderModule(vkGlobals.device, st[i].module, nil);
}

static void
destroyOutput(void)
{
	if(!sceneMode)
		return;
	for(Scene &sc : scenes)
		vkDestroyPipeline(vkGlobals.device, sc.outputPipe, nil);
	vkDestroyPipeline(vkGlobals.device, overlayPipe, nil);
	vkDestroyPipelineLayout(vkGlobals.device, outputLayout, nil);
	vkDestroySampler(vkGlobals.device, outputSampler, nil);
	for(Scene &sc : scenes){
		if(sc.outputSet != VK_NULL_HANDLE)
			vkFreeDescriptorSets(vkGlobals.device, vkGlobals.descPool, 1, &sc.outputSet);
		sc.outputSet = VK_NULL_HANDLE;
	}
}

void vkCreateWhiteTexture(void);	// vkraster.cpp
void vkDestroyWhiteTexture(void);
void vkDestroySamplers(void);

static int
initVulkan(void)
{
	createLayoutsAndPools();
	vkCreateShaders();
	createOutput();
	vkCreateWhiteTexture();
	openIm2D();
	openIm3D();
	vkPrewarmPipelines(nil);
	vkAstcInit();
	return 1;
}

static int
termVulkan(void)
{
	if(frameActive)
		submitFrame(false);
	VKCHECK(vkDeviceWaitIdle(vkGlobals.device));
	vkSavePipelineState();
	vkAstcShutdown();
	for(int i = 0; i < VK_NUM_FRAMES; i++)
		freeGarbage(&frames[i]);
	closeIm3D();
	closeIm2D();
	vkDestroyWhiteTexture();
	for(int i = 0; i < VK_NUM_FRAMES; i++)
		freeGarbage(&frames[i]);
	destroyOutput();
	vkDestroyPipelines();
	vkDestroyShaders();
	vkDestroySamplers();
	vkShutdownShaderCompiler();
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
	destroyRenderPasses();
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
		// before the device exists we can't know, GL drivers commonly do 8
		if(vkGlobals.device == VK_NULL_HANDLE)
			return 8;
		{
			VkSampleCountFlags ok = vkGlobals.props.limits.framebufferColorSampleCounts &
				vkGlobals.props.limits.framebufferDepthSampleCounts;
			int32 m = 1;
			for(int32 c = 2; c <= 16; c *= 2)
				if(ok & c) m = c;
			return m;
		}
	case DEVICEGETMULTISAMPLINGLEVELS:
		return vkGlobals.device ? (int32)msaaSamples : (int32)(wantSamples ? wantSamples : 1);
	case DEVICESETMULTISAMPLINGLEVELS:
		// takes effect when the device is started
		wantSamples = n < 1 ? 1 : n;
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
