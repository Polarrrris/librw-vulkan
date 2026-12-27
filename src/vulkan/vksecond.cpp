// A second screen (RW_VK_SECOND_SCREEN=1), for handhelds with two panels: the game draws into a camera texture and hands
// it over, the frame's submission copies it to a swapchain of its own. It belongs to a second window, on the first display
// that the game's window isn't on. RW_VK_SECOND_SCREEN=headless: a headless surface instead, for drivers that know no
// display, where a layer shows both pictures.
// Never waits: while the screen is still busy with the last pictures, a new one isn't taken.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#ifdef RW_VULKAN

#include <SDL.h>
#include <SDL_vulkan.h>

#include "rwvkimpl.h"

#define PLUGIN_ID 0

namespace rw {
namespace gl3 {

static struct {
	bool tried;
	SDL_Window *window;
	VkSurfaceKHR surface;
	VkSwapchainKHR chain;
	VkExtent2D extent;
	std::vector<VkImage> images;
	std::vector<VkSemaphore> ready;		// copied to, one per image
	VkSemaphore acquired[VK_NUM_FRAMES];
	Raster *wanted;		// for the frame that is recorded now
	uint32 image;
} second;

static bool
secondHeadless(void)
{
	const char *e = getenv("RW_VK_SECOND_SCREEN");
	return e && strcmp(e, "headless") == 0;
}

static bool
secondWanted(void)
{
	const char *e = getenv("RW_VK_SECOND_SCREEN");
	return e && (atoi(e) || secondHeadless());
}

// The instance needs this extension for a headless one. nil: not wanted, or not there
const char*
vkSecondExtension(void)
{
	if(!secondHeadless())
		return nil;
	uint32 n = 0;
	vkEnumerateInstanceExtensionProperties(nil, &n, nil);
	std::vector<VkExtensionProperties> props(n);
	vkEnumerateInstanceExtensionProperties(nil, &n, props.data());
	for(VkExtensionProperties &p : props)
		if(strcmp(p.extensionName, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME) == 0)
			return VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME;
	return nil;
}

static void
destroyChain(void)
{
	for(VkSemaphore s : second.ready) vkDestroySemaphore(vkGlobals.device, s, nil);
	second.ready.clear();
	for(VkSemaphore &s : second.acquired){
		if(s) vkDestroySemaphore(vkGlobals.device, s, nil);
		s = VK_NULL_HANDLE;
	}
	if(second.chain) vkDestroySwapchainKHR(vkGlobals.device, second.chain, nil);
	second.chain = VK_NULL_HANDLE;
	second.images.clear();
}

static bool
makeHeadlessSurface(void)
{
	PFN_vkCreateHeadlessSurfaceEXT create = !vkSecondExtension() ? nil : (PFN_vkCreateHeadlessSurfaceEXT)
		vkGetInstanceProcAddr(vkGlobals.instance, "vkCreateHeadlessSurfaceEXT");
	if(create == nil)
		return false;
	VkHeadlessSurfaceCreateInfoEXT hi = {};
	hi.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
	return create(vkGlobals.instance, &hi, nil, &second.surface) == VK_SUCCESS;
}

static bool
makeWindowSurface(void)
{
	SDL_Window *game = vkGameWindow();
	int display = SDL_GetWindowDisplayIndex(game) == 0 ? 1 : 0;
	SDL_Rect r;
	if(SDL_GetNumVideoDisplays() < 2 || SDL_GetDisplayBounds(display, &r) != 0)
		return false;
	// the game stays there when the other window is touched, and touches are no mouse
	SDL_SetHint(SDL_HINT_VIDEO_MINIMIZE_ON_FOCUS_LOSS, "0");
	SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
	second.window = SDL_CreateWindow(SDL_GetWindowTitle(game), r.x, r.y, r.w, r.h,
		SDL_WINDOW_VULKAN | SDL_WINDOW_BORDERLESS | SDL_WINDOW_FULLSCREEN_DESKTOP | SDL_WINDOW_SKIP_TASKBAR);
	if(second.window == nil)
		return false;
	SDL_RaiseWindow(game);
	return SDL_Vulkan_CreateSurface(second.window, vkGlobals.instance, &second.surface);
}

static bool
makeChain(void)
{
	if(!(secondHeadless() ? makeHeadlessSurface() : makeWindowSurface()))
		return false;
	VkBool32 can = VK_FALSE;
	VkSurfaceCapabilitiesKHR caps;
	if(vkGetPhysicalDeviceSurfaceSupportKHR(vkGlobals.physDevice, vkGlobals.queueFamily, second.surface, &can) != VK_SUCCESS || !can ||
	   vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vkGlobals.physDevice, second.surface, &caps) != VK_SUCCESS ||
	   !(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		return false;
	uint32 n = 0;
	vkGetPhysicalDeviceSurfaceFormatsKHR(vkGlobals.physDevice, second.surface, &n, nil);
	std::vector<VkSurfaceFormatKHR> formats(n);
	vkGetPhysicalDeviceSurfaceFormatsKHR(vkGlobals.physDevice, second.surface, &n, formats.data());
	VkSwapchainCreateInfoKHR sci = {};
	sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
	sci.surface = second.surface;
	for(VkSurfaceFormatKHR &f : formats)
		if(f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM){
			sci.imageFormat = f.format;
			sci.imageColorSpace = f.colorSpace;
			break;
		}
	if(sci.imageFormat == VK_FORMAT_UNDEFINED)
		return false;
	sci.minImageCount = caps.minImageCount + 1;
	if(caps.maxImageCount && sci.minImageCount > caps.maxImageCount) sci.minImageCount = caps.maxImageCount;
	// the size is the screen's; a surface without one takes any and is given the largest
	sci.imageExtent = caps.currentExtent.width == 0xFFFFFFFF ? caps.maxImageExtent : caps.currentExtent;
	if(caps.currentExtent.width == 0xFFFFFFFF && second.window){
		int w, h;
		SDL_Vulkan_GetDrawableSize(second.window, &w, &h);
		sci.imageExtent.width = w;
		sci.imageExtent.height = h;
	}
	if(sci.imageExtent.width == 0 || sci.imageExtent.height == 0 || sci.imageExtent.width > 4096 || sci.imageExtent.height > 4096)
		return false;
	sci.imageArrayLayers = 1;
	sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	sci.preTransform = caps.currentTransform;
	sci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ?
		VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
	sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
	sci.clipped = VK_TRUE;
	if(vkCreateSwapchainKHR(vkGlobals.device, &sci, nil, &second.chain) != VK_SUCCESS){
		second.chain = VK_NULL_HANDLE;
		return false;
	}
	second.extent = sci.imageExtent;
	vkGetSwapchainImagesKHR(vkGlobals.device, second.chain, &n, nil);
	second.images.resize(n);
	vkGetSwapchainImagesKHR(vkGlobals.device, second.chain, &n, second.images.data());
	VkSemaphoreCreateInfo si = {};
	si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
	second.ready.resize(n);
	for(VkSemaphore &s : second.ready) VKCHECK(vkCreateSemaphore(vkGlobals.device, &si, nil, &s));
	for(VkSemaphore &s : second.acquired) VKCHECK(vkCreateSemaphore(vkGlobals.device, &si, nil, &s));
	return true;
}

// The device is idle
void
vkCloseSecond(void)
{
	destroyChain();
	if(second.surface) vkDestroySurfaceKHR(vkGlobals.instance, second.surface, nil);
	second.surface = VK_NULL_HANDLE;
	if(second.window) SDL_DestroyWindow(second.window);
	second.window = nil;
	second.wanted = nil;
	second.tried = false;
}

bool32
secondScreenSize(int32 *width, int32 *height)
{
	if(!second.tried){
		second.tried = true;
		if(secondWanted() && !makeChain()){
			fprintf(stderr, "librw vulkan: no second screen\n");
			vkCloseSecond();
			second.tried = true;
		}
		if(second.chain)
			fprintf(stderr, "librw vulkan: second screen %ux%u\n", second.extent.width, second.extent.height);
	}
	if(second.chain == VK_NULL_HANDLE)
		return 0;
	*width = second.extent.width;
	*height = second.extent.height;
	return 1;
}

void
showSecondScreen(Raster *raster)
{
	second.wanted = raster;
}

void
vkForgetSecond(Raster *raster)
{
	if(second.wanted == raster) second.wanted = nil;
}

// Copies the picture at the end of the frame's commands, outside a render pass. False: nothing to show
bool
vkRecordSecond(VkCommandBuffer cmd, int32 slot, VkSemaphore *wait, VkSemaphore *signal)
{
	Raster *raster = second.wanted;
	second.wanted = nil;
	if(raster == nil || second.chain == VK_NULL_HANDLE)
		return false;
	VkRasterData *vr = GETGL3RASTEREXT(raster)->vk;
	if(vr == nil || vr->pending || vr->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		return false;
	VkResult r = vkAcquireNextImageKHR(vkGlobals.device, second.chain, 0, second.acquired[slot], VK_NULL_HANDLE, &second.image);
	if(r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR)
		return false;

	VkImageMemoryBarrier b[2] = {};
	for(int i = 0; i < 2; i++){
		b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		b[i].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	}
	b[0].image = vr->image;
	b[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
	b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b[1].image = second.images[second.image];
	b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nil, 0, nil, 2, b);

	VkImageBlit blit = {};
	blit.srcSubresource = blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
	blit.srcOffsets[1] = { (int32)vr->width, (int32)vr->height, 1 };
	blit.dstOffsets[1] = { (int32)second.extent.width, (int32)second.extent.height, 1 };
	bool same = (uint32)vr->width == second.extent.width && (uint32)vr->height == second.extent.height;
	vkCmdBlitImage(cmd, b[0].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b[1].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		1, &blit, same ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);

	b[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	b[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	b[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	b[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	b[1].dstAccessMask = 0;
	b[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
		VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nil, 0, nil, 2, b);
	*wait = second.acquired[slot];
	*signal = second.ready[second.image];
	return true;
}

// After the submission that has the copy
void
vkPresentSecond(void)
{
	VkPresentInfoKHR pi = {};
	pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
	pi.waitSemaphoreCount = 1;
	pi.pWaitSemaphores = &second.ready[second.image];
	pi.swapchainCount = 1;
	pi.pSwapchains = &second.chain;
	pi.pImageIndices = &second.image;
	VkResult r = vkQueuePresentKHR(vkGlobals.queue, &pi);
	if(r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR){
		static bool warned;
		if(!warned){ fprintf(stderr, "librw vulkan: second screen: %d\n", r); warned = true; }
	}
}

}
}

#endif
