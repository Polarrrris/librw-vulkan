// Memory, frames, submission and swapchain, for all renderers of this library.
#include "vkcore.h"
#include <algorithm>

namespace rwvk {

VkResult
Core::open(VkInstance instance, VkPhysicalDevice physical, VkDevice dev, VkQueue q,
	uint32_t family, uint32_t apiVersion, uint32_t numFrames, VkDeviceSize chunk)
{
	device = dev;
	queue = q;
	chunkSize = chunk;
	chunkMade = nullptr;
	frame = nullptr;
	freedBuffers = freedImages = 0;
	display.chain = VK_NULL_HANDLE;
	allocator = VK_NULL_HANDLE;
	frames.assign(numFrames, CoreFrame());

	VmaAllocatorCreateInfo aci = {};
	aci.vulkanApiVersion = apiVersion;
	aci.physicalDevice = physical;
	aci.device = device;
	aci.instance = instance;
	VkResult r = vmaCreateAllocator(&aci, &allocator);
	if(r != VK_SUCCESS)
		allocator = VK_NULL_HANDLE;
	for(CoreFrame &f : frames){
		if(r != VK_SUCCESS) break;
		VkCommandPoolCreateInfo pci = {};
		pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		pci.queueFamilyIndex = family;
		if((r = vkCreateCommandPool(device, &pci, nullptr, &f.pool)) != VK_SUCCESS){
			f.pool = VK_NULL_HANDLE;
			break;
		}
		VkCommandBufferAllocateInfo cai = {};
		cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		cai.commandPool = f.pool;
		cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		cai.commandBufferCount = 1;
		if((r = vkAllocateCommandBuffers(device, &cai, &f.cmd)) != VK_SUCCESS) break;
		if((r = vkAllocateCommandBuffers(device, &cai, &f.uploadCmd)) != VK_SUCCESS) break;
		VkFenceCreateInfo fci = {};
		fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
		if((r = vkCreateFence(device, &fci, nullptr, &f.fence)) != VK_SUCCESS){
			f.fence = VK_NULL_HANDLE;
			break;
		}
		VkSemaphoreCreateInfo sci = {};
		sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
		if((r = vkCreateSemaphore(device, &sci, nullptr, &f.acquireSem)) != VK_SUCCESS)
			f.acquireSem = VK_NULL_HANDLE;
	}
	if(r != VK_SUCCESS)
		close();
	return r;
}

void
Core::close(void)
{
	destroyDisplay();
	for(CoreFrame &f : frames){
		freeGarbage(&f);
		for(RingChunk &c : f.chunks)
			vmaDestroyBuffer(allocator, c.mem.buf, c.mem.alloc);
		if(f.staging.buf) vmaDestroyBuffer(allocator, f.staging.buf, f.staging.alloc);
		vkDestroyFence(device, f.fence, nullptr);
		vkDestroySemaphore(device, f.acquireSem, nullptr);
		vkDestroyCommandPool(device, f.pool, nullptr);
	}
	frames.clear();
	frame = nullptr;
	if(allocator) vmaDestroyAllocator(allocator);
	allocator = VK_NULL_HANDLE;
}

VkResult
Core::wait(CoreFrame *f)
{
	if(!f->submitted)
		return VK_SUCCESS;
	VkResult r = vkWaitForFences(device, 1, &f->fence, VK_TRUE, UINT64_MAX);
	if(r == VK_SUCCESS)
		r = vkResetFences(device, 1, &f->fence);
	if(r == VK_SUCCESS)
		f->submitted = false;
	return r;
}

VkResult
Core::begin(uint32_t n)
{
	CoreFrame *f = &frames[n];
	VkResult r = wait(f);
	if(r != VK_SUCCESS) return r;
	freeGarbage(f);
	r = vkResetCommandPool(device, f->pool, 0);
	if(r != VK_SUCCESS) return r;
	f->curChunk = 0;
	f->ringOffset = 0;
	f->stagingOffset = 0;
	frame = f;
	return VK_SUCCESS;
}

VkResult
Core::beginCmd(VkCommandBuffer cmd)
{
	VkCommandBufferBeginInfo bi = {};
	bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	return vkBeginCommandBuffer(cmd, &bi);
}

VkResult
Core::submit(const VkCommandBuffer *cmds, uint32_t numCmds, VkPipelineStageFlags acquired, VkSemaphore signal,
	VkSemaphore copyWait, VkSemaphore signal2)
{
	VkSubmitInfo si = {};
	si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	si.commandBufferCount = numCmds;
	si.pCommandBuffers = cmds;
	VkSemaphore waits[2], signals[2];
	VkPipelineStageFlags stages[2];
	if(acquired){
		waits[si.waitSemaphoreCount] = frame->acquireSem;
		stages[si.waitSemaphoreCount++] = acquired;
	}
	if(copyWait){
		waits[si.waitSemaphoreCount] = copyWait;
		stages[si.waitSemaphoreCount++] = VK_PIPELINE_STAGE_TRANSFER_BIT;
	}
	if(signal) signals[si.signalSemaphoreCount++] = signal;
	if(signal2) signals[si.signalSemaphoreCount++] = signal2;
	si.pWaitSemaphores = waits;
	si.pWaitDstStageMask = stages;
	si.pSignalSemaphores = signals;
	VkResult r = vkQueueSubmit(queue, 1, &si, frame->fence);
	if(r == VK_SUCCESS)
		frame->submitted = true;
	return r;
}

VkResult
Core::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool readback, CoreBuffer *out)
{
	VkBufferCreateInfo bci = {};
	bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bci.size = size;
	bci.usage = usage;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | (readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT :
		VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
	if(readback) aci.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
	VmaAllocationInfo ai;
	VkResult r = vmaCreateBuffer(allocator, &bci, &aci, &out->buf, &out->alloc, &ai);
	if(r != VK_SUCCESS) return r;
	if(ai.pMappedData == nullptr){
		vmaDestroyBuffer(allocator, out->buf, out->alloc);
		return VK_ERROR_MEMORY_MAP_FAILED;
	}
	out->mapped = (uint8_t*)ai.pMappedData;
	return VK_SUCCESS;
}

VkResult
Core::addChunk(VkDeviceSize size)
{
	RingChunk c = {};
	c.size = size;
	VkResult r = createBuffer(size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
		VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &c.mem);
	if(r != VK_SUCCESS) return r;
	if(chunkMade) chunkMade(&c);
	frame->chunks.push_back(c);
	return VK_SUCCESS;
}

VkResult
Core::slice(VkDeviceSize size, VkDeviceSize align, VkDeviceSize reserve, RingSlice *out)
{
	CoreFrame *f = frame;
	const VkDeviceSize need = std::max(size, reserve);
	VkDeviceSize off;
	for(;; f->curChunk++, f->ringOffset = 0){
		off = (f->ringOffset + align-1)/align*align;
		if(f->curChunk == f->chunks.size()){
			VkResult r = addChunk(std::max(need, chunkSize));
			if(r != VK_SUCCESS) return r;
			break;
		}
		const VkDeviceSize space = f->chunks[f->curChunk].size;
		if(off <= space && need <= space - off)
			break;
	}
	f->ringOffset = off + size;
	const RingChunk &c = f->chunks[f->curChunk];
	out->buf = c.mem.buf;
	out->offset = off;
	out->mapped = c.mem.mapped + off;
	return VK_SUCCESS;
}

VkResult
Core::stage(VkDeviceSize size, VkDeviceSize align, RingSlice *out)
{
	CoreFrame *f = frame;
	VkDeviceSize off = (f->stagingOffset + align-1)/align*align;
	CoreBuffer b = f->staging;
	const bool own = size > STAGING_SIZE/2;
	if(own || b.buf == VK_NULL_HANDLE || off + size > STAGING_SIZE){
		VkResult r = createBuffer(own ? size : (VkDeviceSize)STAGING_SIZE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false, &b);
		if(r != VK_SUCCESS) return r;
		Garbage g = {};
		g.staging = true;
		g.buf = own ? b.buf : f->staging.buf;
		g.alloc = own ? b.alloc : f->staging.alloc;
		if(g.buf) discard(g);
		if(!own) f->staging = b;
		off = 0;
	}
	if(!own) f->stagingOffset = off + size;
	out->buf = b.buf;
	out->offset = off;
	out->mapped = b.mapped + off;
	return VK_SUCCESS;
}

void
Core::destroy(const Garbage &g)
{
	if(g.fb) vkDestroyFramebuffer(device, g.fb, nullptr);
	if(g.set) vkFreeDescriptorSets(device, g.pool, 1, &g.set);
	for(VkImageView v : g.views)
		if(v) vkDestroyImageView(device, v, nullptr);
	if(g.buf){
		vmaDestroyBuffer(allocator, g.buf, g.alloc);
		if(!g.staging) freedBuffers++;
	}
	if(g.img){
		vmaDestroyImage(allocator, g.img, g.alloc);
		freedImages++;
	}
}

void
Core::freeGarbage(CoreFrame *f)
{
	for(const Garbage &g : f->garbage)
		destroy(g);
	f->garbage.clear();
}

void
Core::discard(const Garbage &g)
{
	if(frame) frame->garbage.push_back(g);
	else destroy(g);
}

void
Core::destroyDisplay(void)
{
	for(VkImageView v : display.views) vkDestroyImageView(device, v, nullptr);
	for(VkSemaphore s : display.ready) vkDestroySemaphore(device, s, nullptr);
	if(display.chain) vkDestroySwapchainKHR(device, display.chain, nullptr);
	display = CoreDisplay();
}

VkResult
Core::createDisplay(const VkSwapchainCreateInfoKHR *info)
{
	VkSwapchainCreateInfoKHR sci = *info;
	sci.oldSwapchain = display.chain;
	CoreDisplay next = CoreDisplay();
	next.extent = sci.imageExtent;
	VkResult r = vkCreateSwapchainKHR(device, &sci, nullptr, &next.chain);
	// The old one is retired even if this fails: never acquire from it again
	destroyDisplay();
	if(r != VK_SUCCESS) return r;
	display = next;

	uint32_t n = 0;
	do{
		r = vkGetSwapchainImagesKHR(device, display.chain, &n, nullptr);
		if(r != VK_SUCCESS || n == 0) break;
		display.images.resize(n);
		r = vkGetSwapchainImagesKHR(device, display.chain, &n, display.images.data());
	}while(r == VK_INCOMPLETE);
	if(r == VK_SUCCESS && n == 0) r = VK_ERROR_INITIALIZATION_FAILED;
	if(r == VK_SUCCESS) display.images.resize(n);
	for(uint32_t i = 0; i < n && r == VK_SUCCESS; i++){
		VkImageViewCreateInfo vci = {};
		vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
		vci.image = display.images[i];
		vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
		vci.format = sci.imageFormat;
		vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
		VkImageView v;
		if((r = vkCreateImageView(device, &vci, nullptr, &v)) != VK_SUCCESS) break;
		display.views.push_back(v);
		// Presenting uses it apart from the frame's fence, so it is only
		// used again when the same image has been acquired again
		VkSemaphoreCreateInfo si = {};
		si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
		VkSemaphore s;
		if((r = vkCreateSemaphore(device, &si, nullptr, &s)) == VK_SUCCESS)
			display.ready.push_back(s);
	}
	if(r != VK_SUCCESS)
		destroyDisplay();
	return r;
}

VkResult
Core::acquire(uint32_t *image)
{
	return vkAcquireNextImageKHR(device, display.chain, UINT64_MAX, frame->acquireSem, VK_NULL_HANDLE, image);
}

VkResult
Core::present(uint32_t image, const void *next)
{
	VkPresentInfoKHR pi = {};
	pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
	pi.pNext = next;
	pi.waitSemaphoreCount = 1;
	pi.pWaitSemaphores = &display.ready[image];
	pi.swapchainCount = 1;
	pi.pSwapchains = &display.chain;
	pi.pImageIndices = &image;
	return vkQueuePresentKHR(queue, &pi);
}

}
