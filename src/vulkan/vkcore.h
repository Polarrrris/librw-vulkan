// What every renderer here needs of Vulkan below the drawing: memory, frames in flight, the
// per-frame ring buffer, destruction after the GPU is done, submission and the swapchain.
// No engine, window or device of its own: vkdevice.cpp (librw's own backend) and vkframe.cpp
// (hosts with their own renderer) are both built on it. One thread at a time.
#pragma once
#include <stdint.h>
#include <vector>
#include <vulkan/vulkan.h>
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-extension"
#endif
#include "vk_mem_alloc.h"
#ifdef __clang__
#pragma clang diagnostic pop
#endif

namespace rwvk {

struct CoreBuffer
{
	VkBuffer buf;
	VmaAllocation alloc;
	uint8_t *mapped;
};

struct RingChunk
{
	CoreBuffer mem;
	VkDeviceSize size;
	VkDescriptorSet set;	// the user's, for descriptors that point into this chunk
};

struct RingSlice
{
	VkBuffer buf;
	VkDeviceSize offset;
	uint8_t *mapped;	// at the offset
};

// Everything in one is destroyed together
struct Garbage
{
	VkBuffer buf;
	VkImage img;
	VmaAllocation alloc;	// of the buffer or the image
	VkImageView views[2];
	VkFramebuffer fb;
	VkDescriptorSet set;
	VkDescriptorPool pool;	// of the set
	bool staging;		// a buffer of stage's: not counted in freedBuffers
};

struct CoreFrame
{
	VkCommandPool pool;
	VkCommandBuffer cmd, uploadCmd;
	VkFence fence;
	VkSemaphore acquireSem;
	bool submitted;		// fence will be signalled
	std::vector<RingChunk> chunks;
	size_t curChunk;
	VkDeviceSize ringOffset;
	CoreBuffer staging;	// STAGING_SIZE, made when first needed
	VkDeviceSize stagingOffset;
	std::vector<Garbage> garbage;
};

struct CoreDisplay
{
	VkSwapchainKHR chain;
	VkExtent2D extent;
	std::vector<VkImage> images;
	std::vector<VkImageView> views;
	std::vector<VkSemaphore> ready;	// drawn, one per image: presenting waits for it
};

struct Core
{
	VkDevice device;
	VkQueue queue;
	VmaAllocator allocator;
	VkDeviceSize chunkSize;
	void (*chunkMade)(RingChunk *chunk);	// may be nil
	std::vector<CoreFrame> frames;
	CoreFrame *frame;	// the one being recorded, else the last submitted; nil before the first
	CoreDisplay display;
	uint64_t freedBuffers, freedImages;	// destroyed so far, the ring's aside

	VkResult open(VkInstance instance, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
		uint32_t family, uint32_t apiVersion, uint32_t numFrames, VkDeviceSize chunkSize);
	// The device must be idle. The allocator goes too: everything made with it must be gone,
	// except what is garbage already.
	void close(void);

	// Waits until the GPU is done with the frame, then its buffers and garbage are free again
	VkResult begin(uint32_t n);
	VkResult wait(CoreFrame *f);
	void freeGarbage(CoreFrame *f);
	VkResult beginCmd(VkCommandBuffer cmd);
	// The first command buffers run first. acquired: waits for the swapchain image at this stage.
	// copyWait: one more to wait for, before copies. signal2: one more to signal.
	VkResult submit(const VkCommandBuffer *cmds, uint32_t numCmds, VkPipelineStageFlags acquired, VkSemaphore signal,
		VkSemaphore copyWait = VK_NULL_HANDLE, VkSemaphore signal2 = VK_NULL_HANDLE);

	// Coherent and mapped
	VkResult createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, bool readback, CoreBuffer *out);
	// reserve: the space a descriptor's range covers from here on
	VkResult slice(VkDeviceSize size, VkDeviceSize align, VkDeviceSize reserve, RingSlice *out);
	VkResult addChunk(VkDeviceSize size);
	// Space to copy texture data to the GPU from. Not the ring: its chunks are kept, and loading a
	// level takes many times what a frame does. Each frame keeps one staging buffer; what doesn't
	// fit goes to others, which are garbage at once.
	enum { STAGING_SIZE = 1<<20 };
	VkResult stage(VkDeviceSize size, VkDeviceSize align, RingSlice *out);

	// Must outlive every frame that may have used it
	void discard(const Garbage &g);
	void destroy(const Garbage &g);	// now

	// Replaces the swapchain (info->oldSwapchain is filled in). The device must be idle.
	// On failure there is none.
	VkResult createDisplay(const VkSwapchainCreateInfoKHR *info);
	void destroyDisplay(void);
	VkResult acquire(uint32_t *image);
	VkResult present(uint32_t image, const void *next);
};

}
