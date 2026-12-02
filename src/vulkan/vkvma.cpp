// Vulkan Memory Allocator implementation
#ifdef RW_VULKAN
#include <stdlib.h>
static void*
rwvk_aligned_alloc(size_t alignment, size_t size)
{
	void *p = nullptr;
	if(alignment < sizeof(void*))
		alignment = sizeof(void*);
	if(posix_memalign(&p, alignment, size) != 0)
		return nullptr;
	return p;
}
#define VMA_SYSTEM_ALIGNED_MALLOC(size, alignment) rwvk_aligned_alloc((alignment), (size))
#define VMA_SYSTEM_ALIGNED_FREE(ptr) free(ptr)
#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 1
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#include "vk_mem_alloc.h"
#endif
