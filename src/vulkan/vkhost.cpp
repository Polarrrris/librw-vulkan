// What the fork's renderer and a host share, without the engine, a window or a device of its own.
#include "vkborrow.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#define nil nullptr
typedef uint8_t uint8;
typedef uint16_t uint16;
typedef uint32_t uint32;

// rwgl3.h's layout, so its pipelines and the host's read the same vertices.
struct Im2DVertex { float x, y, z, w; uint8 r, g, b, a; float u, v; };

// No global renderer state: the host may also compile on its warm-up thread.
extern "C" VkResult
rwvkCreatePipeline(VkDevice device, VkPipelineCache cache, const RwvkPipeline *state, VkPipeline *pipeline)
{
	VkPipelineShaderStageCreateInfo stages[2] = {};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = state->vertex;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = state->fragment;
	stages[1].pName = "main";
	VkPipelineInputAssemblyStateCreateInfo ia = {};
	ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	ia.topology = state->topology;
	VkPipelineViewportStateCreateInfo vp = {};
	vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	vp.viewportCount = 1;
	vp.scissorCount = 1;
	VkPipelineMultisampleStateCreateInfo ms = {};
	ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	ms.rasterizationSamples = state->samples;
	VkPipelineColorBlendStateCreateInfo cb = {};
	cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	cb.attachmentCount = 1;
	cb.pAttachments = state->color;
	VkGraphicsPipelineCreateInfo pci = {};
	pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pci.pNext = state->next;
	pci.stageCount = 2;
	pci.pStages = stages;
	pci.pVertexInputState = state->input;
	pci.pInputAssemblyState = &ia;
	pci.pViewportState = &vp;
	pci.pRasterizationState = state->raster;
	pci.pMultisampleState = &ms;
	pci.pDepthStencilState = state->depth;
	pci.pColorBlendState = &cb;
	pci.pDynamicState = state->dynamic;
	pci.layout = state->layout;
	pci.renderPass = state->pass;
	return vkCreateGraphicsPipelines(device, cache, 1, &pci, nil, pipeline);
}

// Native vkDraw uses vkSetVertexBuffers' cached bindings. External render
// scopes supply a sparse set of streams; batch contiguous slots in one bind.
extern "C" void
rwvkRecordDraw(VkCommandBuffer cmd, const RwvkStreams *streams, VkBuffer indices,
               VkDeviceSize offset, uint32 first, uint32 count, bool indexed)
{
	if(streams){
		uint32 i = 0;
		while(i < streams->slots){
			if(!streams->buffers[i]){
				++i;
				continue;
			}
			uint32 start = i++;
			while(i < streams->slots && streams->buffers[i])
				++i;
			vkCmdBindVertexBuffers(cmd, start, i-start, streams->buffers+start, streams->offsets+start);
		}
	}
	if(indexed){
		if(indices)
			vkCmdBindIndexBuffer(cmd, indices, offset, VK_INDEX_TYPE_UINT16);
		vkCmdDrawIndexed(cmd, count, 1, first, 0, 0);
	}else
		vkCmdDraw(cmd, count, 1, first, 0);
}

// In borrowed mode the host copies these vertices into its frame ring. Use
// the same layout as openIm2D; the host's screen projection consumes XYZ.
extern "C" bool
rwvkIm2D(const void *source, void *dest, unsigned count, unsigned stride, RwvkIm2DLayout *layout)
{
	struct ScreenVertex { float x, y, z, rhw; uint32 argb; float u, v; };
	if(!layout || !source || !dest || !count || stride != sizeof(ScreenVertex) ||
	   stride != sizeof(Im2DVertex) || count > SIZE_MAX / stride)
		return false;
	layout->stride = sizeof(Im2DVertex);
	layout->color = offsetof(Im2DVertex, r);
	layout->uv = offsetof(Im2DVertex, u);
	for(unsigned i = 0; i < count; ++i){
		ScreenVertex src;
		const size_t pos = size_t(i)*stride;
		memcpy(&src, (const uint8*)source + pos, sizeof(src));
		// Pretransformed D3D9 primitives are not clipped at the near and far planes.
		const Im2DVertex v = {src.x, src.y, src.z < 0 ? 0 : src.z > 1 ? 1 : src.z,
			1.0f, // affine XYZ in the host shader, not perspective XYZW
			uint8(src.argb >> 16), uint8(src.argb >> 8), uint8(src.argb), uint8(src.argb >> 24), src.u, src.v};
		memcpy((uint8*)dest + pos, &v, sizeof(v));
	}
	return true;
}

// The queue owns the input until this returns. Convert directly to the host
// ring, then bind the same vertex once per input location used by its shaders.
extern "C" bool
rwvkSubmitIm2D(const RwvkIm2DBatch *b)
{
	if(!b || !b->prepare || !b->mapped || !b->buffer || !b->vertices ||
	   b->primitive < 1 || b->primitive > 5 ||
	   !b->vertexBytes || b->vertexBytes % sizeof(Im2DVertex) || (b->offset & 3))
		return false;
	const uint32 vertices = b->vertexBytes / sizeof(Im2DVertex);
	const bool indexed = b->indexCount != 0;
	const VkDeviceSize indexSize = VkDeviceSize(b->indexCount)*sizeof(uint16);
	const VkDeviceSize bytes = b->vertexBytes + indexSize;
	if(indexed != (b->indices != nil) || indexSize > b->indexBytes ||
	   bytes > b->capacity || bytes > SIZE_MAX || b->offset > UINT64_MAX - bytes)
		return false;
	for(uint32 i = 0; i < b->indexCount; ++i){
		uint16 index;
		memcpy(&index, (const uint8*)b->indices + size_t(i)*sizeof(index), sizeof(index));
		if(index >= vertices)
			return false;
	}
	RwvkIm2DLayout layout;
	if(!rwvkIm2D(b->vertices, b->mapped, vertices, sizeof(Im2DVertex), &layout))
		return false;
	if(indexed)
		memcpy((uint8*)b->mapped + b->vertexBytes, b->indices, (size_t)indexSize);
	static const VkPrimitiveTopology topology[] = {
		VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN};
	VkCommandBuffer cmd = b->prepare(topology[b->primitive - 1], &layout);
	if(!cmd)
		return false;
	// The host ABI uses position 0, texcoord 1, and color 3. Location 2
	// and any additional constant attributes are bound by prepare().
	VkBuffer buffers[] = {b->buffer, b->buffer, VK_NULL_HANDLE, b->buffer};
	VkDeviceSize offsets[] = {b->offset, b->offset + layout.uv, 0, b->offset + layout.color};
	RwvkStreams streams = {4, buffers, offsets};
	rwvkRecordDraw(cmd, &streams, indexed ? b->buffer : VK_NULL_HANDLE,
	               b->offset + b->vertexBytes, 0, indexed ? b->indexCount : vertices, indexed);
	return true;
}
