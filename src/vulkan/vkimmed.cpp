// librw GL3 platform on Vulkan: immediate mode (im2d, im3d).
// Vertex and index data go to the per-frame ring buffer.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <stddef.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#ifdef RW_VULKAN

#include "rwvkimpl.h"
#include "vkborrow.h"

#define PLUGIN_ID 0

namespace rw {
namespace gl3 {

static int32 im2dLayout, im3dLayout;

static VkPrimitiveTopology primTypeMap[] = {
	VK_PRIMITIVE_TOPOLOGY_POINT_LIST,	// invalid
	VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
	VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
	VK_PRIMITIVE_TOPOLOGY_POINT_LIST
};

static void
im2DAttributes(AttribDesc (&a)[3])
{
	memset(a, 0, sizeof(a));
	a[0].index = ATTRIB_POS;
	a[0].type = VK_FORMAT_R32G32B32A32_SFLOAT;
	a[0].stride = sizeof(Im2DVertex);
	a[0].offset = 0;
	a[1].index = ATTRIB_COLOR;
	a[1].type = VK_FORMAT_R8G8B8A8_UNORM;
	a[1].stride = sizeof(Im2DVertex);
	a[1].offset = offsetof(Im2DVertex, r);
	a[2].index = ATTRIB_TEXCOORDS0;
	a[2].type = VK_FORMAT_R32G32_SFLOAT;
	a[2].stride = sizeof(Im2DVertex);
	a[2].offset = offsetof(Im2DVertex, u);
}

void
openIm2D(void)
{
	AttribDesc a[3];
	im2DAttributes(a);
	im2dLayout = vkRegisterVertexLayout(a, 3);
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
	AttribDesc a[3];
	im2DAttributes(a);
	layout->stride = a[0].stride;
	layout->color = a[1].offset;
	layout->uv = a[2].offset;
	for(unsigned i = 0; i < count; ++i){
		ScreenVertex src;
		const size_t pos = size_t(i)*stride;
		memcpy(&src, (const uint8*)source + pos, sizeof(src));
		Im2DVertex v;
		v.setScreenX(src.x);
		v.setScreenY(src.y);
		// Pretransformed D3D9 primitives are not clipped at the near and far planes.
		v.setScreenZ(src.z < 0 ? 0 : src.z > 1 ? 1 : src.z);
		v.setCameraZ(1.0f); // affine XYZ in the host shader, not perspective XYZW
		v.setColor(src.argb >> 16, src.argb >> 8, src.argb, src.argb >> 24);
		v.setU(src.u, src.rhw);
		v.setV(src.v, src.rhw);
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
	   b->primitive < PRIMTYPELINELIST || b->primitive > PRIMTYPETRIFAN ||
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
	VkCommandBuffer cmd = b->prepare(primTypeMap[b->primitive], &layout);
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

void
closeIm2D(void)
{
}

static Im2DVertex tmpprimbuf[3];

void
im2DRenderLine(void *vertices, int32 numVertices, int32 vert1, int32 vert2)
{
	Im2DVertex *verts = (Im2DVertex*)vertices;
	tmpprimbuf[0] = verts[vert1];
	tmpprimbuf[1] = verts[vert2];
	im2DRenderPrimitive(PRIMTYPELINELIST, tmpprimbuf, 2);
}

void
im2DRenderTriangle(void *vertices, int32 numVertices, int32 vert1, int32 vert2, int32 vert3)
{
	Im2DVertex *verts = (Im2DVertex*)vertices;
	tmpprimbuf[0] = verts[vert1];
	tmpprimbuf[1] = verts[vert2];
	tmpprimbuf[2] = verts[vert3];
	im2DRenderPrimitive(PRIMTYPETRILIST, tmpprimbuf, 3);
}

static void
im2DSetXform(void)
{
	Camera *cam = (Camera*)engine->currentCamera;
	float32 xform[4];
	xform[0] = 2.0f/cam->frameBuffer->width;
	xform[1] = -2.0f/cam->frameBuffer->height;
	xform[2] = -1.0f;
	xform[3] = 1.0f;
	if(memcmp(xform, uniformDraw.xform, sizeof(xform)) != 0){
		memcpy(uniformDraw.xform, xform, sizeof(xform));
		uniformDirty[UB_DRAW] = true;
	}
}

static void
uploadIm2D(void *vertices, int32 numVertices, void *indices, int32 numIndices)
{
	VkBuffer vbuf, ibuf = VK_NULL_HANDLE;
	VkDeviceSize voff, ioff = 0;
	void *dst = vkRingAlloc(numVertices*sizeof(Im2DVertex), 16, &vbuf, &voff);
	memcpy(dst, vertices, numVertices*sizeof(Im2DVertex));
	if(indices){
		dst = vkRingAlloc(numIndices*2, 4, &ibuf, &ioff);
		memcpy(dst, indices, numIndices*2);
	}
	vkSetVertexBuffers(vbuf, voff, ibuf, ioff);
}

void
im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices)
{
	if(numVertices <= 0 || !vkBeginRendering())
		return;
	uploadIm2D(vertices, numVertices, nil, 0);
	if(im2dOverrideShader)
		im2dOverrideShader->use();
	else
		im2dShader->use();
	im2DSetXform();
	vkDraw(primTypeMap[primType], im2dLayout, numVertices, 0, false);
}

void
im2DRenderIndexedPrimitive(PrimitiveType primType,
	void *vertices, int32 numVertices,
	void *indices, int32 numIndices)
{
	if(numVertices <= 0 || numIndices <= 0 || !vkBeginRendering())
		return;
	uploadIm2D(vertices, numVertices, indices, numIndices);
	if(im2dOverrideShader)
		im2dOverrideShader->use();
	else
		im2dShader->use();
	im2DSetXform();
	vkDraw(primTypeMap[primType], im2dLayout, numIndices, 0, true);
}


void
im2DRenderIndexedPrimitiveCustom(PrimitiveType primType, AttribDesc *attribs, int32 numAttribs,
	void *vertices, int32 numVertices, void *indices, int32 numIndices)
{
	// layouts are cached by content
	if(numVertices <= 0 || numIndices <= 0 || numAttribs <= 0 || !vkBeginRendering())
		return;
	int32 layout = vkRegisterVertexLayout(attribs, numAttribs);
	uint32 stride = attribs[0].stride;
	VkBuffer vbuf, ibuf;
	VkDeviceSize voff, ioff;
	void *dst = vkRingAlloc(numVertices*stride, 16, &vbuf, &voff);
	memcpy(dst, vertices, numVertices*stride);
	dst = vkRingAlloc(numIndices*2, 4, &ibuf, &ioff);
	memcpy(dst, indices, numIndices*2);
	vkSetVertexBuffers(vbuf, voff, ibuf, ioff);
	if(im2dOverrideShader)
		im2dOverrideShader->use();
	else
		im2dShader->use();
	im2DSetXform();
	vkDraw(primTypeMap[primType], layout, numIndices, 0, true);
}

// Im3D

static VkBuffer im3dVbuf;
static VkDeviceSize im3dVoff;
static int32 num3DVertices;

void
openIm3D(void)
{
	AttribDesc a[3];
	memset(a, 0, sizeof(a));
	a[0].index = ATTRIB_POS;
	a[0].type = VK_FORMAT_R32G32B32_SFLOAT;
	a[0].stride = sizeof(Im3DVertex);
	a[0].offset = 0;
	a[1].index = ATTRIB_COLOR;
	a[1].type = VK_FORMAT_R8G8B8A8_UNORM;
	a[1].stride = sizeof(Im3DVertex);
	a[1].offset = offsetof(Im3DVertex, r);
	a[2].index = ATTRIB_TEXCOORDS0;
	a[2].type = VK_FORMAT_R32G32_SFLOAT;
	a[2].stride = sizeof(Im3DVertex);
	a[2].offset = offsetof(Im3DVertex, u);
	im3dLayout = vkRegisterVertexLayout(a, 3);
}

void
closeIm3D(void)
{
}

void
im3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	if(world == nil){
		static Matrix ident;
		ident.setIdentity();
		world = &ident;
	}
	setWorldMatrix(world);
	im3dShader->use();

	if((flags & im3d::VERTEXUV) == 0)
		SetRenderStatePtr(TEXTURERASTER, nil);

	num3DVertices = numVertices;
	if(numVertices <= 0)
		return;
	void *dst = vkRingAlloc(numVertices*sizeof(Im3DVertex), 16, &im3dVbuf, &im3dVoff);
	memcpy(dst, vertices, numVertices*sizeof(Im3DVertex));
}

void
im3DRenderPrimitive(PrimitiveType primType)
{
	if(num3DVertices <= 0 || !vkBeginRendering())
		return;
	im3dShader->use();
	vkSetVertexBuffers(im3dVbuf, im3dVoff, VK_NULL_HANDLE, 0);
	vkDraw(primTypeMap[primType], im3dLayout, num3DVertices, 0, false);
}

void
im3DRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices)
{
	if(num3DVertices <= 0 || numIndices <= 0 || !vkBeginRendering())
		return;
	VkBuffer ibuf;
	VkDeviceSize ioff;
	void *dst = vkRingAlloc(numIndices*2, 4, &ibuf, &ioff);
	memcpy(dst, indices, numIndices*2);
	im3dShader->use();
	vkSetVertexBuffers(im3dVbuf, im3dVoff, ibuf, ioff);
	vkDraw(primTypeMap[primType], im3dLayout, numIndices, 0, true);
}

void
im3DEnd(void)
{
}

}
}

#endif
