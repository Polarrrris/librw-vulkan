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

static bool
isFlat(void *vertices, int32 numVertices)
{
	Im2DVertex *v = (Im2DVertex*)vertices;
	for(int32 i = 1; i < numVertices; i++)
		if(v[i].z != v[0].z)
			return false;
	return true;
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
	vkFlatDraw = vkGsMode() && isFlat(vertices, numVertices);
	vkDraw(primTypeMap[primType], im2dLayout, numVertices, 0, false);
	vkFlatDraw = false;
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
	vkFlatDraw = vkGsMode() && isFlat(vertices, numVertices);
	vkDraw(primTypeMap[primType], im2dLayout, numIndices, 0, true);
	vkFlatDraw = false;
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
