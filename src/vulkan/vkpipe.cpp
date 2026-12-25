// librw GL3 platform on Vulkan: geometry instancing and object pipelines
// (default, skin, matfx). Mirrors gl3pipe/gl3render/gl3skin/gl3matfx.cpp.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwanim.h"
#include "../rwplugins.h"

#ifdef RW_VULKAN

#include "rwvkimpl.h"

#define PLUGIN_ID 0

namespace rw {
namespace gl3 {

static void
createBuffer(uint32 size, VkBufferUsageFlags usage, const void *data, VkBuffer *buf, VmaAllocation *alloc)
{
	VkBufferCreateInfo bci = {};
	bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	bci.size = size ? size : 4;
	bci.usage = usage;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo ai;
	VKCHECK(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci, buf, alloc, &ai));
	// TODO: memory that isn't host visible needs a staging copy
	assert(ai.pMappedData);
	if(data)
		memcpy(ai.pMappedData, data, size);
	vmaFlushAllocation(vkGlobals.allocator, *alloc, 0, VK_WHOLE_SIZE);
}

void
freeInstanceData(Geometry *geometry)
{
	if(geometry->instData == nil ||
	   geometry->instData->platform != PLATFORM_GL3)
		return;
	InstanceDataHeader *header = (InstanceDataHeader*)geometry->instData;
	geometry->instData = nil;
	if(header->vk){
		vkDeferDestroyBuffer(header->vk->vbuf, header->vk->valloc);
		vkDeferDestroyBuffer(header->vk->ibuf, header->vk->ialloc);
		rwFree(header->vk);
	}
	rwFree(header->indexBuffer);
	rwFree(header->vertexBuffer);
	rwFree(header->attribDesc);
	rwFree(header->inst);
	rwFree(header);
}

void*
destroyNativeData(void *object, int32, int32)
{
	freeInstanceData((Geometry*)object);
	return object;
}

static InstanceDataHeader*
instanceMesh(rw::ObjPipeline *rwpipe, Geometry *geo)
{
	InstanceDataHeader *header = rwNewT(InstanceDataHeader, 1, MEMDUR_EVENT | ID_GEOMETRY);
	MeshHeader *meshh = geo->meshHeader;
	geo->instData = header;
	header->platform = PLATFORM_GL3;

	header->serialNumber = meshh->serialNum;
	header->numMeshes = meshh->numMeshes;
	header->primType = meshh->flags == 1 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	header->totalNumVertex = geo->numVertices;
	header->totalNumIndex = meshh->totalIndices;
	header->inst = rwNewT(InstanceData, header->numMeshes, MEMDUR_EVENT | ID_GEOMETRY);

	header->indexBuffer = rwNewT(uint16, header->totalNumIndex, MEMDUR_EVENT | ID_GEOMETRY);
	InstanceData *inst = header->inst;
	Mesh *mesh = meshh->getMeshes();
	uint32 offset = 0;
	for(uint32 i = 0; i < header->numMeshes; i++){
		findMinVertAndNumVertices(mesh->indices, mesh->numIndices,
		                          &inst->minVert, &inst->numVertices);
		assert(inst->minVert != 0xFFFFFFFF);
		inst->numIndex = mesh->numIndices;
		inst->material = mesh->material;
		inst->vertexAlpha = 0;
		inst->program = 0;
		inst->offset = offset;
		memcpy((uint8*)header->indexBuffer + inst->offset,
		       mesh->indices, inst->numIndex*2);
		offset += inst->numIndex*2;
		mesh++;
		inst++;
	}

	header->vertexBuffer = nil;
	header->numAttribs = 0;
	header->attribDesc = nil;
	header->ibo = 0;
	header->vbo = 0;

	header->vk = rwNewT(VkGeoBuffers, 1, MEMDUR_EVENT | ID_GEOMETRY);
	memset(header->vk, 0, sizeof(VkGeoBuffers));
	createBuffer(header->totalNumIndex*2, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
		header->indexBuffer, &header->vk->ibuf, &header->vk->ialloc);

	return header;
}

static void
instance(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	ObjPipeline *pipe = (ObjPipeline*)rwpipe;
	Geometry *geo = atomic->geometry;
	if(geo->flags & Geometry::NATIVE)
		return;

	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(geo->instData){
		assert(header->platform == PLATFORM_GL3);
		if(header->serialNumber != geo->meshHeader->serialNum)
			freeInstanceData(geo);
	}

	if(geo->instData == nil){
		geo->instData = instanceMesh(rwpipe, geo);
		pipe->instanceCB(geo, (InstanceDataHeader*)geo->instData, 0);
	}else if(geo->lockedSinceInst)
		pipe->instanceCB(geo, (InstanceDataHeader*)geo->instData, 1);

	geo->lockedSinceInst = 0;
}

static void
uninstance(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	assert(0 && "can't uninstance");
}

static void
render(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	ObjPipeline *pipe = (ObjPipeline*)rwpipe;
	Geometry *geo = atomic->geometry;
	pipe->instance(atomic);
	assert(geo->instData != nil);
	assert(geo->instData->platform == PLATFORM_GL3);
	if(pipe->renderCB)
		pipe->renderCB(atomic, (InstanceDataHeader*)geo->instData);
}

void
ObjPipeline::init(void)
{
	this->rw::ObjPipeline::init(PLATFORM_GL3);
	this->impl.instance = gl3::instance;
	this->impl.uninstance = gl3::uninstance;
	this->impl.render = gl3::render;
	this->instanceCB = nil;
	this->uninstanceCB = nil;
	this->renderCB = nil;
}

ObjPipeline*
ObjPipeline::create(void)
{
	ObjPipeline *pipe = rwNewT(ObjPipeline, 1, MEMDUR_GLOBAL);
	pipe->init();
	return pipe;
}

static void
addAttrib(AttribDesc *&a, uint32 &stride, uint32 index, VkFormat fmt, uint32 size)
{
	a->index = index;
	a->type = fmt;
	a->normalized = 0;
	a->size = 0;
	a->offset = stride;
	stride += size;
	a++;
}

static void
finishAttribs(InstanceDataHeader *header, AttribDesc *tmpAttribs, AttribDesc *a, uint32 stride)
{
	header->numAttribs = a - tmpAttribs;
	for(a = tmpAttribs; a != &tmpAttribs[header->numAttribs]; a++)
		a->stride = stride;
	header->attribDesc = rwNewT(AttribDesc, header->numAttribs, MEMDUR_EVENT | ID_GEOMETRY);
	memcpy(header->attribDesc, tmpAttribs,
	       header->numAttribs*sizeof(AttribDesc));
	header->vk->layout = vkRegisterVertexLayout(header->attribDesc, header->numAttribs);
	header->vertexBuffer = rwNewT(uint8, header->totalNumVertex*stride, MEMDUR_EVENT | ID_GEOMETRY);
}

static void
uploadVertices(InstanceDataHeader *header)
{
	// may be in use by frames in flight, so always make a new buffer
	if(header->vk->vbuf)
		vkDeferDestroyBuffer(header->vk->vbuf, header->vk->valloc);
	createBuffer(header->totalNumVertex*header->attribDesc[0].stride, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
		header->vertexBuffer, &header->vk->vbuf, &header->vk->valloc);
}

// LCS: see rwgl3.h
InstanceDataHeader*
createInstanceData(PrimitiveType primType, AttribDesc *attribs, int32 numAttribs,
	const void *vertices, int32 numVertices, const uint16 *indices, int32 numIndices)
{
	InstanceDataHeader *header = rwNewT(InstanceDataHeader, 1, MEMDUR_EVENT | ID_GEOMETRY);
	memset(header, 0, sizeof(*header));
	header->platform = PLATFORM_GL3;
	header->numMeshes = 1;
	header->primType = primType == PRIMTYPETRISTRIP ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	header->totalNumVertex = numVertices;
	header->totalNumIndex = numIndices;
	header->numAttribs = numAttribs;
	header->attribDesc = rwNewT(AttribDesc, numAttribs, MEMDUR_EVENT | ID_GEOMETRY);
	memcpy(header->attribDesc, attribs, numAttribs*sizeof(AttribDesc));
	header->inst = rwNewT(InstanceData, 1, MEMDUR_EVENT | ID_GEOMETRY);
	memset(header->inst, 0, sizeof(InstanceData));
	header->inst->numIndex = numIndices;
	header->inst->numVertices = numVertices;
	header->vk = rwNewT(VkGeoBuffers, 1, MEMDUR_EVENT | ID_GEOMETRY);
	memset(header->vk, 0, sizeof(VkGeoBuffers));
	header->vk->layout = vkRegisterVertexLayout(attribs, numAttribs);
	createBuffer(numIndices*2, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices, &header->vk->ibuf, &header->vk->ialloc);
	createBuffer(numVertices*attribs[0].stride, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices, &header->vk->vbuf, &header->vk->valloc);
	return header;
}

void
destroyInstanceData(InstanceDataHeader *header)
{
	vkDeferDestroyBuffer(header->vk->vbuf, header->vk->valloc);
	vkDeferDestroyBuffer(header->vk->ibuf, header->vk->ialloc);
	rwFree(header->vk);
	rwFree(header->attribDesc);
	rwFree(header->inst);
	rwFree(header);
}

static void
updateBuffer(VmaAllocation alloc, uint32 offset, uint32 size, const void *data)
{
	VmaAllocationInfo ai;
	vmaGetAllocationInfo(vkGlobals.allocator, alloc, &ai);
	memcpy((uint8*)ai.pMappedData + offset, data, size);
	vmaFlushAllocation(vkGlobals.allocator, alloc, offset, size);
}

void updateInstanceVertices(InstanceDataHeader *header, uint32 offset, uint32 size, const void *data) { updateBuffer(header->vk->valloc, offset, size, data); }
void updateInstanceIndices(InstanceDataHeader *header, uint32 offset, uint32 size, const uint16 *data) { updateBuffer(header->vk->ialloc, offset, size, data); }

void
drawInstIndexedBy(InstanceDataHeader *header, InstanceDataHeader *indices, uint32 first, uint32 num)
{
	if(!vkBeginRendering())
		return;
	vkSetVertexBuffers(header->vk->vbuf, 0, indices->vk->ibuf, 0);
	vkDraw((VkPrimitiveTopology)header->primType, header->vk->layout, num, first, true);
}

void
defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	AttribDesc *attribs, *a;

	bool isPrelit = !!(geo->flags & Geometry::PRELIT);
	bool hasNormals = !!(geo->flags & Geometry::NORMALS);

	if(!reinstance){
		AttribDesc tmpAttribs[12];
		uint32 stride = 0;
		a = tmpAttribs;
		addAttrib(a, stride, ATTRIB_POS, VK_FORMAT_R32G32B32_SFLOAT, 12);
		if(hasNormals)
			addAttrib(a, stride, ATTRIB_NORMAL, VK_FORMAT_R32G32B32_SFLOAT, 12);
		if(isPrelit)
			addAttrib(a, stride, ATTRIB_COLOR, VK_FORMAT_R8G8B8A8_UNORM, 4);
		for(int32 n = 0; n < geo->numTexCoordSets; n++)
			addAttrib(a, stride, ATTRIB_TEXCOORDS0+n, VK_FORMAT_R32G32_SFLOAT, 8);
		finishAttribs(header, tmpAttribs, a, stride);
	}

	attribs = header->attribDesc;
	uint8 *verts = header->vertexBuffer;

	if(!reinstance || geo->lockedSinceInst&Geometry::LOCKVERTICES){
		for(a = attribs; a->index != ATTRIB_POS; a++)
			;
		instV3d(VERT_FLOAT3, verts + a->offset,
			geo->morphTargets[0].vertices,
			header->totalNumVertex, a->stride);
	}

	if(hasNormals && (!reinstance || geo->lockedSinceInst&Geometry::LOCKNORMALS)){
		for(a = attribs; a->index != ATTRIB_NORMAL; a++)
			;
		instV3d(VERT_FLOAT3, verts + a->offset,
			geo->morphTargets[0].normals,
			header->totalNumVertex, a->stride);
	}

	if(isPrelit && (!reinstance || geo->lockedSinceInst&Geometry::LOCKPRELIGHT)){
		for(a = attribs; a->index != ATTRIB_COLOR; a++)
			;
		int n = header->numMeshes;
		InstanceData *inst = header->inst;
		while(n--){
			assert(inst->minVert != 0xFFFFFFFF);
			inst->vertexAlpha = instColor(VERT_RGBA,
				verts + a->offset + a->stride*inst->minVert,
				geo->colors + inst->minVert,
				inst->numVertices, a->stride);
			inst++;
		}
	}

	for(int32 n = 0; n < geo->numTexCoordSets; n++){
		if(!reinstance || geo->lockedSinceInst&(Geometry::LOCKTEXCOORDS<<n)){
			for(a = attribs; a->index != ATTRIB_TEXCOORDS0+n; a++)
				;
			instTexCoords(VERT_FLOAT2, verts + a->offset,
				geo->texCoords[n],
				header->totalNumVertex, a->stride);
		}
	}

	uploadVertices(header);
}

void
defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	assert(0 && "can't uninstance");
}

ObjPipeline*
makeDefaultPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = defaultRenderCB;
	return pipe;
}

/*
 * Rendering
 */

void
setupVertexInput(InstanceDataHeader *header)
{
	if(!vkBeginRendering())
		return;
	vkSetVertexBuffers(header->vk->vbuf, 0, header->vk->ibuf, 0);
}

void
teardownVertexInput(InstanceDataHeader *header)
{
}

void
drawInst_simple(InstanceDataHeader *header, InstanceData *inst)
{
	vkDraw((VkPrimitiveTopology)header->primType, header->vk->layout,
		inst->numIndex, inst->offset/2, true);
}

// Emulate PS2 GS alpha test FB_ONLY case: failed alpha writes to frame- but not to depth buffer
void
drawInst_GSemu(InstanceDataHeader *header, InstanceData *inst)
{
	uint32 hasAlpha;
	int alphafunc, alpharef, gsalpharef;
	int zwrite;
	hasAlpha = getAlphaBlend();
	if(hasAlpha){
		zwrite = rw::GetRenderState(rw::ZWRITEENABLE);
		alphafunc = rw::GetRenderState(rw::ALPHATESTFUNC);
		if(zwrite){
			alpharef = rw::GetRenderState(rw::ALPHATESTREF);
			gsalpharef = rw::GetRenderState(rw::GSALPHATESTREF);

			SetRenderState(rw::ALPHATESTFUNC, rw::ALPHAGREATEREQUAL);
			SetRenderState(rw::ALPHATESTREF, gsalpharef);
			drawInst_simple(header, inst);
			SetRenderState(rw::ALPHATESTFUNC, rw::ALPHALESS);
			SetRenderState(rw::ZWRITEENABLE, 0);
			drawInst_simple(header, inst);
			SetRenderState(rw::ZWRITEENABLE, 1);
			SetRenderState(rw::ALPHATESTFUNC, alphafunc);
			SetRenderState(rw::ALPHATESTREF, alpharef);
		}else{
			SetRenderState(rw::ALPHATESTFUNC, rw::ALPHAALWAYS);
			drawInst_simple(header, inst);
			SetRenderState(rw::ALPHATESTFUNC, alphafunc);
		}
	}else
		drawInst_simple(header, inst);
}

void
drawInst(InstanceDataHeader *header, InstanceData *inst)
{
	// in PS2 mode vkDraw does it for everything
	if(rw::GetRenderState(rw::GSALPHATEST) && !vkGsMode())
		drawInst_GSemu(header, inst);
	else
		drawInst_simple(header, inst);
}

int32
lightingCB(Atomic *atomic)
{
	WorldLights lightData;
	Light *directionals[8];
	Light *locals[8];
	lightData.directionals = directionals;
	lightData.numDirectionals = 8;
	lightData.locals = locals;
	lightData.numLocals = 8;

	if(atomic->geometry->flags & rw::Geometry::LIGHT){
		((World*)engine->currentWorld)->enumerateLights(atomic, &lightData);
		if((atomic->geometry->flags & rw::Geometry::NORMALS) == 0){
			// Get rid of lights that need normals when we don't have any
			lightData.numDirectionals = 0;
			lightData.numLocals = 0;
		}
		return setLights(&lightData);
	}else{
		memset(&lightData, 0, sizeof(lightData));
		return setLights(&lightData);
	}
}

void
defaultRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	Material *m;

	uint32 flags = atomic->geometry->flags;
	setWorldMatrix(atomic->getFrame()->getLTM());
	int32 vsBits = lightingCB(atomic);

	setupVertexInput(header);

	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;

	while(n--){
		m = inst->material;

		setMaterial(flags, m->color, m->surfaceProps);

		setTexture(0, m->texture);

		rw::SetRenderState(VERTEXALPHA, inst->vertexAlpha || m->color.alpha != 0xFF);

		if((vsBits & VSLIGHT_MASK) == 0){
			if(getAlphaTest())
				defaultShader->use();
			else
				defaultShader_noAT->use();
		}else{
			if(getAlphaTest())
				defaultShader_fullLight->use();
			else
				defaultShader_fullLight_noAT->use();
		}

		drawInst(header, inst);
		inst++;
	}
	teardownVertexInput(header);
}

/*
 * Skin
 */

void
skinInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	AttribDesc *attribs, *a;

	bool isPrelit = !!(geo->flags & Geometry::PRELIT);
	bool hasNormals = !!(geo->flags & Geometry::NORMALS);

	if(!reinstance){
		AttribDesc tmpAttribs[14];
		uint32 stride = 0;
		a = tmpAttribs;
		addAttrib(a, stride, ATTRIB_POS, VK_FORMAT_R32G32B32_SFLOAT, 12);
		if(hasNormals)
			addAttrib(a, stride, ATTRIB_NORMAL, VK_FORMAT_R32G32B32_SFLOAT, 12);
		if(isPrelit)
			addAttrib(a, stride, ATTRIB_COLOR, VK_FORMAT_R8G8B8A8_UNORM, 4);
		for(int32 n = 0; n < geo->numTexCoordSets; n++)
			addAttrib(a, stride, ATTRIB_TEXCOORDS0+n, VK_FORMAT_R32G32_SFLOAT, 8);
		addAttrib(a, stride, ATTRIB_WEIGHTS, VK_FORMAT_R32G32B32A32_SFLOAT, 16);
		addAttrib(a, stride, ATTRIB_INDICES, VK_FORMAT_R8G8B8A8_UINT, 4);
		finishAttribs(header, tmpAttribs, a, stride);
	}

	Skin *skin = Skin::get(geo);
	attribs = header->attribDesc;
	uint8 *verts = header->vertexBuffer;

	if(!reinstance || geo->lockedSinceInst&Geometry::LOCKVERTICES){
		for(a = attribs; a->index != ATTRIB_POS; a++)
			;
		instV3d(VERT_FLOAT3, verts + a->offset,
			geo->morphTargets[0].vertices,
			header->totalNumVertex, a->stride);
	}

	if(hasNormals && (!reinstance || geo->lockedSinceInst&Geometry::LOCKNORMALS)){
		for(a = attribs; a->index != ATTRIB_NORMAL; a++)
			;
		instV3d(VERT_FLOAT3, verts + a->offset,
			geo->morphTargets[0].normals,
			header->totalNumVertex, a->stride);
	}

	if(isPrelit && (!reinstance || geo->lockedSinceInst&Geometry::LOCKPRELIGHT)){
		for(a = attribs; a->index != ATTRIB_COLOR; a++)
			;
		instColor(VERT_RGBA, verts + a->offset,
			  geo->colors,
			  header->totalNumVertex, a->stride);
	}

	for(int32 n = 0; n < geo->numTexCoordSets; n++){
		if(!reinstance || geo->lockedSinceInst&(Geometry::LOCKTEXCOORDS<<n)){
			for(a = attribs; a->index != ATTRIB_TEXCOORDS0+n; a++)
				;
			instTexCoords(VERT_FLOAT2, verts + a->offset,
				geo->texCoords[n],
				header->totalNumVertex, a->stride);
		}
	}

	if(!reinstance){
		for(a = attribs; a->index != ATTRIB_WEIGHTS; a++)
			;
		float *w = skin->weights;
		instV4d(VERT_FLOAT4, verts + a->offset,
			(V4d*)w,
			header->totalNumVertex, a->stride);
	}

	if(!reinstance){
		for(a = attribs; a->index != ATTRIB_INDICES; a++)
			;
		// not really colors of course but what the heck
		instColor(VERT_RGBA, verts + a->offset,
			  (RGBA*)skin->indices,
			  header->totalNumVertex, a->stride);
	}

	uploadVertices(header);
}

void
skinUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	assert(0 && "can't uninstance");
}

void
uploadSkinMatrices(Atomic *a)
{
	int i;
	Skin *skin = Skin::get(a->geometry);
	Matrix *m = (Matrix*)uniformBones.mats;
	HAnimHierarchy *hier = Skin::getHierarchy(a);

	if(hier){
		Matrix *invMats = (Matrix*)skin->inverseMatrices;
		Matrix tmp;

		assert(skin->numBones == hier->numNodes);
		if(hier->flags & HAnimHierarchy::LOCALSPACEMATRICES){
			for(i = 0; i < hier->numNodes; i++){
				invMats[i].flags = 0;
				Matrix::mult(m, &invMats[i], &hier->matrices[i]);
				m++;
			}
		}else{
			Matrix invAtmMat;
			Matrix::invert(&invAtmMat, a->getFrame()->getLTM());
			for(i = 0; i < hier->numNodes; i++){
				invMats[i].flags = 0;
				Matrix::mult(&tmp, &hier->matrices[i], &invAtmMat);
				Matrix::mult(m, &invMats[i], &tmp);
				m++;
			}
		}
	}else{
		for(i = 0; i < skin->numBones; i++){
			m->setIdentity();
			m++;
		}
	}
	// RW matrices have flags in the w slots, the shader uses mat4
	float *f = uniformBones.mats;
	int n = hier ? hier->numNodes : skin->numBones;
	for(i = 0; i < n; i++, f += 16){
		f[3] = 0.0f;
		f[7] = 0.0f;
		f[11] = 0.0f;
		f[15] = 1.0f;
	}
	uniformDirty[UB_BONES] = true;
}

void
skinRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	Material *m;

	uint32 flags = atomic->geometry->flags;
	setWorldMatrix(atomic->getFrame()->getLTM());
	int32 vsBits = lightingCB(atomic);

	setupVertexInput(header);

	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;

	uploadSkinMatrices(atomic);

	while(n--){
		m = inst->material;

		setMaterial(flags, m->color, m->surfaceProps);

		setTexture(0, m->texture);

		rw::SetRenderState(VERTEXALPHA, inst->vertexAlpha || m->color.alpha != 0xFF);

		if((vsBits & VSLIGHT_MASK) == 0){
			if(getAlphaTest())
				skinShader->use();
			else
				skinShader_noAT->use();
		}else{
			if(getAlphaTest())
				skinShader_fullLight->use();
			else
				skinShader_fullLight_noAT->use();
		}

		drawInst(header, inst);
		inst++;
	}
	teardownVertexInput(header);
}

ObjPipeline*
makeSkinPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = skinInstanceCB;
	pipe->uninstanceCB = skinUninstanceCB;
	pipe->renderCB = skinRenderCB;
	pipe->pluginID = ID_SKIN;
	pipe->pluginData = 1;
	return pipe;
}

static void*
skinOpen(void *o, int32, int32)
{
	skinGlobals.pipelines[PLATFORM_GL3] = makeSkinPipeline();
	return o;
}

static void*
skinClose(void *o, int32, int32)
{
	((ObjPipeline*)skinGlobals.pipelines[PLATFORM_GL3])->destroy();
	skinGlobals.pipelines[PLATFORM_GL3] = nil;
	return o;
}

void
initSkin(void)
{
	Driver::registerPlugin(PLATFORM_GL3, 0, ID_SKIN,
	                       skinOpen, skinClose);
}

/*
 * MatFX
 */

void
matfxDefaultRender(InstanceDataHeader *header, InstanceData *inst, int32 vsBits, uint32 flags)
{
	Material *m;
	m = inst->material;

	setMaterial(flags, m->color, m->surfaceProps);

	setTexture(0, m->texture);

	rw::SetRenderState(VERTEXALPHA, inst->vertexAlpha || m->color.alpha != 0xFF);

	if((vsBits & VSLIGHT_MASK) == 0){
		if(getAlphaTest())
			defaultShader->use();
		else
			defaultShader_noAT->use();
	}else{
		if(getAlphaTest())
			defaultShader_fullLight->use();
		else
			defaultShader_fullLight_noAT->use();
	}

	drawInst(header, inst);
}

static RawMatrix normal2texcoord = {
	{ 0.5f,  0.0f, 0.0f }, 0.0f,
	{ 0.0f, -0.5f, 0.0f }, 0.0f,
	{ 0.0f,  0.0f, 1.0f }, 0.0f,
	{ 0.5f,  0.5f, 0.0f }, 1.0f
};

void
uploadEnvMatrix(Frame *frame)
{
	Matrix invMat;
	if(frame == nil)
		frame = engine->currentCamera->getFrame();

	RawMatrix invMtx;
	Matrix::invert(&invMat, frame->getLTM());
	convMatrix(&invMtx, &invMat);
	invMtx.pos.set(0.0f, 0.0f, 0.0f);
	float uscale = fabs(normal2texcoord.right.x);
	normal2texcoord.right.x = MatFX::envMapFlipU ? -uscale : uscale;
	RawMatrix::mult(&uniformDraw.texMatrix, &invMtx, &normal2texcoord);
	uniformDirty[UB_DRAW] = true;
}

void
matfxEnvRender(InstanceDataHeader *header, InstanceData *inst, int32 vsBits, uint32 flags, MatFX::Env *env)
{
	Material *m;
	m = inst->material;

	if(env->tex == nil || env->coefficient == 0.0f){
		matfxDefaultRender(header, inst, vsBits, flags);
		return;
	}

	setTexture(0, m->texture);
	setTexture(1, env->tex);
	uploadEnvMatrix(env->frame);

	setMaterial(flags, m->color, m->surfaceProps);

	uniformDraw.fxparams[0] = env->coefficient;
	uniformDraw.fxparams[1] = env->fbAlpha ? 0.0f : 1.0f;
	uniformDraw.fxparams[2] = uniformDraw.fxparams[3] = 0.0f;

	// This clamps the vertex color below. With it we can achieve both PC and PS2 style matfx
	float c = MatFX::envMapApplyLight ? 0.0f : 1.0f;
	uniformDraw.colorClamp[0] = uniformDraw.colorClamp[1] = c;
	uniformDraw.colorClamp[2] = uniformDraw.colorClamp[3] = c;

	if(MatFX::envMapUseMatColor)
		convColor(&uniformDraw.envColor, &m->color);
	else
		convColor(&uniformDraw.envColor, &MatFX::envMapColor);
	uniformDirty[UB_DRAW] = true;

	rw::SetRenderState(VERTEXALPHA, 1);
	rw::SetRenderState(SRCBLEND, BLENDONE);

	if((vsBits & VSLIGHT_MASK) == 0){
		if(getAlphaTest())
			envShader->use();
		else
			envShader_noAT->use();
	}else{
		if(getAlphaTest())
			envShader_fullLight->use();
		else
			envShader_fullLight_noAT->use();
	}

	drawInst(header, inst);

	rw::SetRenderState(SRCBLEND, BLENDSRCALPHA);
}

void
matfxRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	uint32 flags = atomic->geometry->flags;
	setWorldMatrix(atomic->getFrame()->getLTM());
	int32 vsBits = lightingCB(atomic);

	setupVertexInput(header);

	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;

	while(n--){
		MatFX *matfx = MatFX::get(inst->material);

		if(matfx == nil)
			matfxDefaultRender(header, inst, vsBits, flags);
		else switch(matfx->type){
		case MatFX::ENVMAP:
			matfxEnvRender(header, inst, vsBits, flags, &matfx->fx[0].env);
			break;
		default:
			matfxDefaultRender(header, inst, vsBits, flags);
			break;
		}
		inst++;
	}
	teardownVertexInput(header);
}

ObjPipeline*
makeMatFXPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = matfxRenderCB;
	pipe->pluginID = ID_MATFX;
	pipe->pluginData = 0;
	return pipe;
}

static void*
matfxOpen(void *o, int32, int32)
{
	matFXGlobals.pipelines[PLATFORM_GL3] = makeMatFXPipeline();
	return o;
}

static void*
matfxClose(void *o, int32, int32)
{
	((ObjPipeline*)matFXGlobals.pipelines[PLATFORM_GL3])->destroy();
	matFXGlobals.pipelines[PLATFORM_GL3] = nil;
	return o;
}

void
initMatFX(void)
{
	Driver::registerPlugin(PLATFORM_GL3, 0, ID_MATFX,
	                       matfxOpen, matfxClose);
}

}
}

#endif
