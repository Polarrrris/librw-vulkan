// librw GL3 platform on Vulkan: the GL3 shader interface.
// Uniform registry, and GLSL shaders written for the GL3 backend compiled at runtime
// with glslang. The default block of such a shader becomes one uniform block
// (set 0, binding UB_GENERIC) which is packed from the registry for every draw.
// Samplers tex0/tex1 go to sets 1/2 like in the built-in shaders.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <string>
#include <vector>
#include <sys/stat.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#ifdef RW_VULKAN

#include "rwvkimpl.h"

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <glslang/SPIRV/GlslangToSpv.h>

#define PLUGIN_ID 0

namespace rw {
namespace gl3 {

// Same interface as the GL shaders: header_vs.inc/header_fs.inc are the GL headers.
const char *shaderDecl =
"#version 450\n"
"#define VSIN(index) layout(location = index) in\n"
"#define VSOUT out\n"
"#define FSIN in\n"
"#define FRAGCOLOR(c) (fragColor = c)\n";

#include "../gl/shaders/header_vs.inc"
#include "../gl/shaders/header_fs.inc"

int32 u_matColor = -1;
int32 u_surfProps = -1;

/*
 * Uniform registry
 */

UniformRegistry uniformRegistry;
static uint32 uniCap[MAX_UNIFORMS];	// bytes of storage at Uniform::data
static int8 uniBlock[MAX_UNIFORMS];	// UB_* the data lives in, or -1 for our own storage

static uint32
slotSize(UniformType type)
{
	return type == UNIFORM_MAT4 ? 64 : 16;
}

int32
findUniform(const char *name)
{
	for(int32 i = 0; i < uniformRegistry.numUniforms; i++)
		if(strcmp(name, uniformRegistry.uniforms[i].name) == 0)
			return i;
	return -1;
}

int32
registerUniform(const char *name, UniformType type, int32 num)
{
	int32 i = findUniform(name);
	if(i >= 0)
		return i;
	if(uniformRegistry.numUniforms >= MAX_UNIFORMS){
		fprintf(stderr, "librw vulkan: too many uniforms (%s)\n", name);
		return -1;
	}
	i = uniformRegistry.numUniforms++;
	Uniform *u = &uniformRegistry.uniforms[i];
	u->name = strdup(name);
	u->type = type;
	u->serialNum = 0;
	u->num = num < 1 ? 1 : num;
	u->data = nil;
	uniCap[i] = 0;
	uniBlock[i] = -1;
	return i;
}

// a uniform whose data is a field of one of the built-in uniform blocks
static int32
registerBuiltin(const char *name, UniformType type, int32 num, void *data, int8 block)
{
	int32 i = registerUniform(name, type, num);
	if(i < 0)
		return i;
	Uniform *u = &uniformRegistry.uniforms[i];
	if(uniBlock[i] < 0 && u->data)
		free(u->data);
	u->type = type;
	u->num = num;
	u->data = data;
	uniCap[i] = num*slotSize(type);
	uniBlock[i] = block;
	return i;
}

int32
findBlock(const char *name)
{
	for(int32 i = 0; i < uniformRegistry.numBlocks; i++)
		if(strcmp(name, uniformRegistry.blockNames[i]) == 0)
			return i;
	return -1;
}

int32
registerBlock(const char *name)
{
	int32 i = findBlock(name);
	if(i >= 0)
		return i;
	if(uniformRegistry.numBlocks >= MAX_BLOCKS)
		return -1;
	i = uniformRegistry.numBlocks++;
	uniformRegistry.blockNames[i] = strdup(name);
	return i;
}

static uint8*
uniformStorage(int32 id, uint32 size)
{
	Uniform *u = &uniformRegistry.uniforms[id];
	if(uniBlock[id] >= 0 || size <= uniCap[id])
		return (uint8*)u->data;
	uint8 *d = (uint8*)malloc(size);
	memset(d, 0, size);
	if(u->data){
		memcpy(d, u->data, uniCap[id]);
		free(u->data);
	}
	u->data = d;
	uniCap[id] = size;
	return d;
}

void
setUniform(int32 id, void *data)
{
	if(id < 0 || id >= uniformRegistry.numUniforms)
		return;
	Uniform *u = &uniformRegistry.uniforms[id];
	uint32 size = u->num*slotSize(u->type);
	uint8 *dst = uniformStorage(id, size);
	if(size > uniCap[id]) size = uniCap[id];
	if(uniBlock[id] < 0 && u->serialNum != 0 && memcmp(dst, data, size) == 0)
		return;		// the draw can keep the block of the one before, see flushUniforms
	memcpy(dst, data, size);
	u->serialNum++;
	if(uniBlock[id] >= 0)
		uniformDirty[uniBlock[id]] = true;
}

// uniforms of runtime compiled shaders are packed at draw time
void
flushUniforms(void)
{
}

static void
writeUniform(int32 location, int32 count, int32 components, const void *v)
{
	if(location < 0 || location >= uniformRegistry.numUniforms || count <= 0)
		return;
	uint32 slot = components == 16 ? 64 : 16;
	uint8 *dst = uniformStorage(location, count*slot);
	int32 n = uniCap[location]/slot;
	if(count > n) count = n;
	for(int32 i = 0; i < count; i++)
		memcpy(dst + i*slot, (const uint8*)v + i*components*4, components*4);
	uniformRegistry.uniforms[location].serialNum++;
	if(uniBlock[location] >= 0)
		uniformDirty[uniBlock[location]] = true;
}

void vkUniformv(int32 location, int32 count, int32 components, const float32 *v) { writeUniform(location, count, components, v); }
void vkUniformiv(int32 location, int32 count, int32 components, const int32 *v) { writeUniform(location, count, components, v); }

void
vkRegisterBuiltinUniforms(void)
{
	registerBuiltin("u_proj", UNIFORM_MAT4, 1, uniformScene.proj, UB_SCENE);
	registerBuiltin("u_view", UNIFORM_MAT4, 1, uniformScene.view, UB_SCENE);

	registerBuiltin("u_world", UNIFORM_MAT4, 1, &uniformObject.world, UB_OBJECT);
	registerBuiltin("u_ambLight", UNIFORM_VEC4, 1, &uniformObject.ambLight, UB_OBJECT);
	registerBuiltin("u_lightParams", UNIFORM_VEC4, VK_MAX_LIGHTS, uniformObject.lightParams, UB_OBJECT);
	registerBuiltin("u_lightPosition", UNIFORM_VEC4, VK_MAX_LIGHTS, uniformObject.lightPosition, UB_OBJECT);
	registerBuiltin("u_lightDirection", UNIFORM_VEC4, VK_MAX_LIGHTS, uniformObject.lightDirection, UB_OBJECT);
	registerBuiltin("u_lightColor", UNIFORM_VEC4, VK_MAX_LIGHTS, uniformObject.lightColor, UB_OBJECT);

	registerBuiltin("u_alphaRef", UNIFORM_VEC4, 1, uniformDraw.alphaRef, UB_DRAW);
	registerBuiltin("u_fogData", UNIFORM_VEC4, 1, uniformDraw.fogData, UB_DRAW);
	registerBuiltin("u_fogColor", UNIFORM_VEC4, 1, &uniformDraw.fogColor, UB_DRAW);
	u_matColor = registerBuiltin("u_matColor", UNIFORM_VEC4, 1, &uniformDraw.matColor, UB_DRAW);
	u_surfProps = registerBuiltin("u_surfProps", UNIFORM_VEC4, 1, uniformDraw.surfProps, UB_DRAW);
	registerBuiltin("u_xform", UNIFORM_VEC4, 1, uniformDraw.xform, UB_DRAW);
	registerBuiltin("u_texMatrix", UNIFORM_MAT4, 1, &uniformDraw.texMatrix, UB_DRAW);
	registerBuiltin("u_fxparams", UNIFORM_VEC4, 1, uniformDraw.fxparams, UB_DRAW);
	registerBuiltin("u_colorClamp", UNIFORM_VEC4, 1, uniformDraw.colorClamp, UB_DRAW);
	registerBuiltin("u_envColor", UNIFORM_VEC4, 1, &uniformDraw.envColor, UB_DRAW);

	registerBuiltin("u_boneMatrices", UNIFORM_MAT4, 64, uniformBones.mats, UB_BONES);
}

/*
 * Packing
 */

void
vkResolveShaderUniforms(Shader *sh)
{
	VkShaderData *sd = sh->vk;
	for(int32 i = 0; i < MAX_UNIFORMS; i++)
		sh->uniformLocations[i] = -1;
	for(GenericEntry &e : sd->entries){
		e.reg = findUniform(e.name);
		if(e.reg >= 0)
			sh->uniformLocations[e.reg] = e.reg;
	}
	sh->numUniforms = uniformRegistry.numUniforms;
	sd->resolvedUniforms = uniformRegistry.numUniforms;
}

// another number whenever one of the shader's uniforms was changed: serial numbers only grow.
// The engine writes its own (alpha reference, fog, matrices ..) into their blocks without a number, so those count
// by block: blockWrites is how often the block went to the card, a dirty one goes with this draw
uint32
vkGenericSerial(VkShaderData *sd, const uint32 *blockWrites)
{
	uint32 sum = 0, blocks = 0;
	for(GenericEntry &e : sd->entries)
		if(e.reg >= 0){
			sum += uniformRegistry.uniforms[e.reg].serialNum;
			if(uniBlock[e.reg] >= 0)
				blocks |= 1<<uniBlock[e.reg];
		}
	for(int i = 0; i < UB_NUM; i++)
		if(blocks & 1<<i)
			sum += blockWrites[i] + (uniformDirty[i] ? 1 : 0);
	return sum;
}

void
vkPackGenericUniforms(VkShaderData *sd, uint8 *out)
{
	// put together in normal memory: out may be on the card, where every write is slow
	static std::vector<uint8> block;
	if(block.size() < sd->blockSize)
		block.resize(sd->blockSize);
	uint8 *dst = block.data();
	memset(dst, 0, sd->blockSize);
	for(GenericEntry &e : sd->entries){
		if(e.reg < 0)
			continue;
		Uniform *u = &uniformRegistry.uniforms[e.reg];
		if(u->data == nil)
			continue;
		uint32 slot = e.elemSize == 64 ? 64 : 16;
		uint32 n = uniCap[e.reg]/slot;
		if(n > e.count) n = e.count;
		uint32 sz = e.elemSize < slot ? e.elemSize : slot;
		uint32 stride = e.stride ? e.stride : slot;
		if(stride == slot && sz == slot){	// without gaps: all at once, this runs for every draw
			memcpy(dst + e.offset, u->data, n*slot);
			continue;
		}
		for(uint32 i = 0; i < n; i++)
			memcpy(dst + e.offset + i*stride, (uint8*)u->data + i*slot, sz);
	}
	memcpy(out, dst, sd->blockSize);
}

/*
 * Compilation
 */

struct CompiledShader
{
	std::vector<uint32> vs, fs;
	uint32 inputMask;
	int32 numTexStages;
	uint32 blockSize;
	std::vector<GenericEntry> entries;
};

static bool glslangReady;

void
vkShutdownShaderCompiler(void)
{
	if(glslangReady){
		glslang::FinalizeProcess();
		glslangReady = false;
	}
}

static uint32
glTypeSize(int type)
{
	switch(type){
	case 0x1406: case 0x1404: case 0x1405: case 0x8B56: return 4;	// float, int, uint, bool
	case 0x8B50: case 0x8B53: case 0x8DC6: return 8;	// vec2
	case 0x8B51: case 0x8B54: case 0x8DC7: return 12;	// vec3
	case 0x8B52: case 0x8B55: case 0x8DC8: return 16;	// vec4
	case 0x8B5C: return 64;	// mat4
	}
	return 0;
}

// Point the samplers called texN at set 1+N binding 0
static bool
patchSamplers(std::vector<uint32> &spv, int32 *numTexStages)
{
	if(spv.size() < 5)
		return false;
	std::vector<std::pair<uint32, int>> texIds;
	for(size_t i = 5; i < spv.size();){
		uint32 op = spv[i] & 0xFFFF, len = spv[i] >> 16;
		if(len == 0) return false;
		if(op == 5 && len >= 3){	// OpName
			const char *name = (const char*)&spv[i+2];
			if(name[0] == 't' && name[1] == 'e' && name[2] == 'x' &&
			   name[3] >= '0' && name[3] <= '9' && name[4] == '\0')
				texIds.push_back({ spv[i+1], name[3]-'0' });
		}
		i += len;
	}
	for(size_t i = 5; i < spv.size();){
		uint32 op = spv[i] & 0xFFFF, len = spv[i] >> 16;
		if(op == 71 && len == 4){	// OpDecorate target decoration literal
			for(auto &t : texIds)
				if(spv[i+1] == t.first){
					if(spv[i+2] == 34)	// DescriptorSet
						spv[i+3] = 1 + t.second;
					else if(spv[i+2] == 33)	// Binding
						spv[i+3] = 0;
					if(t.second+1 > *numTexStages)
						*numTexStages = t.second+1;
				}
		}
		i += len;
	}
	return true;
}

static bool
compile(const std::string &vsrc, const std::string &fsrc, CompiledShader *out)
{
	if(!glslangReady){
		glslang::InitializeProcess();
		glslangReady = true;
	}
	glslang::TShader vs(EShLangVertex), fs(EShLangFragment);
	const char *vp = vsrc.c_str(), *fp = fsrc.c_str();
	vs.setStrings(&vp, 1);
	fs.setStrings(&fp, 1);
	for(glslang::TShader *s : { &vs, &fs }){
		s->setEnvInput(glslang::EShSourceGlsl, s == &vs ? EShLangVertex : EShLangFragment, glslang::EShClientVulkan, 100);
		s->setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_0);
		s->setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_0);
		s->setEnvInputVulkanRulesRelaxed();
		s->setGlobalUniformBlockName("rwGlobals");
		s->setGlobalUniformSet(0);
		s->setGlobalUniformBinding(UB_GENERIC);
		s->setAutoMapBindings(true);
		s->setAutoMapLocations(true);
		if(!s->parse(GetDefaultResources(), 100, false, EShMsgDefault)){
			fprintf(stderr, "librw vulkan: %s shader:\n%s\n", s == &vs ? "vertex" : "fragment", s->getInfoLog());
			return false;
		}
	}
	glslang::TProgram prog;
	prog.addShader(&vs);
	prog.addShader(&fs);
	if(!prog.link(EShMsgDefault) || !prog.mapIO()){
		fprintf(stderr, "librw vulkan: shader link:\n%s\n", prog.getInfoLog());
		return false;
	}
	// all inputs, also unused ones: the SPIR-V still declares them, and a location without an
	// attribute reads an undefined descriptor (Mali: DATA_INVALID_FAULT, device lost)
	prog.buildReflection(EShReflectionDefault | EShReflectionSeparateBuffers | EShReflectionAllBlockVariables |
		EShReflectionAllIOVariables);

	int globals = -1;
	out->blockSize = 0;
	for(int i = 0; i < prog.getNumUniformBlocks(); i++){
		const glslang::TObjectReflection &b = prog.getUniformBlock(i);
		if(b.name == "rwGlobals"){
			globals = i;
			out->blockSize = b.size;
		}else
			fprintf(stderr, "librw vulkan: uniform block %s not supported\n", b.name.c_str());
	}
	if(out->blockSize > VK_GENERIC_UBO_RANGE){
		fprintf(stderr, "librw vulkan: shader uniforms too big (%u bytes)\n", out->blockSize);
		return false;
	}
	out->entries.clear();
	for(int i = 0; i < prog.getNumUniformVariables(); i++){
		const glslang::TObjectReflection &u = prog.getUniform(i);
		if(globals < 0 || u.index != globals)
			continue;
		GenericEntry e;
		memset(&e, 0, sizeof(e));
		std::string name = u.name;
		size_t br = name.find('[');
		if(br != std::string::npos)
			name.resize(br);
		if(name.find('.') != std::string::npos || name.size() >= sizeof(e.name)){
			fprintf(stderr, "librw vulkan: uniform %s not supported\n", u.name.c_str());
			continue;
		}
		strcpy(e.name, name.c_str());
		e.reg = -1;
		e.offset = u.offset;
		e.count = u.size > 0 ? u.size : 1;
		e.stride = u.arrayStride > 0 ? u.arrayStride : 0;
		e.elemSize = glTypeSize(u.glDefineType);
		if(e.elemSize == 0){
			fprintf(stderr, "librw vulkan: uniform %s has unsupported type %x\n", u.name.c_str(), u.glDefineType);
			continue;
		}
		out->entries.push_back(e);
	}
	out->inputMask = 0;
	for(int i = 0; i < prog.getNumPipeInputs(); i++){
		const glslang::TObjectReflection &a = prog.getPipeInput(i);
		int loc = a.layoutLocation();
		if((a.stages & EShLangVertexMask) && loc >= 0 && loc < 32)
			out->inputMask |= 1u << loc;
	}

	glslang::SpvOptions opt;
	opt.disableOptimizer = false;
	out->vs.clear();
	out->fs.clear();
	glslang::GlslangToSpv(*prog.getIntermediate(EShLangVertex), out->vs, &opt);
	glslang::GlslangToSpv(*prog.getIntermediate(EShLangFragment), out->fs, &opt);
	out->numTexStages = 0;
	if(!patchSamplers(out->vs, &out->numTexStages) || !patchSamplers(out->fs, &out->numTexStages))
		return false;
	if(out->numTexStages > 2){
		fprintf(stderr, "librw vulkan: shaders can only use tex0 and tex1\n");
		return false;
	}
	return true;
}

/*
 * SPIR-V cache on disk
 */

enum { CACHE_MAGIC = 0x53564b52, CACHE_VERSION = 2 };	// "RKVS"

static uint64
hashSource(const std::string &vs, const std::string &fs)
{
	uint64 h = 0xcbf29ce484222325ULL;
	auto add = [&h](const char *p, size_t n){
		for(size_t i = 0; i < n; i++){
			h ^= (uint8)p[i];
			h *= 0x100000001b3ULL;
		}
	};
	add(vs.c_str(), vs.size()+1);
	add(fs.c_str(), fs.size()+1);
	char ver[32];
	snprintf(ver, sizeof(ver), "%d.%d", CACHE_VERSION, (int)UB_GENERIC);
	add(ver, strlen(ver));
	return h;
}

const char*
vkCacheDir(void)
{
	static bool made;
	const char *d = getenv("RW_VK_CACHE_DIR");
	if(d == nil)
		d = "vkcache";
	if(!made){
#ifdef _WIN32
		mkdir(d);
#else
		mkdir(d, 0755);
#endif
		made = true;
	}
	return d;
}

static std::string
cacheDir(void)
{
	return vkCacheDir();
}

static std::string
cachePath(uint64 hash)
{
	char name[32];
	snprintf(name, sizeof(name), "/%016llx.spv", (unsigned long long)hash);
	return cacheDir() + name;
}

static bool
loadCached(uint64 hash, CompiledShader *out)
{
	FILE *f = fopen(cachePath(hash).c_str(), "rb");
	if(f == nil)
		return false;
	uint32 hdr[8];
	bool ok = false;
	if(fread(hdr, 4, 8, f) == 8 && hdr[0] == CACHE_MAGIC && hdr[1] == CACHE_VERSION &&
	   hdr[2] == (uint32)hash && hdr[3] == (uint32)(hash>>32) && hdr[7] < 4096){
		out->inputMask = hdr[4];
		out->numTexStages = hdr[5] & 0xFF;
		out->blockSize = hdr[6];
		uint32 nv, nf;
		out->entries.resize(hdr[7]);
		ok = out->entries.empty() || fread(out->entries.data(), sizeof(GenericEntry), hdr[7], f) == hdr[7];
		ok = ok && fread(&nv, 4, 1, f) == 1 && fread(&nf, 4, 1, f) == 1 && nv < (1<<22) && nf < (1<<22);
		if(ok){
			out->vs.resize(nv);
			out->fs.resize(nf);
			ok = fread(out->vs.data(), 4, nv, f) == nv && fread(out->fs.data(), 4, nf, f) == nf;
		}
		for(GenericEntry &e : out->entries){
			e.name[sizeof(e.name)-1] = '\0';
			e.reg = -1;
		}
	}
	fclose(f);
	return ok;
}

static void
storeCached(uint64 hash, CompiledShader *c)
{
	std::string path = cachePath(hash);
	std::string tmp = path + ".tmp";
	FILE *f = fopen(tmp.c_str(), "wb");
	if(f == nil)
		return;
	uint32 hdr[8] = { CACHE_MAGIC, CACHE_VERSION, (uint32)hash, (uint32)(hash>>32),
		c->inputMask, (uint32)c->numTexStages, c->blockSize, (uint32)c->entries.size() };
	uint32 nv = c->vs.size(), nf = c->fs.size();
	bool ok = fwrite(hdr, 4, 8, f) == 8;
	if(!c->entries.empty())
		ok = ok && fwrite(c->entries.data(), sizeof(GenericEntry), c->entries.size(), f) == c->entries.size();
	ok = ok && fwrite(&nv, 4, 1, f) == 1 && fwrite(&nf, 4, 1, f) == 1;
	ok = ok && fwrite(c->vs.data(), 4, nv, f) == nv && fwrite(c->fs.data(), 4, nf, f) == nf;
	ok = fclose(f) == 0 && ok;
	if(ok)
		rename(tmp.c_str(), path.c_str());
	else
		remove(tmp.c_str());
}

/*
 * Shader
 */

// GL clip space has z in [-w,w], Vulkan [0,w]: wrap main() like the built-in shaders' FIXCLIP
static std::string
buildSource(const char **src, bool vertex)
{
	std::string s;
	for(int i = 0; src[i]; i++){
		s += src[i];
		if(i == 0)
			s += "\n#define main rwUserMain\n";
		s += "\n";
	}
	s += "#undef main\nvoid main(void)\n{\n\trwUserMain();\n";
	if(vertex)
		s += "\tgl_Position.z = (gl_Position.z + gl_Position.w)*0.5;\n";
	s += "}\n";
	return s;
}

// The bone indices are integers in the vertex data (R8G8B8A8_UINT), but the GL header declares them as vec4 for
// glVertexAttribPointer. A shader that uses them gets the type of the data; the source of all others stays as it is
// and with it their hash (shader cache, pipeline lists). Returns whether the input is an integer one; unused: it is the
// header's vec4 and nothing reads it. Games with inputs of their own (other names, other types at this location) have neither.
static bool
declareIndices(std::string *vs, bool *unused)
{
	const std::string name = "in_indices";
	*unused = false;
	size_t decl = vs->find(name);
	if(decl == std::string::npos)
		return false;
	size_t end = decl;
	while(end > 0 && (*vs)[end-1] <= ' ') end--;
	if(end >= 5 && vs->compare(end-5, 5, "uvec4") == 0)
		return true;
	if(end < 4 || vs->compare(end-4, 4, "vec4") != 0)
		return false;
	if(vs->find(name, decl + name.size()) == std::string::npos){
		*unused = true;
		return false;
	}
	vs->insert(end-4, "u");
	return true;
}

static VkShaderModule
makeModule(const std::vector<uint32> &code)
{
	VkShaderModuleCreateInfo ci = {};
	ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	ci.codeSize = code.size()*4;
	ci.pCode = code.data();
	VkShaderModule m;
	VKCHECK(vkCreateShaderModule(vkGlobals.device, &ci, nil, &m));
	return m;
}

Shader*
Shader::create(const char **vsrc, const char **fsrc)
{
	std::string vs = buildSource(vsrc, true);
	std::string fs = buildSource(fsrc, false);
	bool unusedIndices;
	bool intIndices = declareIndices(&vs, &unusedIndices);
	uint64 hash = hashSource(vs, fs);
	CompiledShader c;
	if(!loadCached(hash, &c)){
		if(!compile(vs, fs, &c))
			return nil;
		storeCached(hash, &c);
	}

	VkShaderData *sd = new VkShaderData;
	sd->vs = makeModule(c.vs);
	sd->fs = makeModule(c.fs);
	sd->inputMask = c.inputMask;
	sd->numTexStages = c.numTexStages < 1 ? 1 : c.numTexStages;
	sd->generic = true;
	sd->intIndices = intIndices;
	sd->unusedIndices = unusedIndices;
	sd->blockSize = c.blockSize;
	sd->entries = c.entries;
	sd->resolvedUniforms = -1;
	sd->hash = hash;
	if(vkAllocShaderId(sd) < 0){
		fprintf(stderr, "librw vulkan: too many shaders\n");
		vkDestroyShaderModule(vkGlobals.device, sd->vs, nil);
		vkDestroyShaderModule(vkGlobals.device, sd->fs, nil);
		delete sd;
		return nil;
	}

	Shader *sh = rwNewT(Shader, 1, MEMDUR_EVENT | ID_DRIVER);
	memset(sh, 0, sizeof(*sh));
	sh->program = sd->id;
	sh->uniformLocations = rwNewT(int32, MAX_UNIFORMS, MEMDUR_EVENT | ID_DRIVER);
	sh->serialNums = rwNewT(uint32, MAX_UNIFORMS, MEMDUR_EVENT | ID_DRIVER);
	memset(sh->serialNums, 0, MAX_UNIFORMS*sizeof(uint32));
	sh->vk = sd;
	sd->shader = sh;
	vkResolveShaderUniforms(sh);
	vkPrewarmPipelines(sd);
	return sh;
}

void
Shader::destroy(void)
{
	VkShaderData *sd = this->vk;
	if(currentShader == this)
		currentShader = defaultShader;
	if(im2dOverrideShader == this)
		im2dOverrideShader = nil;
	vkDestroyPipelinesOfShader(sd->id);
	vkFreeShaderId(sd->id);
	vkDestroyShaderModule(vkGlobals.device, sd->vs, nil);
	vkDestroyShaderModule(vkGlobals.device, sd->fs, nil);
	delete sd;
	rwFree(this->uniformLocations);
	rwFree(this->serialNums);
	rwFree(this);
}

}
}

#endif
