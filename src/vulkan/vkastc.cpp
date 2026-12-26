// librw GL3 platform on Vulkan: ASTC transcoding of textures.
// Textures are uploaded as RGBA8 first. Once all mip levels have been written they are
// encoded to ASTC 4x4 by a low priority worker thread and the image is swapped for the
// ASTC one. Results are kept in a pack file in the cache directory, keyed by a hash of
// the RGBA data, so the next time the texture is loaded it's ASTC right away.
//
// RW_VK_ASTC=0 turns this off. RW_VK_ASTC_ENCODE=1 fills the cache even when the GPU
// has no ASTC (to prepare a cache on a PC).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <string>
#include <vector>
#include <deque>
#include <unordered_map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <unistd.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/resource.h>
#include <sys/syscall.h>
#endif

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"

#ifdef RW_VULKAN

#include "rwvkimpl.h"
#include "vkmaterial.h"
#include "ext/astcenc/astcenc.h"

#define PLUGIN_ID 0

namespace rw {
namespace gl3 {

enum {
	BLOCK = 4,
	MIN_DIM = 8,		// smaller textures aren't worth it
	MAX_QUEUED = 512,	// jobs waiting; more are left for the next run
	PACK_MAGIC = 0x434b5041,	// "APKC"
	PACK_VERSION = 1
};
static const VkFormat ASTC_FORMAT = VK_FORMAT_ASTC_4x4_UNORM_BLOCK;

extern int32 vkLosslessTextures;	// vkraster.cpp
static bool active;	// transcoding at all
static bool testDecode;	// RW_VK_ASTC_TEST: use decoded ASTC in RGBA8 images (for GPUs without ASTC)
static bool apply;	// using ASTC images (GPU supports them)

bool
vkIsAstcFormat(VkFormat f)
{
	return f >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK;
}

bool vkAstcActive(void) { return active; }

static uint32
levelDim(int32 d, int32 level)
{
	d >>= level;
	return d < 1 ? 1 : d;
}

static uint32
astcSize(uint32 w, uint32 h)
{
	return ((w+BLOCK-1)/BLOCK) * ((h+BLOCK-1)/BLOCK) * 16;
}

/*
 * Disk cache: pack file with the data, index file with (hash, offset, size)
 */

struct PackEntry { uint64 offset; uint32 size; };
struct IndexRecord { uint64 hash; uint64 offset; uint32 size; uint32 pad; };

static std::unordered_map<uint64, PackEntry> packIndex;
static FILE *packFile, *indexFile;

static void
openCache(void)
{
	std::string dir = vkCacheDir();
	std::string pack = dir + "/astc4x4.pack", idx = dir + "/astc4x4.idx";
	packFile = fopen(pack.c_str(), "r+b");
	if(packFile == nil)
		packFile = fopen(pack.c_str(), "w+b");
	if(packFile == nil)
		return;
	fseek(packFile, 0, SEEK_END);
	uint64 packSize = ftell(packFile);

	bool valid = false;
	indexFile = fopen(idx.c_str(), "r+b");
	if(indexFile){
		uint32 hdr[2];
		if(fread(hdr, 4, 2, indexFile) == 2 && hdr[0] == PACK_MAGIC && hdr[1] == PACK_VERSION){
			valid = true;
			IndexRecord r;
			while(fread(&r, sizeof(r), 1, indexFile) == 1)
				if(r.offset + r.size <= packSize)
					packIndex[r.hash] = { r.offset, r.size };
		}
	}
	if(!valid){
		// start over
		if(indexFile) fclose(indexFile);
		fclose(packFile);
		packFile = fopen(pack.c_str(), "w+b");
		indexFile = fopen(idx.c_str(), "w+b");
		if(packFile == nil || indexFile == nil){
			if(packFile) fclose(packFile);
			if(indexFile) fclose(indexFile);
			packFile = indexFile = nil;
			return;
		}
		uint32 hdr[2] = { PACK_MAGIC, PACK_VERSION };
		fwrite(hdr, 4, 2, indexFile);
		fflush(indexFile);
		packIndex.clear();
	}
	fseek(indexFile, 0, SEEK_END);
}

static bool
readCached(uint64 hash, std::vector<uint8> *data)
{
	auto it = packIndex.find(hash);
	if(it == packIndex.end() || packFile == nil)
		return false;
	data->resize(it->second.size);
	fseek(packFile, it->second.offset, SEEK_SET);
	return fread(data->data(), 1, data->size(), packFile) == data->size();
}

static void
storeCached(uint64 hash, const std::vector<uint8> &data)
{
	if(packFile == nil || indexFile == nil || packIndex.count(hash))
		return;
	fseek(packFile, 0, SEEK_END);
	IndexRecord r;
	memset(&r, 0, sizeof(r));
	r.hash = hash;
	r.offset = ftell(packFile);
	r.size = data.size();
	if(fwrite(data.data(), 1, data.size(), packFile) != data.size()){
		fflush(packFile);
		return;
	}
	fflush(packFile);
	fwrite(&r, sizeof(r), 1, indexFile);
	fflush(indexFile);
	packIndex[hash] = { r.offset, r.size };
}

/*
 * Encoding
 */

struct Job
{
	uint64 serial;
	VkRasterData *vr;
	uint64 hash;
	int32 width, height, numLevels;
	bool opaque;
	std::vector<std::vector<uint8>> levels;	// RGBA; just level 0 if mips are to be made
	std::vector<uint8> out;	// all levels' ASTC blocks
	bool ok;
};

static std::thread worker;
static std::mutex jobMutex;
static std::condition_variable jobCond;
static std::deque<Job*> jobQueue, doneQueue;
static bool quitWorker;
static astcenc_context *encCtx, *decCtx;

static void
makeMip(const std::vector<uint8> &src, uint32 sw, uint32 sh, std::vector<uint8> *dst, uint32 dw, uint32 dh)
{
	dst->resize(dw*dh*4);
	for(uint32 y = 0; y < dh; y++)
		for(uint32 x = 0; x < dw; x++){
			uint32 x0 = x*2 < sw ? x*2 : sw-1, x1 = x*2+1 < sw ? x*2+1 : sw-1;
			uint32 y0 = y*2 < sh ? y*2 : sh-1, y1 = y*2+1 < sh ? y*2+1 : sh-1;
			for(int c = 0; c < 4; c++)
				(*dst)[(y*dw+x)*4+c] = (src[(y0*sw+x0)*4+c] + src[(y0*sw+x1)*4+c] +
					src[(y1*sw+x0)*4+c] + src[(y1*sw+x1)*4+c] + 2) / 4;
		}
}

static bool
encode(Job *j)
{
	// generate the missing levels
	while((int32)j->levels.size() < j->numLevels){
		int32 l = j->levels.size();
		j->levels.emplace_back();
		makeMip(j->levels[l-1], levelDim(j->width, l-1), levelDim(j->height, l-1),
			&j->levels[l], levelDim(j->width, l), levelDim(j->height, l));
	}
	astcenc_swizzle swz = { ASTCENC_SWZ_R, ASTCENC_SWZ_G, ASTCENC_SWZ_B,
		j->opaque ? ASTCENC_SWZ_1 : ASTCENC_SWZ_A };
	j->out.clear();
	for(int32 l = 0; l < j->numLevels; l++){
		uint32 w = levelDim(j->width, l), h = levelDim(j->height, l);
		size_t off = j->out.size();
		j->out.resize(off + astcSize(w, h));
		void *slice = j->levels[l].data();
		astcenc_image img;
		img.dim_x = w;
		img.dim_y = h;
		img.dim_z = 1;
		img.data_type = ASTCENC_TYPE_U8;
		img.data = &slice;
		astcenc_error e = astcenc_compress_image(encCtx, &img, &swz, j->out.data()+off, astcSize(w, h), 0);
		astcenc_compress_reset(encCtx);
		if(e != ASTCENC_SUCCESS)
			return false;
	}
	j->levels.clear();
	j->levels.shrink_to_fit();
	return true;
}

static void
workerMain(void)
{
	// stay out of the game's way
#ifdef _WIN32
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#else
	setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 15);
#endif
	for(;;){
		Job *j;
		{
			std::unique_lock<std::mutex> lk(jobMutex);
			jobCond.wait(lk, []{ return quitWorker || !jobQueue.empty(); });
			if(quitWorker)
				return;
			j = jobQueue.front();
			jobQueue.pop_front();
		}
		j->ok = encode(j);
		std::lock_guard<std::mutex> lk(jobMutex);
		doneQueue.push_back(j);
	}
}

/*
 * Per texture state
 */

enum State {
	COLLECTING,	// levels being written
	QUEUED,		// waiting for the worker
	TRANSCODED,	// image is ASTC
	DYNAMIC		// written more than once, left alone
};

struct TexState
{
	State state;
	uint64 serial;	// of the current job
	uint64 hash;
	std::vector<std::vector<uint8>> levels;
};

static std::unordered_map<VkRasterData*, TexState> textures;
static uint64 nextSerial = 1;

static uint64
hashLevels(const std::vector<std::vector<uint8>> &levels, int32 w, int32 h, int32 numLevels, bool opaque, bool autogen)
{
	uint64 hsh = 0x9E3779B97F4A7C15ULL ^ ((uint64)w << 40) ^ ((uint64)h << 20) ^ ((uint64)numLevels << 4) ^
		(opaque ? 2 : 0) ^ (autogen ? 1 : 0);
	for(const std::vector<uint8> &l : levels){
		const uint8 *p = l.data();
		size_t n = l.size(), i = 0;
		for(; i + 8 <= n; i += 8){
			uint64 v;
			memcpy(&v, p+i, 8);
			hsh = (hsh ^ v) * 0x100000001B3ULL;
			hsh ^= hsh >> 29;
		}
		for(; i < n; i++)
			hsh = (hsh ^ p[i]) * 0x100000001B3ULL;
		hsh ^= n;
	}
	return hsh ^ (hsh >> 31);
}

static bool decodeLevel(const std::vector<uint8> &data, VkRasterData *vr, int32 level, uint8 *rgba);

static void
useAstc(VkRasterData *vr, const std::vector<uint8> &data)
{
	if(testDecode){
		vkReplaceImage(vr, VK_FORMAT_R8G8B8A8_UNORM);
		std::vector<uint8> rgba;
		for(int32 l = 0; l < vr->numLevels; l++){
			uint32 w = levelDim(vr->width, l), h = levelDim(vr->height, l);
			rgba.resize(w*h*4);
			if(decodeLevel(data, vr, l, rgba.data()))
				vkUploadLevelData(vr, l, rgba.data(), w*h*4);
		}
		return;
	}
	if(vr->format != ASTC_FORMAT)
		vkReplaceImage(vr, ASTC_FORMAT);
	size_t off = 0;
	for(int32 l = 0; l < vr->numLevels; l++){
		uint32 sz = astcSize(levelDim(vr->width, l), levelDim(vr->height, l));
		if(off + sz > data.size())
			break;
		vkUploadLevelData(vr, l, data.data()+off, sz);
		off += sz;
	}
}

void
vkAstcLevelWritten(VkRasterData *vr, int32 level, const uint8 *rgba, int32 w, int32 h, bool autogen)
{
	if(vr->width < MIN_DIM || vr->height < MIN_DIM || vr->format != VK_FORMAT_R8G8B8A8_UNORM)
		return;
	TexState &t = textures[vr];
	if(t.state == DYNAMIC)
		return;
	if(t.state != COLLECTING){
		// written again: not a static texture
		t.state = DYNAMIC;
		t.serial = 0;
		t.levels.clear();
		return;
	}
	if(level != (int32)t.levels.size()){
		t.state = DYNAMIC;
		t.levels.clear();
		return;
	}
	t.levels.emplace_back(rgba, rgba + w*h*4);
	int32 last = autogen ? 0 : vr->numLevels-1;
	if(level < last)
		return;

	t.hash = hashLevels(t.levels, vr->width, vr->height, vr->numLevels, vr->opaque, autogen);
	std::vector<uint8> data;
	if(readCached(t.hash, &data)){
		t.levels.clear();
		if(apply){
			useAstc(vr, data);
			t.state = TRANSCODED;
		}else
			t.state = DYNAMIC;	// nothing to do
		return;
	}
	{
		std::lock_guard<std::mutex> lk(jobMutex);
		if(jobQueue.size() >= MAX_QUEUED){
			t.state = DYNAMIC;
			t.levels.clear();
			return;
		}
		Job *j = new Job;
		j->serial = nextSerial++;
		j->vr = vr;
		j->hash = t.hash;
		j->width = vr->width;
		j->height = vr->height;
		j->numLevels = vr->numLevels;
		j->opaque = vr->opaque;
		j->levels.swap(t.levels);
		j->ok = false;
		t.serial = j->serial;
		t.state = QUEUED;
		jobQueue.push_back(j);
	}
	jobCond.notify_one();
}

/*
 * Direct loading: a texture from the game's files is recognized by its data as stored there, so that
 * a cached one needn't be decompressed, converted and uploaded as RGBA8 first.
 * astc4x4.src has what the conversion made of each: the raster and the pack's entry.
 * RW_VK_ASTC_DIRECT=0 turns this off.
 */

struct SourceRecord
{
	uint64 source, hash;
	int32 width, height, depth, format;
	uint32 hasAlpha, pad;
};
enum { SOURCE_MAGIC = 0x434b5342, SOURCE_VERSION = 1 };	// "BSKC"
static std::unordered_map<uint64, SourceRecord> sources;
static FILE *sourceFile;
extern VkFormat vkNewTextureFormat;	// vkraster.cpp

static bool
directEnabled(void)
{
	static const bool on = getenv("RW_VK_ASTC_DIRECT") == nil || atoi(getenv("RW_VK_ASTC_DIRECT")) != 0;
	return on;
}

static void
openSources(void)
{
	std::string name = std::string(vkCacheDir()) + "/astc4x4.src";
	uint32 hdr[2];
	sourceFile = fopen(name.c_str(), "r+b");
	if(sourceFile && fread(hdr, 4, 2, sourceFile) == 2 && hdr[0] == SOURCE_MAGIC && hdr[1] == SOURCE_VERSION){
		SourceRecord r;
		while(fread(&r, sizeof(r), 1, sourceFile) == 1)
			sources[r.source] = r;
		// after the last whole record
		fseek(sourceFile, 8 + (ftell(sourceFile)-8)/sizeof(r)*sizeof(r), SEEK_SET);
		return;
	}
	if(sourceFile)
		fclose(sourceFile);
	sourceFile = fopen(name.c_str(), "w+b");
	if(sourceFile){
		hdr[0] = SOURCE_MAGIC;
		hdr[1] = SOURCE_VERSION;
		fwrite(hdr, 4, 2, sourceFile);
		fflush(sourceFile);
	}
}

uint64
vkAstcHash(uint64 hsh, const void *data, size_t n)
{
	const uint8 *p = (const uint8*)data;
	size_t i = 0;
	for(; i + 8 <= n; i += 8){
		uint64 v;
		memcpy(&v, p+i, 8);
		hsh = (hsh ^ v) * 0x100000001B3ULL;
		hsh ^= hsh >> 29;
	}
	for(; i < n; i++)
		hsh = (hsh ^ p[i]) * 0x100000001B3ULL;
	return hsh ^ n;
}

bool
vkAstcDirect(void)
{
	return active && directEnabled() && vkLosslessTextures == 0;
}

// The finished texture, if its blocks are cached
Raster*
vkAstcFromSource(uint64 source)
{
	auto it = sources.find(source);
	std::vector<uint8> data;
	if(it == sources.end() || !apply || !readCached(it->second.hash, &data))
		return nil;
	const SourceRecord &r = it->second;
	if(!testDecode)
		vkNewTextureFormat = ASTC_FORMAT;
	Raster *raster = Raster::create(r.width, r.height, r.depth, r.format);
	vkNewTextureFormat = VK_FORMAT_R8G8B8A8_UNORM;
	if(raster == nil)
		return nil;
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	natras->hasAlpha = r.hasAlpha != 0;
	useAstc(natras->vk, data);
	TexState &t = textures[natras->vk];
	t.state = TRANSCODED;
	t.serial = 0;
	t.hash = r.hash;
	return raster;
}

// The conversion made this of the source
void
vkAstcNoteSource(uint64 source, Raster *raster, int32 depth, int32 format)
{
	Gl3Raster *natras = GETGL3RASTEREXT(raster);
	auto it = textures.find(natras->vk);
	if(it == textures.end() || it->second.hash == 0 || sourceFile == nil || sources.count(source))
		return;
	SourceRecord r = { source, it->second.hash, raster->width, raster->height, depth, format, natras->hasAlpha, 0 };
	sources[source] = r;
	fwrite(&r, sizeof(r), 1, sourceFile);
	fflush(sourceFile);
}

void
vkAstcForget(VkRasterData *vr)
{
	if(active)
		textures.erase(vr);
}

// finished jobs: store, and use if the texture is still there
void
vkAstcTick(void)
{
	if(!active)
		return;
	std::deque<Job*> done;
	{
		std::lock_guard<std::mutex> lk(jobMutex);
		done.swap(doneQueue);
	}
	for(Job *j : done){
		if(j->ok){
			storeCached(j->hash, j->out);
			auto it = textures.find(j->vr);
			if(it != textures.end() && it->second.serial == j->serial && it->second.state == QUEUED){
				if(apply){
					useAstc(j->vr, j->out);
					it->second.state = TRANSCODED;
				}else
					it->second.state = DYNAMIC;
			}
		}
		delete j;
	}
}

static bool
decodeBlocks(const uint8 *data, uint32 w, uint32 h, uint8 *rgba)
{
	void *slice = rgba;
	astcenc_image img;
	img.dim_x = w;
	img.dim_y = h;
	img.dim_z = 1;
	img.data_type = ASTCENC_TYPE_U8;
	img.data = &slice;
	astcenc_swizzle swz = { ASTCENC_SWZ_R, ASTCENC_SWZ_G, ASTCENC_SWZ_B, ASTCENC_SWZ_A };
	astcenc_error e = astcenc_decompress_image(decCtx, data, astcSize(w, h), &img, &swz, 0);
	astcenc_decompress_reset(decCtx);
	return e == ASTCENC_SUCCESS;
}

static bool
decodeLevel(const std::vector<uint8> &data, VkRasterData *vr, int32 level, uint8 *rgba)
{
	size_t off = 0;
	for(int32 l = 0; l < level; l++)
		off += astcSize(levelDim(vr->width, l), levelDim(vr->height, l));
	uint32 w = levelDim(vr->width, level), h = levelDim(vr->height, level);
	if(off + astcSize(w, h) > data.size())
		return false;
	return decodeBlocks(data.data()+off, w, h, rgba);
}

bool vkAstcTakesDxt(void) { return apply; }

VkFormat
vkAstcDxtFormat(void)
{
	return testDecode ? VK_FORMAT_R8G8B8A8_UNORM : ASTC_FORMAT;
}

void
vkAstcUploadDxt(VkRasterData *vr, int32 level, VkFormat dxt, int32 w, int32 h, const uint8 *data, uint32 size)
{
	// the host formats of vkmaterial.h
	uint32 f = dxt == VK_FORMAT_BC1_RGB_UNORM_BLOCK ? 7 : dxt == VK_FORMAT_BC1_RGBA_UNORM_BLOCK ? 8 :
		dxt == VK_FORMAT_BC2_UNORM_BLOCK ? 9 : 10;
	std::vector<uint8> out(astcSize(w, h));
	if(!rwvkAstc(f, w, h, data, size, out.data(), out.size())){
		fprintf(stderr, "librw vulkan: can't convert a %dx%d DXT level\n", w, h);
		return;
	}
	if(testDecode){
		std::vector<uint8> rgba(w*h*4);
		w = levelDim(vr->width, level);
		h = levelDim(vr->height, level);
		if(decodeBlocks(out.data(), w, h, rgba.data()))
			vkUploadLevelData(vr, level, rgba.data(), w*h*4);
	}else
		vkUploadLevelData(vr, level, out.data(), out.size());
}

bool
vkAstcReadLevel(VkRasterData *vr, int32 level, uint8 *rgba)
{
	auto it = textures.find(vr);
	std::vector<uint8> data;
	if(it == textures.end() || !readCached(it->second.hash, &data))
		return false;
	return decodeLevel(data, vr, level, rgba);
}

bool
vkAstcRevert(VkRasterData *vr)
{
	auto it = textures.find(vr);
	std::vector<uint8> data;
	bool ok = it != textures.end() && readCached(it->second.hash, &data);
	vkReplaceImage(vr, VK_FORMAT_R8G8B8A8_UNORM);
	if(it != textures.end()){
		it->second.state = DYNAMIC;
		it->second.serial = 0;
	}
	if(!ok)
		return false;
	std::vector<uint8> rgba;
	for(int32 l = 0; l < vr->numLevels; l++){
		uint32 w = levelDim(vr->width, l), h = levelDim(vr->height, l);
		rgba.resize(w*h*4);
		if(!decodeLevel(data, vr, l, rgba.data()))
			return false;
		vkUploadLevelData(vr, l, rgba.data(), w*h*4);
	}
	return true;
}

void
vkAstcInit(void)
{
	const char *e = getenv("RW_VK_ASTC");
	if(e && atoi(e) == 0)
		return;
	VkFormatProperties fp;
	vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, ASTC_FORMAT, &fp);
	VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
		VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
	apply = vkGlobals.features.textureCompressionASTC_LDR &&
		(fp.optimalTilingFeatures & need) == need;
	const char *enc = getenv("RW_VK_ASTC_ENCODE");
	const char *test = getenv("RW_VK_ASTC_TEST");
	if(!apply && test && atoi(test))
		apply = testDecode = true;
	active = apply || (enc && atoi(enc));
	if(!active)
		return;

	astcenc_config cfg;
	if(astcenc_config_init(ASTCENC_PRF_LDR, BLOCK, BLOCK, 1, ASTCENC_PRE_FAST, 0, &cfg) != ASTCENC_SUCCESS ||
	   astcenc_context_alloc(&cfg, 1, &encCtx, nil) != ASTCENC_SUCCESS){
		fprintf(stderr, "librw vulkan: can't init ASTC encoder\n");
		active = apply = false;
		return;
	}
	astcenc_config dcfg;
	astcenc_config_init(ASTCENC_PRF_LDR, BLOCK, BLOCK, 1, ASTCENC_PRE_FAST, ASTCENC_FLG_DECOMPRESS_ONLY, &dcfg);
	astcenc_context_alloc(&dcfg, 1, &decCtx, nil);
	openCache();
	openSources();
	quitWorker = false;
	worker = std::thread(workerMain);
	if(getenv("RW_VK_VERBOSE"))
		fprintf(stderr, "librw vulkan: ASTC %s, %d textures cached\n",
			apply ? "on" : "encode only", (int)packIndex.size());
}

void
vkAstcShutdown(void)
{
	if(!active)
		return;
	{
		std::lock_guard<std::mutex> lk(jobMutex);
		quitWorker = true;
	}
	jobCond.notify_one();
	worker.join();
	// keep what's done, drop the rest
	apply = false;
	vkAstcTick();
	for(Job *j : jobQueue)
		delete j;
	jobQueue.clear();
	textures.clear();
	if(packFile) fclose(packFile);
	if(indexFile) fclose(indexFile);
	if(sourceFile) fclose(sourceFile);
	packFile = indexFile = sourceFile = nil;
	packIndex.clear();
	sources.clear();
	astcenc_context_free(encCtx);
	astcenc_context_free(decCtx);
	encCtx = decCtx = nil;
	active = apply = false;
}

}
}

#endif
