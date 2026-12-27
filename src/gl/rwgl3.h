#ifdef RW_GL3
#ifndef RW_VULKAN
#include "glad/glad.h"
#endif
#ifdef LIBRW_SDL2
#include <SDL.h>
#elif defined(LIBRW_SDL3)
#include <SDL3/SDL.h>
#elif defined(LIBRW_GLFW)
#include <GLFW/glfw3.h>
#else
// sane fallback
#define LIBRW_GLFW
#include <GLFW/glfw3.h>
#endif
#endif

namespace rw {

#ifdef RW_GL3
struct EngineOpenParams
{
#ifdef LIBRW_SDL2
	SDL_Window **window;
	bool32 fullscreen;
#elif defined(LIBRW_SDL3)
	SDL_Window **window;
	bool32 fullscreen;
#elif defined(LIBRW_GLFW)
	GLFWwindow **window;
#else
    not implemented
#endif
	int width, height;
	const char *windowtitle;
};
#endif

namespace gl3 {

void registerPlatformPlugins(void);

extern Device renderdevice;

// arguments to glVertexAttribPointer basically
struct AttribDesc
{
	uint32 index;
	int32  type;
	bool32 normalized;
	int32  size;
	uint32 stride;
	uint32 offset;
};

enum AttribIndices
{
	ATTRIB_POS = 0,
	ATTRIB_NORMAL,
	ATTRIB_COLOR,
	ATTRIB_WEIGHTS,
	ATTRIB_INDICES,
	ATTRIB_TEXCOORDS0,
	ATTRIB_TEXCOORDS1,
	ATTRIB_TEXCOORDS2,
	ATTRIB_TEXCOORDS3,
	ATTRIB_TEXCOORDS4,
	ATTRIB_TEXCOORDS5,
	ATTRIB_TEXCOORDS6,
	ATTRIB_TEXCOORDS7,
};

// default uniform indices
extern int32 u_matColor;
extern int32 u_surfProps;

struct InstanceData
{
	uint32    numIndex;
	uint32    minVert;	// not used for rendering
	int32     numVertices;	//
	Material *material;
	bool32    vertexAlpha;
	uint32    program;
	uint32    offset;
};

struct InstanceDataHeader : rw::InstanceDataHeader
{
	uint32      serialNumber;
	uint32      numMeshes;
	uint16     *indexBuffer;
	uint32      primType;
	uint8      *vertexBuffer;
	int32       numAttribs;
	AttribDesc *attribDesc;
	uint32      totalNumIndex;
	uint32      totalNumVertex;

	uint32      ibo;
	uint32      vbo;		// or 2?
#ifdef RW_VULKAN
	struct VkGeoBuffers *vk;	// GPU buffers, see vulkan/rwvkimpl.h
#endif
#ifdef RW_GL_USE_VAOS
	uint32      vao;
#endif

	InstanceData *inst;
};

#ifdef RW_GL3

struct Shader;

extern Shader *defaultShader, *defaultShader_noAT;
extern Shader *defaultShader_fullLight, *defaultShader_fullLight_noAT;

struct Im3DVertex
{
	V3d     position;
	V3d     normal;		// librw extension
	uint8   r, g, b, a;
	float32 u, v;

	void setX(float32 x) { this->position.x = x; }
	void setY(float32 y) { this->position.y = y; }
	void setZ(float32 z) { this->position.z = z; }
	void setNormalX(float32 x) { this->normal.x = x; }
	void setNormalY(float32 y) { this->normal.y = y; }
	void setNormalZ(float32 z) { this->normal.z = z; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a) {
		this->r = r; this->g = g; this->b = b; this->a = a; }
	void setU(float32 u) { this->u = u; }
	void setV(float32 v) { this->v = v; }

	float getX(void) { return this->position.x; }
	float getY(void) { return this->position.y; }
	float getZ(void) { return this->position.z; }
	float getNormalX(void) { return this->normal.x; }
	float getNormalY(void) { return this->normal.y; }
	float getNormalZ(void) { return this->normal.z; }
	RGBA getColor(void) { return makeRGBA(this->r, this->g, this->b, this->a); }
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};
extern RGBA im3dMaterialColor;
extern SurfaceProperties im3dSurfaceProps;

struct Im2DVertex
{
	float32 x, y, z, w;
	uint8   r, g, b, a;
	float32 u, v;

	void setScreenX(float32 x) { this->x = x; }
	void setScreenY(float32 y) { this->y = y; }
	void setScreenZ(float32 z) { this->z = z; }
	// This is a bit unefficient but we have to counteract GL's divide, so multiply
	void setCameraZ(float32 z) { this->w = z; }
	void setRecipCameraZ(float32 recipz) { this->w = 1.0f/recipz; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a) {
		this->r = r; this->g = g; this->b = b; this->a = a; }
	void setU(float32 u, float recipz) { this->u = u; }
	void setV(float32 v, float recipz) { this->v = v; }

	float getScreenX(void) { return this->x; }
	float getScreenY(void) { return this->y; }
	float getScreenZ(void) { return this->z; }
	float getCameraZ(void) { return this->w; }
	float getRecipCameraZ(void) { return 1.0f/this->w; }
	RGBA getColor(void) { return makeRGBA(this->r, this->g, this->b, this->a); }
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};

#ifdef RW_VULKAN
// AttribDesc::type: a VkFormat, or one of these with size and normalized like GL
enum {
	ATTRIBTYPE_BYTE = 0x1400,
	ATTRIBTYPE_UBYTE = 0x1401,
	ATTRIBTYPE_SHORT = 0x1402,
	ATTRIBTYPE_USHORT = 0x1403,
	ATTRIBTYPE_INT = 0x1404,
	ATTRIBTYPE_UINT = 0x1405,
	ATTRIBTYPE_FLOAT = 0x1406
};
// im2d with a vertex layout of your own; the current im2dOverrideShader (or the default
// im2d shader) draws it, u_xform is set like for normal im2d
void im2DRenderIndexedPrimitiveCustom(PrimitiveType primType, AttribDesc *attribs, int32 numAttribs,
	void *vertices, int32 numVertices, void *indices, int32 numIndices);
// LCS: static instance data with a vertex layout of your own and one InstanceData, not tied to a Geometry.
// Draw with setupVertexInput and drawInst_simple
InstanceDataHeader *createInstanceData(PrimitiveType primType, AttribDesc *attribs, int32 numAttribs,
	const void *vertices, int32 numVertices, const uint16 *indices, int32 numIndices);
void destroyInstanceData(InstanceDataHeader *header);
// Buffers that are filled bit by bit (vertices and indices may be nil in createInstanceData), and the vertices of one with the indices of another: many parts as one draw.
// What the card may still draw must not be overwritten. offset and size in bytes
void updateInstanceVertices(InstanceDataHeader *header, uint32 offset, uint32 size, const void *data);
void updateInstanceIndices(InstanceDataHeader *header, uint32 offset, uint32 size, const uint16 *data);
void drawInstIndexedBy(InstanceDataHeader *header, InstanceDataHeader *indices, uint32 first, uint32 num);
// LCS: blending changes only the color, the alpha of the source is written as it is
void setAlphaReplace(bool32 enable);
const char *vkCacheDir(void);
extern float32 pipelineTime;	// LCS: ms spent on making pipelines since the start
// Pipelines this game draws with, as tools/mkpipelist.py writes them from recorded runs: a thread
// makes them before they are needed. Call it before Engine::start; the strings aren't copied.
void setPipelineList(const char *const *lines, int32 numLines);
// PS2 mode (RW_VK_PS2): size of the emulated frame buffer, false if the mode is off.
// Screen coordinates are still those of the camera raster.
bool32 ps2FrameSize(int32 *width, int32 *height);
// Can be changed at any time, takes effect with the next frame.
// The RW_VK_PS2* environment variables have priority when the engine starts.
struct PS2Options
{
	bool32 enabled;
	int32 width, height;	// of the frame buffer, 0: same as the window
	bool32 flicker;		// blend neighbouring lines like the PS2's video output
	bool32 dither16;	// dithered 16 bit frame buffer
	bool32 nearest;		// scale to the window without smoothing
	float32 aspect;		// shape of the picture in the window, black around it. 0: fill the window
};
void setPS2Options(const PS2Options *opt);
void getPS2Options(PS2Options *opt);
// The game does the GS's math itself (or doesn't want it): PS2 mode is only the way from the finished
// picture to the window, draws are as without it. Takes effect with the next change of the options
void setPS2OutputOnly(bool32 only);
// The next frames are a menu: sharp, as large as the picture in the window
void setPS2Menu(bool32 menu);
// The rest of this frame is a sharp overlay (HUD), as large as the picture in the window
void beginPS2Overlay(void);
// A second screen (vksecond.cpp), only with RW_VK_SECOND_SCREEN and a device that has one. The size is that of the screen,
// 0: there is none. The picture is a camera texture, drawn before the frame is shown and shown with it, unless the
// screen is still busy with older ones
bool32 secondScreenSize(int32 *width, int32 *height);
void showSecondScreen(Raster *raster);
// PS2 effects over the finished picture (vkps2fx.cpp), with or without the mode above. The game calculates how strong
// each one is and asks getPS2Effects what the player wants to have; each costs a slow graphics chip time.
enum
{
	PS2FX_BLOOM = 1,	// bright parts are blurred and added
	PS2FX_LAYERS = 2,	// the picture over itself, softer and in the colour of the hour
	PS2FX_TRAILS = 4,	// a part of the picture before stays
	PS2FX_ALL = 7
};
void setPS2Effects(uint32 effects);	// default: all. RW_VK_PS2_EFFECTS has priority. At any time
uint32 getPS2Effects(void);
bool32 openPS2Effects(void);		// after Engine::start, by games that draw them; nothing is made without it
void closePS2Effects(void);		// before Engine::stop
// Both fill the target of the camera that is being drawn to, and leave the render states as they were.
struct PS2Bloom		// one round of the blur
{
	float32 moves[4][2];	// of the four layers, in pixels of the source
	float32 brightness;	// of each layer
	float32 limit;		// is taken off the source first, 0 to 255
	float32 width;		// of the target
};
void drawPS2Bloom(Raster *source, const PS2Bloom *bloom);
struct PS2Final		// layers and trails in one draw
{
	enum { MAXLAYERS = 3 };
	int32 numLayers;
	struct { float32 x, y, factor; } layers[MAXLAYERS];	// moved by, in parts of the picture; how much of it, 0 to 1
	float32 colour[3];	// of the layers, 1.0 is the picture's own
	float32 trailColour[3], trailFactor;
	float32 addedColour[3];	// after the layers the picture is added to itself in this colour. Black: nothing
};
void drawPS2Final(Raster *picture, Raster *before, const PS2Final *effects);	// before: nil without trails
#endif
void setAttribPointers(AttribDesc *attribDescs, int32 numAttribs);
void disableAttribPointers(AttribDesc *attribDescs, int32 numAttribs);
void setupVertexInput(InstanceDataHeader *header);
void teardownVertexInput(InstanceDataHeader *header);

// Render state

// Vertex shader bits
enum
{
	// These should be low so they could be used as indices
	VSLIGHT_DIRECT	= 1,
	VSLIGHT_POINT	= 2,
	VSLIGHT_SPOT	= 4,
	VSLIGHT_MASK	= 7,	// all the above
	// less critical
	VSLIGHT_AMBIENT = 8,
};

extern const char *shaderDecl;	// #version stuff
extern const char *header_vert_src;
extern const char *header_frag_src;

extern Shader *im2dOverrideShader;

// per Scene
void setProjectionMatrix(float32*);
void setViewMatrix(float32*);

// per Object
void setWorldMatrix(Matrix*);
int32 setLights(WorldLights *lightData);

// per Mesh
void setTexture(int32 n, Texture *tex);
void setMaterial(const RGBA &color, const SurfaceProperties &surfaceprops, float extraSurfProp = 0.0f);
inline void setMaterial(uint32 flags, const RGBA &color, const SurfaceProperties &surfaceprops, float extraSurfProp = 0.0f)
{
	static RGBA white = { 255, 255, 255, 255 };
	if(flags & Geometry::MODULATE)
		setMaterial(color, surfaceprops, extraSurfProp);
	else
		setMaterial(white, surfaceprops, extraSurfProp);
}

void setAlphaBlend(bool32 enable);
bool32 getAlphaBlend(void);

bool32 getAlphaTest(void);

void bindFramebuffer(uint32 fbo);
uint32 bindTexture(uint32 texid);

void flushCache(void);

#endif

class ObjPipeline : public rw::ObjPipeline
{
public:
	void init(void);
	static ObjPipeline *create(void);

	void (*instanceCB)(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
	void (*uninstanceCB)(Geometry *geo, InstanceDataHeader *header);
	void (*renderCB)(Atomic *atomic, InstanceDataHeader *header);
};

void defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
void defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header);
void defaultRenderCB(Atomic *atomic, InstanceDataHeader *header);
int32 lightingCB(Atomic *atomic);
int32 lightingCB(void);

void drawInst_simple(InstanceDataHeader *header, InstanceData *inst);
// Emulate PS2 GS alpha test FB_ONLY case: failed alpha writes to frame- but not to depth buffer
void drawInst_GSemu(InstanceDataHeader *header, InstanceData *inst);
// This one switches between the above two depending on render state;
void drawInst(InstanceDataHeader *header, InstanceData *inst);


void *destroyNativeData(void *object, int32, int32);

ObjPipeline *makeDefaultPipeline(void);

// Native Texture and Raster

struct Gl3Raster
{
	// arguments to glTexImage2D
	int32 internalFormat;
	int32 type;
	int32 format;
	int32 bpp;	// bytes per pixel
	// texture object
	uint32 texid;

	bool isCompressed;
	bool hasAlpha;
	bool autogenMipmap;
	int8 numLevels;
	// cached filtermode and addressing
	uint8 filterMode;
	uint8 addressU;
	uint8 addressV;
	int32 maxAnisotropy;

	uint32 fbo;		// used for camera texture only!
	Raster *fboMate;	// color or zbuffer raster mate of this one
	RasterLevels *backingStore;	// if we can't read back GPU memory but have to
#ifdef RW_VULKAN
	struct VkRasterData *vk;	// see vulkan/rwvkimpl.h
#endif
};

struct Gl3Caps
{
	int gles;
	int glversion;
	bool dxtSupported;
	bool astcSupported;	// not used yet
	float maxAnisotropy;
};
extern Gl3Caps gl3Caps;
// GLES can't read back textures very nicely.
// In most cases that's not an issue, but when it is,
// this has to be set before the texture is filled:
extern bool32 needToReadBackTextures;

void allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha);

Texture *readNativeTexture(Stream *stream);
void writeNativeTexture(Texture *tex, Stream *stream);
uint32 getSizeNativeTexture(Texture *tex);

extern int32 nativeRasterOffset;
void registerNativeRaster(void);
#define GETGL3RASTEREXT(raster) PLUGINOFFSET(Gl3Raster, raster, rw::gl3::nativeRasterOffset)

}
}
