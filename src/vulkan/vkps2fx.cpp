// The effects a PS2 game lays over its finished picture, for games on the gl3 platform: see "PS2 effects" in rwgl3.h.
// The game says how strong they are, the player which of them are drawn. Each shader cuts off to whole steps of 1/255
// after each layer, as the GS does: a card that rounds makes the picture brighter.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwengine.h"
#include "../rwrender.h"
#include "../gl/rwgl3.h"
#include "../gl/rwgl3shader.h"

namespace rw {
namespace gl3 {

static const char *vertexSource =
"VSIN(0) vec4 in_pos;\n"
"layout(location = 0) out vec2 v_uv;\n"
"void main(void){ gl_Position = vec4(in_pos.xy, 0.0, 1.0); v_uv = in_pos.zw; }\n";

// Four layers. The console draws them as one strip, so the triangles from the right edge of one to the left edge of the
// next are three more, whose move changes from the left to the right
static const char *bloomSource =
"uniform highp vec4 u_ps2Bloom[3];\n"	// the moves (two in each) in parts of the texture; brightness, what is taken off, half a pixel of the target
"uniform highp sampler2D tex0;\n"
"layout(location = 0) out highp vec4 fragColor;\n"
"layout(location = 0) in highp vec2 v_uv;\n"
"highp vec3 Layer(highp vec2 move){ return floor(max(floor(textureLod(tex0, v_uv + move, 0.0).rgb * 255.0 + 0.5) - u_ps2Bloom[2].y, 0.0) * u_ps2Bloom[2].x + 1.0 / 512.0); }\n"
"void main(void){\n"
"	highp float x = v_uv.x - u_ps2Bloom[2].z;\n"
"	highp vec3 sum = Layer(u_ps2Bloom[0].xy) + Layer(mix(u_ps2Bloom[0].zw, u_ps2Bloom[0].xy, x)) + Layer(u_ps2Bloom[0].zw) + Layer(mix(u_ps2Bloom[1].xy, u_ps2Bloom[0].zw, x)) +\n"
"		Layer(u_ps2Bloom[1].xy) + Layer(mix(u_ps2Bloom[1].zw, u_ps2Bloom[1].xy, x)) + Layer(u_ps2Bloom[1].zw);\n"
"	fragColor = vec4(sum / 255.0, 1.0);\n"
"}\n";

static const char *finalSource =	// ADDED: a shader of its own, so that games without it have no more work than before
"uniform highp vec4 u_ps2Final[5];\n"	// three layers: move, factor; colour of the layers; colour and factor of the picture before
"uniform highp sampler2D tex0;\n"
"uniform highp sampler2D tex1;\n"
"layout(location = 0) out highp vec4 fragColor;\n"
"layout(location = 0) in highp vec2 v_uv;\n"
"void main(void){\n"
"	highp vec3 c = floor(textureLod(tex0, v_uv, 0.0).rgb * 255.0 + 0.5);\n"
"	for(int i = 0; i < 3; i++){\n"
"		highp vec3 layer = floor(textureLod(tex0, v_uv - u_ps2Final[i].xy, 0.0).rgb * 255.0 * u_ps2Final[3].rgb + 0.002);\n"
"		c += floor((layer - c) * u_ps2Final[i].z + 0.002);\n"
"	}\n"
"#ifdef ADDED\n"
"	c = min(c + floor(textureLod(tex0, v_uv, 0.0).rgb * 255.0 * u_ps2Added[0].rgb + 0.002), 255.0);\n"
"#endif\n"
"	c += floor((floor(textureLod(tex1, v_uv, 0.0).rgb * 255.0 * u_ps2Final[4].rgb + 0.002) - c) * u_ps2Final[4].a + 0.002);\n"
"	fragColor = vec4(c / 255.0, 0.0);\n"
"}\n";

static uint32 effects = PS2FX_ALL;
static Shader *bloomShader, *finalShader, *addedShader;
static int32 u_ps2Bloom, u_ps2Final, u_ps2Added;
static Texture *beforeName;	// only a name for the picture before, which belongs to the game

static uint32
fromEnvironment(uint32 wanted)
{
	const char *e = getenv("RW_VK_PS2_EFFECTS");
	return e && *e ? strtoul(e, nil, 0) & PS2FX_ALL : wanted;
}

void setPS2Effects(uint32 wanted) { effects = fromEnvironment(wanted & PS2FX_ALL); }
uint32 getPS2Effects(void) { return effects; }

static Shader*
makeShader(const char *fragment, const char *defines = nil)
{
	const char *vs[] = { shaderDecl, vertexSource, nil }, *fs[] = { shaderDecl, defines ? defines : fragment, defines ? fragment : nil, nil };
	return Shader::create(vs, fs);
}

bool32
openPS2Effects(void)
{
	effects = fromEnvironment(effects);
	u_ps2Bloom = registerUniform("u_ps2Bloom", UNIFORM_VEC4, 3);
	u_ps2Final = registerUniform("u_ps2Final", UNIFORM_VEC4, 5);
	u_ps2Added = registerUniform("u_ps2Added", UNIFORM_VEC4, 1);
	if(bloomShader == nil) bloomShader = makeShader(bloomSource);
	if(finalShader == nil) finalShader = makeShader(finalSource);
	if(addedShader == nil) addedShader = makeShader(finalSource, "#define ADDED\nuniform highp vec4 u_ps2Added[1];\n");
	if(beforeName == nil) beforeName = Texture::create(nil);
	if(bloomShader && finalShader && addedShader && beforeName)
		return 1;
	closePS2Effects();
	return 0;
}

void
closePS2Effects(void)
{
	if(bloomShader) bloomShader->destroy();
	if(finalShader) finalShader->destroy();
	if(addedShader) addedShader->destroy();
	if(beforeName){
		beforeName->raster = nil;	// has another owner
		beforeName->destroy();
	}
	bloomShader = finalShader = addedShader = nil;
	beforeName = nil;
}

// The whole target of the camera that is being drawn to. The states are those of before afterwards
static void
drawWhole(Raster *source, Texture::FilterMode filter, Shader *shader)
{
	static float32 vertices[4][4] = { { -1, 1, 0, 0 }, { 1, 1, 1, 0 }, { -1, -1, 0, 1 }, { 1, -1, 1, 1 } };
	static uint16 indices[6] = { 0, 1, 2, 2, 1, 3 };
	static const struct { int32 state; uint32 value; } wanted[] = {
		{ VERTEXALPHA, 0 }, { STENCILENABLE, 0 }, { ZTESTENABLE, 0 }, { ZWRITEENABLE, 0 }, { FOGENABLE, 0 }, { CULLMODE, CULLNONE }, { TEXTUREADDRESS, Texture::CLAMP } };
	AttribDesc a = { 0, ATTRIBTYPE_FLOAT, 0, 4, sizeof(vertices[0]), 0 };
	uint32 before[nelem(wanted)], filterBefore = GetRenderState(TEXTUREFILTER);
	void *rasterBefore = GetRenderStatePtr(TEXTURERASTER);
	Shader *shaderBefore = im2dOverrideShader;
	for(uint32 i = 0; i < nelem(wanted); i++){
		before[i] = GetRenderState(wanted[i].state);
		SetRenderState(wanted[i].state, wanted[i].value);
	}
	SetRenderStatePtr(TEXTURERASTER, source);
	SetRenderState(TEXTUREFILTER, filter);
	setAlphaBlend(0);	// the texture may have switched it on
	im2dOverrideShader = shader;
	im2DRenderIndexedPrimitiveCustom(PRIMTYPETRILIST, &a, 1, vertices, 4, indices, 6);
	im2dOverrideShader = shaderBefore;
	SetRenderStatePtr(TEXTURERASTER, rasterBefore);
	SetRenderState(TEXTUREFILTER, filterBefore);
	for(uint32 i = 0; i < nelem(wanted); i++)
		SetRenderState(wanted[i].state, before[i]);
}

void
drawPS2Bloom(Raster *source, const PS2Bloom *b)
{
	const float32 HALF = 1.0f / 64.0f;	// half pixels belong to the next one
	float32 u[3][4];
	if(bloomShader == nil) return;
	memset(u, 0, sizeof(u));
	for(int32 i = 0; i < 4; i++){
		u[i>>1][(i&1)*2] = (b->moves[i][0] + HALF) / source->width;
		u[i>>1][(i&1)*2 + 1] = (b->moves[i][1] + HALF) / source->height;
	}
	u[2][0] = b->brightness;
	u[2][1] = b->limit;
	u[2][2] = 0.5f / b->width;
	setUniform(u_ps2Bloom, u);
	drawWhole(source, Texture::NEAREST, bloomShader);
}

void
drawPS2Final(Raster *picture, Raster *before, const PS2Final *f)
{
	float32 u[5][4];
	if(finalShader == nil) return;
	memset(u, 0, sizeof(u));
	for(int32 i = 0; i < f->numLayers && i < PS2Final::MAXLAYERS; i++){
		u[i][0] = f->layers[i].x;
		u[i][1] = f->layers[i].y;
		u[i][2] = f->layers[i].factor;
	}
	memcpy(u[3], f->colour, sizeof(f->colour));
	if(before){
		memcpy(u[4], f->trailColour, sizeof(f->trailColour));
		u[4][3] = f->trailFactor;
	}
	setUniform(u_ps2Final, u);
	bool32 added = f->addedColour[0] != 0.0f || f->addedColour[1] != 0.0f || f->addedColour[2] != 0.0f;
	if(added){
		float32 c[4] = { f->addedColour[0], f->addedColour[1], f->addedColour[2], 0.0f };
		setUniform(u_ps2Added, c);
	}
	beforeName->raster = before ? before : picture;
	beforeName->filterAddressing = Texture::LINEAR | Texture::CLAMP<<8 | Texture::CLAMP<<12;
	setTexture(1, beforeName);
	drawWhole(picture, Texture::LINEAR, added ? addedShader : finalShader);
	setTexture(1, nil);
}

}
}
