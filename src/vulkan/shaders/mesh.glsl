// Shared by mesh.vert and mesh.frag. vkmesh.cpp writes the variant's flags over this
// constant's default, so the driver sees one ordinary module per variant.
layout(constant_id = 0) const uint FLAGS = 0u;
const bool TEXTURED       = (FLAGS & 0x001u) != 0u;
const bool ALPHA_TEST     = (FLAGS & 0x002u) != 0u;
const bool FOG            = (FLAGS & 0x004u) != 0u;
const bool LIT            = (FLAGS & 0x008u) != 0u;
const bool COLOR_EMISSIVE = (FLAGS & 0x010u) != 0u;
const bool COLOR_AMBIENT  = (FLAGS & 0x020u) != 0u;
const bool VERTEX_COLOR   = (FLAGS & 0x040u) != 0u;
const bool MATERIAL_COLOR = (FLAGS & 0x080u) != 0u;
const bool TEXTURE_MATRIX = (FLAGS & 0x100u) != 0u;
const bool ENV_NORMAL     = (FLAGS & 0x200u) != 0u;
const bool ENV_TEXCOORD   = (FLAGS & 0x400u) != 0u;
// Both: one of the PlayStation 2's own passes over a car, stage 1 alone (RWVK_STAGE_CONSOLE_PASS)
const bool CONSOLE_PASS   = (FLAGS & 0x600u) == 0x600u;
const bool SPECULAR       = (FLAGS & 0x800u) != 0u;
const bool FOUR_WEIGHTS   = (FLAGS & 0x2000u) != 0u;
const uint LIGHTS         = (FLAGS >> 14) & 7u;

layout(std140, set = 0, binding = 0) uniform Mesh {
	mat4 u_projection;
	mat4 u_view;
	mat4 u_world;
	vec4 u_ambientLight;	// w: alpha reference
	vec4 u_emissive;	// w: how far over 1 the light may go
	vec4 u_ambient;
	vec4 u_diffuse;
	vec4 u_lightDirection[7];
	vec4 u_lightColor[7];
	vec4 u_fog;		// start, scale
	vec4 u_fogColor;
	vec4 u_materialColor;
	vec4 u_globalColor;
	vec4 u_textureU;
	vec4 u_textureV;
	vec4 u_envU;
	vec4 u_envV;
	vec4 u_envW;
	vec4 u_envCombine;
	vec4 u_specularDirection;	// w: ambient
	vec4 u_specularColor;		// w: diffuse
	vec4 u_specularPower;
#ifdef SKIN
	vec4 u_bones[384];
#endif
};
