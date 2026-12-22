// librw Vulkan backend: uniform layout shared by all shaders.
// Mirrors the GL3 uniforms (header.vert / header.frag) one to one.
layout(set = 0, binding = 0, std140) uniform Scene
{
	mat4 u_proj;
	mat4 u_view;
};

#define MAX_LIGHTS 8

layout(set = 0, binding = 1, std140) uniform Object
{
	mat4 u_world;
	vec4 u_ambLight;
	vec4 u_lightParams[MAX_LIGHTS];	// type, radius, minusCosAngle, hardSpot
	vec4 u_lightPosition[MAX_LIGHTS];
	vec4 u_lightDirection[MAX_LIGHTS];
	vec4 u_lightColor[MAX_LIGHTS];
};

layout(set = 0, binding = 2, std140) uniform Draw
{
	vec4 u_alphaRef;	// min, max, 1: no texture (PS2 mode)
	vec4 u_fogData;
	vec4 u_fogColor;
	vec4 u_matColor;
	vec4 u_surfProps;	// amb, spec, diff, extra
	vec4 u_xform;		// im2d
	mat4 u_texMatrix;	// matfx env
	vec4 u_fxparams;
	vec4 u_colorClamp;
	vec4 u_envColor;
};

#define u_fogStart (u_fogData.x)
#define u_fogEnd (u_fogData.y)
#define u_fogRange (u_fogData.z)
#define u_fogDisable (u_fogData.w)

#define surfAmbient (u_surfProps.x)
#define surfSpecular (u_surfProps.y)
#define surfDiffuse (u_surfProps.z)
