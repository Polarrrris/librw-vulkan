#version 450
#extension GL_GOOGLE_include_directive : require
#include "mesh.glsl"
// Samplers are compiled in or out: a variant declares only the textures its draws bind.
#ifdef GS
#ifdef TEX0
#define GS_UNTEXTURED 0.0
#else
#define GS_UNTEXTURED 1.0
#endif
#define GS_FOG_OFF false
#define GS_COLOR_MAX (255.0/128.0)
#include "gs.glsl"
#define FLAT noperspective	// only texture coordinates have perspective on the GS
layout(location = 5) in vec4 v_colorP;
layout(location = 6) in vec2 v_clip;
#else
#define FLAT
#endif
layout(location = 0) FLAT in vec4 v_color;
#ifdef TEX0
layout(set = 0, binding = 1) uniform sampler2D tex0;
layout(location = 1) in vec2 v_tex0;
#endif
#ifdef TEX1
layout(set = 0, binding = 2) uniform sampler2D tex1;
layout(location = 2) in vec3 v_env;
#endif
layout(location = 3) FLAT in vec3 v_specular;
layout(location = 4) FLAT in float v_fog;
layout(location = 0) out vec4 fragColor;

void
main(void)
{
#ifdef TEX0
	vec4 base = texture(tex0, v_tex0);
#else
	vec4 base = vec4(1.0);
#endif
#ifdef GS
	float clipped = min(v_clip.x*8.0, 1.0);
	vec4 light = mix(v_color, v_colorP, clipped);
	float fog = mix(v_fog, v_clip.y, clipped);
	if(MATERIAL_COLOR)
		light *= u_materialColor;
	ivec4 gs = gsModulate(base, light);
	vec4 color = vec4(vec3(gs.rgb)/255.0, float(gs.a)/128.0);
#else
	vec4 light = v_color;
	vec4 color = base*light;
	if(LIT)	// light over 1 (u_emissive.w)
		color.rgb = min(color.rgb, 1.0);
	if(MATERIAL_COLOR)
		color *= u_materialColor;
#endif
#ifdef TEX1
	vec4 env = texture(tex1, v_env.xy/v_env.z);
	int op = int(u_envCombine.w + 0.5);
	switch(op) {
	case 0:
		color.rgb = clamp(mix(color.rgb, env.rgb, u_envCombine.z) +
			env.rgb*(u_envCombine.x + u_envCombine.y*light.rgb), 0.0, 1.0);
		break;
	case 1:
		color.rgb = clamp(color.rgb + env.rgb*env.a*u_envCombine.x, 0.0, 1.0);
		break;
	case 2:
		color = vec4(env.rgb*u_envCombine.x, env.a);
		break;
	case 3:
		color.rgb *= env.rgb;
		break;
	case 4:
		color.rgb = clamp(color.rgb*env.rgb*2.0, 0.0, 1.0);
		break;
	case 5:
		color.rgb *= env.a;
		break;
	case 6:
		color = mix(base, env, env.a)*light;
		break;
	case 7:
		color = env*light;
		break;
	case 9: {	// nearest, added: (Cs - 0)*0x7f/0x80 + Cd, and black fog
		ivec2 size = textureSize(tex1, 0), at = ivec2(floor(v_env.xy*vec2(size)));
		env = texelFetch(tex1, at - size*ivec2(floor(vec2(at)/vec2(size))), 0);
#ifdef GS
		ivec3 c = min((ivec3(env.rgb*255.0 + 0.5)*gsFloor(light.rgb*128.0)) >> 7, ivec3(255));
		if(FOG)
			c = gsFog(c, vec3(0.0), 1.0 - fog);
		fragColor = vec4(vec3((c*127) >> 7)/255.0, 0.0);
#else
		fragColor = vec4(env.rgb*light.rgb*(FOG ? 1.0 - clamp(v_fog, 0.0, 1.0) : 1.0), 0.0);
#endif
		return;
	}
	default:
		color = clamp((base*(1.0 - base.a) + env*env.a)*light, 0.0, 1.0);
		break;
	}
#endif
	if(SPECULAR)
		color.rgb += v_specular;
#ifdef GS
	if(FOG)
		color.rgb = vec3(gsFog(ivec3(clamp(color.rgb, 0.0, 1.0)*255.0 + 0.5), u_fogColor.rgb, 1.0 - fog))/255.0;
	// The console's reference: half of what the material's alpha leaves, never under 8 (from its GS commands),
	// or the draw's own, given as a negative one
	if(ALPHA_TEST) {
		int whole = gsFloor(min(light.a, 1.0)*128.0), a = int(color.a*128.0 + 0.5);
		if(u_ambientLight.w < 0.0 ? a < int(0.5 - u_ambientLight.w*128.0) : whole >= 128 ? a < 64 : a <= max(whole >> 1, 8))
			discard;
	}
#else
	if(FOG)
		color.rgb = mix(color.rgb, u_fogColor.rgb, clamp(v_fog, 0.0, 1.0));
	if(ALPHA_TEST && color.a < u_ambientLight.w)
		discard;
#endif
	fragColor = color;
}
