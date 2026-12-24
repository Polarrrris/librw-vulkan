#version 450
#extension GL_GOOGLE_include_directive : require
#include "mesh.glsl"
// Samplers are compiled in or out: a variant declares only the textures its draws bind.
layout(location = 0) in vec4 v_color;
#ifdef TEX0
layout(set = 0, binding = 1) uniform sampler2D tex0;
layout(location = 1) in vec2 v_tex0;
#endif
#ifdef TEX1
layout(set = 0, binding = 2) uniform sampler2D tex1;
layout(location = 2) in vec3 v_env;
#endif
layout(location = 3) in vec3 v_specular;
layout(location = 4) in float v_fog;
layout(location = 0) out vec4 fragColor;

void
main(void)
{
#ifdef TEX0
	vec4 base = texture(tex0, v_tex0);
#else
	vec4 base = vec4(1.0);
#endif
	vec4 color = base*v_color;
	if(LIT)	// light over 1 (u_emissive.w)
		color.rgb = min(color.rgb, 1.0);
	if(MATERIAL_COLOR)
		color *= u_materialColor;
#ifdef TEX1
	vec4 env = texture(tex1, v_env.xy/v_env.z);
	int op = int(u_envCombine.w + 0.5);
	switch(op) {
	case 0:
		color.rgb = clamp(mix(color.rgb, env.rgb, u_envCombine.z) +
			env.rgb*(u_envCombine.x + u_envCombine.y*v_color.rgb), 0.0, 1.0);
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
		color = mix(base, env, env.a)*v_color;
		break;
	case 7:
		color = env*v_color;
		break;
	default:
		color = clamp((base*(1.0 - base.a) + env*env.a)*v_color, 0.0, 1.0);
		break;
	}
#endif
	if(SPECULAR)
		color.rgb += v_specular;
	if(FOG)
		color.rgb = mix(color.rgb, u_fogColor.rgb, clamp(v_fog, 0.0, 1.0));
	if(ALPHA_TEST && color.a < u_ambientLight.w)
		discard;
	fragColor = color;
}
