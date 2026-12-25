#version 450
#extension GL_GOOGLE_include_directive : require
// Texture times vertex colour, constant fog, then the D3D9 alpha test.
layout(std140, set = 0, binding = 0) uniform Screen {
	vec4 u_scale;
	vec4 u_offset;
	vec4 u_fog;
	float u_alphaRef;
};

layout(location = 0) in vec4 v_color;
#ifdef TEXTURED
layout(set = 0, binding = 1) uniform sampler2D tex0;
layout(location = 1) in vec2 v_tex0;
#endif
layout(location = 0) out vec4 fragColor;
#ifdef GS
#ifdef TEXTURED
#define GS_UNTEXTURED 0.0
#else
#define GS_UNTEXTURED 1.0
#endif
#define GS_FOG_OFF false
#include "gs.glsl"
#endif

void
main(void)
{
#ifdef GS
#ifdef TEXTURED
	ivec4 gs = gsModulate(texture(tex0, v_tex0), v_color);
#else
	ivec4 gs = gsModulate(vec4(1.0), v_color);
#endif
	if(u_fog.a > 0.0)
		gs.rgb = gsFog(gs.rgb, u_fog.rgb, 1.0 - u_fog.a);
	vec4 color = vec4(vec3(gs.rgb)/255.0, float(gs.a)/128.0);
#else
	vec4 color = v_color;
#ifdef TEXTURED
	color *= texture(tex0, v_tex0);
#endif
	color.rgb = mix(color.rgb, u_fog.rgb, u_fog.a);
#endif
#ifdef ALPHA_TEST
	if(color.a < u_alphaRef)
		discard;
#endif
	fragColor = color;
}
