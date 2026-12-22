#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "header_fs.glsl"
#include "gs.glsl"

layout(set = 1, binding = 0) uniform sampler2D tex0;
layout(set = 2, binding = 0) uniform sampler2D tex1;

#define shininess (u_fxparams.x)
#define disableFBA (u_fxparams.y)

layout(location = 0) noperspective in vec4 v_color;
layout(location = 1) in vec2 v_tex0;
layout(location = 2) noperspective in float v_fog;
layout(location = 3) noperspective in vec4 v_envColor;
layout(location = 4) in vec2 v_tex1;

void
main(void)
{
	ivec4 c = gsModulate(texture(tex0, vec2(v_tex0.x, 1.0-v_tex0.y)), v_color);
	c.rgb = gsFog(c.rgb, u_fogColor.rgb, v_fog);
	vec4 pass1 = vec4(vec3(c.rgb)/255.0, float(c.a)/128.0);

	// the second pass, added to the first one
	vec3 t = floor(texture(tex1, vec2(v_tex1.x, 1.0-v_tex1.y)).rgb*255.0 + 0.5);
	ivec3 e = (ivec3(t)*gsFloor(clamp(v_envColor.rgb*shininess, 0.0, 1.0)*128.0)) >> 7;
	vec3 pass2 = vec3(gsFog(e, vec3(0.0), v_fog))/255.0;

	vec4 color;
	color.rgb = pass1.rgb*pass1.a + pass2*max(pass1.a, disableFBA);
	color.a = pass1.a;
	DoAlphaTest(color.a);
	fragColor = color;
}
