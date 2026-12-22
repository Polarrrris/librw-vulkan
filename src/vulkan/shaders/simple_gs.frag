#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "header_fs.glsl"
#include "gs.glsl"

layout(set = 1, binding = 0) uniform sampler2D tex0;

// the GS interpolates colour and fog linearly on the screen, only ST have perspective
layout(location = 0) noperspective in vec4 v_color;
layout(location = 1) in vec2 v_tex0;
layout(location = 2) noperspective in float v_fog;
layout(location = 5) in vec4 v_colorP;
layout(location = 6) in vec2 v_clip;

void
main(void)
{
	float clipped = min(v_clip.x*8.0, 1.0);	// see header_vs.glsl
	vec4 color0 = mix(clamp(v_color, 0.0, 1.0), v_colorP, clipped);
	float fog = mix(clamp(v_fog, 0.0, 1.0), v_clip.y, clipped);
	ivec4 c = gsModulate(texture(tex0, vec2(v_tex0.x, 1.0-v_tex0.y)), color0);
	c.rgb = gsFog(c.rgb, u_fogColor.rgb, fog);
	vec4 color = vec4(vec3(c.rgb)/255.0, float(c.a)/128.0);
	DoAlphaTest(color.a);
	fragColor = color;
}
