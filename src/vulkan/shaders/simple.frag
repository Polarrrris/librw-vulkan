#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "header_fs.glsl"

layout(set = 1, binding = 0) uniform sampler2D tex0;

layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_tex0;
layout(location = 2) in float v_fog;

void
main(void)
{
	vec4 color = v_color*texture(tex0, vec2(v_tex0.x, 1.0-v_tex0.y));
	color.rgb = mix(u_fogColor.rgb, color.rgb, v_fog);
	DoAlphaTest(color.a);
	fragColor = color;
}
