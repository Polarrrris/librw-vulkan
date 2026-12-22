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

void
main(void)
{
	ivec4 c = gsModulate(texture(tex0, vec2(v_tex0.x, 1.0-v_tex0.y)), v_color);
	c.rgb = gsFog(c.rgb, u_fogColor.rgb, v_fog);
	vec4 color = vec4(vec3(c.rgb)/255.0, float(c.a)/128.0);
	DoAlphaTest(color.a);
	fragColor = color;
}
