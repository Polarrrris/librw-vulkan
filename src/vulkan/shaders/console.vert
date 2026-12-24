#version 450
#extension GL_GOOGLE_include_directive : require
#include "console.glsl"
// One sprite of the heat haze for each instance, in the console's pixels from the top left.
layout(location = 0) out vec2 v_uv;

void
main(void)
{
	vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
	ivec4 s = u_sprites[gl_InstanceIndex];
	vec2 screen = u_size.xy*u_size.zw;
	vec2 p = (vec2(s.xy) + corner*vec2(u_haze.xy))/screen;
	// The GS samples at a pixel's corner, and the game gives the texel's middle there.
	vec2 half_ = 0.5*vec2(u_haze.zw)/vec2(u_haze.xy);
	v_uv = (vec2(s.zw) + 0.5 - half_ + corner*vec2(u_haze.zw))/screen;
	v_uv.y = 1.0 - v_uv.y;
	gl_Position = vec4(p.x*2.0 - 1.0, 1.0 - p.y*2.0, 0.0, 1.0);
}
