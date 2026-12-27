#version 450
#extension GL_GOOGLE_include_directive : require
// The PS2 picture (hosted/picture.cpp): what the video output does with the scene (ps2out.glsl). present.sh gives
// FLICKER, BITS16 and NEAREST.
layout(set = 0, binding = 1) uniform sampler2D scene;
#define SHOWN16 true
#define BOTTOM_UP true
#include "ps2out.glsl"

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

void
main(void)
{
	// present.vert turns the picture over for the window; both images here have the bottom row first
	fragColor = vec4(ps2Output(vec2(v_uv.x, 1.0 - v_uv.y)), 1.0);
}
