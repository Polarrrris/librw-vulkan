#version 450
#extension GL_GOOGLE_include_directive : require
// PS2 mode: what the video output does with the scene (ps2out.glsl)
layout(set = 0, binding = 0) uniform sampler2D scene;

layout(constant_id = 0) const bool FLICKER = true;
layout(constant_id = 1) const bool BITS16 = false;
layout(constant_id = 2) const bool NEAREST = false;
#define SHOWN16 false
#define BOTTOM_UP false
#include "ps2out.glsl"

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

void
main(void)
{
	fragColor = vec4(ps2Output(v_uv), 1.0);
}
