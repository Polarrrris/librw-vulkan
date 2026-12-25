#version 450
#extension GL_GOOGLE_include_directive : require
#include "console.glsl"
// What the PS2 version of San Andreas does with the finished scene (hosted/console.cpp), pass by pass as in its GS
// commands, in whole numbers. Images have the bottom row first; positions here count the console's pixels from the top.
layout(set = 0, binding = 1) uniform sampler2D tex0;	// the scene as it was
#ifdef GLOW
layout(set = 0, binding = 2) uniform sampler2D tex1;	// small pictures: top row first
#endif
#ifdef HAZE
layout(location = 0) in vec2 v_uv;
#endif
layout(location = 0) out vec4 fragColor;

ivec3 whole(vec3 c) { return ivec3(c*255.0 + 0.02); }

// The console's position of what its pixel's corner is here
vec2
position()
{
	vec2 p = gl_FragCoord.xy;
	p.y = u_size.y - p.y;
	return p*u_size.zw - 0.5;
}

// At a texel position of the console's 640x448
vec3
scene(vec2 p)
{
	p /= u_size.xy*u_size.zw;
	return textureLod(tex0, vec2(p.x, 1.0 - p.y), 0.0).rgb;
}

void
main(void)
{
#if defined(FILTER)
	// The scene times the first colour, and added to it the scene half a pixel on, smoothed, times the second
	ivec3 a = ivec3(texelFetch(tex0, ivec2(gl_FragCoord.xy), 0).rgb*255.0 + 0.5);
	ivec3 b = whole(scene(position() + 1.0));
	a = min(a*u_color1.rgb >> 7, 255);
	b = min(b*u_color2.rgb >> 7, 255);
	fragColor = vec4(vec3(min(a + (b*u_color2.w >> 7), 255))/255.0, 1.0);
#elif defined(HALF)
	// 640x448 to 321x225
	vec2 p = gl_FragCoord.xy - 0.5;
	fragColor = vec4(scene(2.5 + p*vec2(638.0/321.0, 446.0/225.0)), 1.0);
#elif defined(QUARTER)
	// That to 161x113, and only what is brighter than half the limit
	vec2 p = gl_FragCoord.xy - 0.5;
	p = 2.5 + p*vec2(318.0/161.0, 222.0/113.0);
	ivec3 c = whole(textureLod(tex0, p/vec2(textureSize(tex0, 0)), 0.0).rgb);
	fragColor = vec4(vec3(clamp(2*c - u_level.x, 0, 255))/255.0, 1.0);
#elif defined(GLOW)
	ivec3 c = ivec3(texelFetch(tex0, ivec2(gl_FragCoord.xy), 0).rgb*255.0 + 0.5);
	vec2 p = 0.5 + position()/4.0;
	ivec3 glow = whole(textureLod(tex1, p/vec2(textureSize(tex1, 0)), 0.0).rgb);
	fragColor = vec4(vec3(min(c + (glow*u_level.y >> 7), 255))/255.0, 1.0);
#else	// HAZE, blended; the GS drops the fraction where blending here rounds
	float strength = float(u_level.z)/128.0;
	fragColor = vec4(max(vec3(whole(textureLod(tex0, v_uv, 0.0).rgb)) - 0.48/strength, 0.0)/255.0, strength);
#endif
}
