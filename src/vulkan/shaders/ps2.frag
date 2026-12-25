#version 450
// The PS2 picture (hosted/picture.cpp): what the console's video output does with the scene, scaled to the back buffer.
// FLICKER: both read circuits, one line apart, blended. COLORS16: a dithered 16 bit frame buffer. NEAREST: hard texels
// (without COLORS16 that's the sampler's).
layout(set = 0, binding = 1) uniform sampler2D scene;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

#ifdef COLORS16
// DIMX that RW's PS2 driver sets, 0x6071243571603524
const int dimx[16] = int[16](
	-4,  2, -3,  3,
	 0, -2,  1, -1,
	-3,  3, -4,  2,
	 1, -1,  0, -2);

vec3
pixel(ivec2 p)
{
	ivec2 size = textureSize(scene, 0);
	p = clamp(p, ivec2(0), size - 1);
	ivec3 c = ivec3(texelFetch(scene, p, 0).rgb*255.0 + 0.5);
	int line = size.y - 1 - p.y;	// from the top, as the GS counts
	c = clamp(c + dimx[(line & 3)*4 + (p.x & 3)], 0, 255) >> 3;
	return vec3(c << 3)/255.0;	// the video output puts nothing in the three bits below
}
#endif

vec3
line(vec2 uv)
{
#ifndef COLORS16
	// As dark as the 16 bits leave it on average: half a step lost, and half of 255 by the pattern
	return max(texture(scene, uv).rgb - 4.0/255.0, 0.0);
#else
	vec2 p = uv*vec2(textureSize(scene, 0));
#ifdef NEAREST
	return pixel(ivec2(floor(p)));
#else
	p -= 0.5;
	ivec2 i = ivec2(floor(p));
	vec2 f = p - vec2(i);
	return mix(mix(pixel(i), pixel(i + ivec2(1, 0)), f.x),
		mix(pixel(i + ivec2(0, 1)), pixel(i + ivec2(1, 1)), f.x), f.y);
#endif
#endif
}

void
main(void)
{
	// present.vert turns the picture over for the window; both images here have the bottom row first
	vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
	vec3 c = line(uv);
#ifdef FLICKER
	c = (c + line(uv - vec2(0.0, 1.0/float(textureSize(scene, 0).y))))*0.5;
#endif
	fragColor = vec4(c, 1.0);
}
