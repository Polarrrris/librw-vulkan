#version 450
// PS2 mode: what the video output does with the scene, scaled to the screen
layout(set = 0, binding = 0) uniform sampler2D scene;

layout(constant_id = 0) const bool FLICKER = true;	// both read circuits, one line apart, blended
layout(constant_id = 1) const bool BITS16 = false;	// dithered 16 bit frame buffer
layout(constant_id = 2) const bool NEAREST = false;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

// DIMX that RW's PS2 driver sets, 0x6071243571603524
const int dimx[16] = int[16](
	-4,  2, -3,  3,
	 0, -2,  1, -1,
	-3,  3, -4,  2,
	 1, -1,  0, -2);

vec3
pixel(ivec2 p)
{
	p = clamp(p, ivec2(0), textureSize(scene, 0) - 1);
	ivec3 c = ivec3(texelFetch(scene, p, 0).rgb*255.0 + 0.5);
	c = clamp(c + dimx[(p.y & 3)*4 + (p.x & 3)], 0, 255) >> 3;
	return vec3(c)/31.0;
}

vec3
line(vec2 uv)
{
	if(!BITS16)
		return texture(scene, uv).rgb;
	vec2 p = uv*vec2(textureSize(scene, 0));
	if(NEAREST)
		return pixel(ivec2(floor(p)));
	p -= 0.5;
	ivec2 i = ivec2(floor(p));
	vec2 f = p - vec2(i);
	return mix(mix(pixel(i), pixel(i + ivec2(1, 0)), f.x),
		mix(pixel(i + ivec2(0, 1)), pixel(i + ivec2(1, 1)), f.x), f.y);
}

void
main(void)
{
	vec3 c = line(v_uv);
	if(FLICKER)
		c = (c + line(v_uv + vec2(0.0, 1.0/float(textureSize(scene, 0).y))))*0.5;
	fragColor = vec4(c, 1.0);
}
