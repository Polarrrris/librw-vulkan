// What the PS2's video output does with the finished picture, scaled to the window. For both renderers: output.frag
// (III, Vice City and games that do the GS's maths themselves) and ps2.frag (San Andreas). They have the sampler
// "scene" and say, as constants or macros:
// FLICKER: both read circuits, one line apart, blended
// BITS16: a dithered 16 bit frame buffer
// NEAREST: hard pixels (without BITS16 that's the sampler's)
// SHOWN16: the original shows a 16 bit frame buffer. San Andreas does; III's and Vice City's have 32 bits
// BOTTOM_UP: the scene's first row is the bottom one

// DIMX that RW's PS2 driver sets, 0x6071243571603524
const int dimx[16] = int[16](
	-4,  2, -3,  3,
	 0, -2,  1, -1,
	-3,  3, -4,  2,
	 1, -1,  0, -2);

vec3
ps2Pixel(ivec2 p)
{
	ivec2 size = textureSize(scene, 0);
	p = clamp(p, ivec2(0), size - 1);
	ivec3 c = ivec3(texelFetch(scene, p, 0).rgb*255.0 + 0.5);
	int line = BOTTOM_UP ? size.y - 1 - p.y : p.y;	// from the top, as the GS counts
	c = clamp(c + dimx[(line & 3)*4 + (p.x & 3)], 0, 255) >> 3;
	return vec3(c << 3)/255.0;	// the video output puts nothing in the three bits below
}

vec3
ps2Line(vec2 uv)
{
	if(!BITS16){
		vec3 c = texture(scene, uv).rgb;
		// As dark as the 16 bits leave it on average: half a step lost, and half of 255 by the pattern
		return SHOWN16 ? max(c - 4.0/255.0, 0.0) : c;
	}
	vec2 p = uv*vec2(textureSize(scene, 0));
	if(NEAREST)
		return ps2Pixel(ivec2(floor(p)));
	p -= 0.5;
	ivec2 i = ivec2(floor(p));
	vec2 f = p - vec2(i);
	return mix(mix(ps2Pixel(i), ps2Pixel(i + ivec2(1, 0)), f.x),
		mix(ps2Pixel(i + ivec2(0, 1)), ps2Pixel(i + ivec2(1, 1)), f.x), f.y);
}

vec3
ps2Output(vec2 uv)
{
	vec3 c = ps2Line(uv);
	if(FLICKER)
		c = (c + ps2Line(uv + vec2(0.0, (BOTTOM_UP ? -1.0 : 1.0)/float(textureSize(scene, 0).y))))*0.5;
	return c;
}
