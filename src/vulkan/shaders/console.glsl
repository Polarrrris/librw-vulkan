// The block of hosted/console.cpp's passes.
layout(std140, set = 0, binding = 0) uniform Pass {
	vec4 u_size;	// the scene's size in pixels, and how many of the console's one pixel is
	ivec4 u_color1;
	ivec4 u_color2;	// w: its strength, 128 is 1.0
	ivec4 u_level;	// the glow's limit and strength; the haze's strength
	ivec4 u_haze;	// a sprite's size, and that of what it shows
	ivec4 u_sprites[180];	// x and y of both
};
