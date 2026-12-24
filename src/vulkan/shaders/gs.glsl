// PS2 mode: the integer math of the Graphics Synthesizer. Colours are 0..255, and 0x80 is
// 1.0 for alpha and for the vertex colour that scales a texture.
// RW's PS2 pipelines scale vertex colours by 128/255 when there's a texture.
#ifndef GS_UNTEXTURED	// the borrowed renderer's shaders (mesh.frag, screen.frag) say it themselves
#define GS_UNTEXTURED (u_alphaRef.z)
#define GS_FOG_OFF (u_fogDisable != 0.0)
#endif
#ifndef GS_COLOR_MAX	// SA's lights go up to twice a texture's colour, RW's own pipelines end at it
#define GS_COLOR_MAX 1.0
#endif

// a little added so that an interpolated 1.0 doesn't become 127
ivec3 gsFloor(vec3 v) { return ivec3(floor(v + 0.02)); }
int gsFloor(float v) { return int(floor(v + 0.02)); }

// TEX0.TFX = MODULATE
ivec4 gsModulate(vec4 tex, vec4 v)
{
	ivec4 c;
	v = clamp(v, 0.0, GS_COLOR_MAX);
	ivec3 t = ivec3(tex.rgb*255.0 + 0.5);
	c.rgb = GS_UNTEXTURED != 0.0 ? min(gsFloor(v.rgb*255.0), ivec3(255)) :
		min((t*gsFloor(v.rgb*128.0)) >> 7, ivec3(255));
	c.a = (int(tex.a*128.0 + 0.5)*gsFloor(min(v.a, 1.0)*128.0)) >> 7;
	return c;
}

ivec3 gsFog(ivec3 c, vec3 fogColor, float fog)
{
	if(GS_FOG_OFF)
		return c;
	int f = gsFloor(clamp(fog, 0.0, 1.0)*255.0);
	return (f*c + (256 - f)*ivec3(fogColor*255.0 + 0.5)) >> 8;
}
