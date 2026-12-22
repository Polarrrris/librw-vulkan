#version 450
// Texture times vertex colour, constant fog, then the D3D9 alpha test.
layout(std140, set = 0, binding = 0) uniform Screen {
	vec4 u_scale;
	vec4 u_offset;
	vec4 u_fog;
	float u_alphaRef;
};

layout(location = 0) in vec4 v_color;
#ifdef TEXTURED
layout(set = 0, binding = 1) uniform sampler2D tex0;
layout(location = 1) in vec2 v_tex0;
#endif
layout(location = 0) out vec4 fragColor;

void
main(void)
{
	vec4 color = v_color;
#ifdef TEXTURED
	color *= texture(tex0, v_tex0);
#endif
	color.rgb = mix(color.rgb, u_fog.rgb, u_fog.a);
#ifdef ALPHA_TEST
	if(color.a < u_alphaRef)
		discard;
#endif
	fragColor = color;
}
