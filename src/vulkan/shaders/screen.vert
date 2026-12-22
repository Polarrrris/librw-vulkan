#version 450
// Pretransformed 2D geometry for a borrowed renderer. Clip space has Vulkan's
// 0..1 depth and the host image's row order; W is always one.
layout(std140, set = 0, binding = 0) uniform Screen {
	vec4 u_scale;
	vec4 u_offset;
	vec4 u_fog;
	float u_alphaRef;
};

layout(location = 0) in vec3 in_pos;
layout(location = 3) in vec4 in_color;
layout(location = 0) out vec4 v_color;
#ifdef TEXTURED
layout(location = 1) in vec2 in_tex0;
layout(location = 1) out vec2 v_tex0;
#endif

void
main(void)
{
	gl_Position = vec4(in_pos*u_scale.xyz + u_offset.xyz, 1.0);
	v_color = in_color;
#ifdef TEXTURED
	v_tex0 = in_tex0;
#endif
}
