#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "header_vs.glsl"

layout(location = ATTRIB_POS) in vec3 in_pos;
layout(location = ATTRIB_COLOR) in vec4 in_color;
layout(location = ATTRIB_TEXCOORDS0) in vec2 in_tex0;

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_tex0;
layout(location = 2) out float v_fog;

void
main(void)
{
	vec4 Vertex = u_world * vec4(in_pos, 1.0);
	vec4 CamVertex = u_view * Vertex;
	gl_Position = u_proj * CamVertex;
	v_color = in_color;
	v_tex0 = in_tex0;
	v_fog = DoFog(gl_Position.w);
	FIXCLIP();
	GSOUT();
}
