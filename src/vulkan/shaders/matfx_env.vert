#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "header_vs.glsl"

layout(location = ATTRIB_POS) in vec3 in_pos;
layout(location = ATTRIB_NORMAL) in vec3 in_normal;
layout(location = ATTRIB_COLOR) in vec4 in_color;
layout(location = ATTRIB_TEXCOORDS0) in vec2 in_tex0;

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_tex0;
layout(location = 2) out float v_fog;
layout(location = 3) out vec4 v_envColor;
layout(location = 4) out vec2 v_tex1;
#ifdef GS
layout(location = 7) out vec4 v_envColorP;
#endif

void
main(void)
{
	vec4 Vertex = u_world * vec4(in_pos, 1.0);
	gl_Position = u_proj * u_view * Vertex;
	vec3 Normal = mat3(u_world) * in_normal;

	v_tex0 = in_tex0;
	v_tex1 = (u_texMatrix * vec4(Normal, 1.0)).xy;

	v_color = in_color;
	v_color.rgb += u_ambLight.rgb*surfAmbient;
	v_color.rgb += DoDynamicLight(Vertex.xyz, Normal)*surfDiffuse;
	v_color = clamp(v_color, 0.0, 1.0);
	v_envColor = max(v_color, u_colorClamp) * u_envColor;
	v_color *= u_matColor;

	v_fog = DoFog(gl_Position.w);
	FIXCLIP();
	GSOUT();
#ifdef GS
	v_envColorP = v_envColor;
#endif
}
