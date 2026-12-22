#version 450
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
#include "header_vs.glsl"

layout(set = 0, binding = 3, std140) uniform Bones
{
	mat4 u_boneMatrices[64];
};

layout(location = ATTRIB_POS) in vec3 in_pos;
layout(location = ATTRIB_NORMAL) in vec3 in_normal;
layout(location = ATTRIB_COLOR) in vec4 in_color;
layout(location = ATTRIB_WEIGHTS) in vec4 in_weights;
layout(location = ATTRIB_INDICES) in uvec4 in_indices;
layout(location = ATTRIB_TEXCOORDS0) in vec2 in_tex0;

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_tex0;
layout(location = 2) out float v_fog;

void
main(void)
{
	vec3 SkinVertex = vec3(0.0, 0.0, 0.0);
	vec3 SkinNormal = vec3(0.0, 0.0, 0.0);
	for(int i = 0; i < 4; i++){
		SkinVertex += (u_boneMatrices[in_indices[i]] * vec4(in_pos, 1.0)).xyz * in_weights[i];
		SkinNormal += (mat3(u_boneMatrices[in_indices[i]]) * in_normal) * in_weights[i];
	}

	vec4 Vertex = u_world * vec4(SkinVertex, 1.0);
	gl_Position = u_proj * u_view * Vertex;
	vec3 Normal = mat3(u_world) * SkinNormal;

	v_tex0 = in_tex0;

	v_color = in_color;
	v_color.rgb += u_ambLight.rgb*surfAmbient;
	v_color.rgb += DoDynamicLight(Vertex.xyz, Normal)*surfDiffuse;
	v_color = clamp(v_color, 0.0, 1.0);
	v_color *= u_matColor;

	// sic: GL3 skin shader uses z here
	v_fog = DoFog(gl_Position.z);
	FIXCLIP();
	GSOUT();
}
