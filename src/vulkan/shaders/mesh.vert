#version 450
#extension GL_GOOGLE_include_directive : require
#include "mesh.glsl"
// D3D9's fixed function, as PC's pipelines set it up: vertex lighting with directional
// lights, linear fog, a texture transform, and texture stage 1 for reflections and overlays.
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_tex0;
layout(location = 2) in vec3 in_normal;
layout(location = 3) in vec4 in_color;
#ifdef SKIN
layout(location = 4) in vec4 in_weights;
layout(location = 5) in uvec4 in_bones;
#endif
layout(location = 7) in vec2 in_tex1;

// a pass over the same mesh meets the same depths
invariant gl_Position;
layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_tex0;
layout(location = 2) out vec3 v_env;
layout(location = 3) out vec3 v_specular;
layout(location = 4) out float v_fog;
#ifdef GS
// Interpolated on the screen, as the GS does; v_clip.x goes over to the true values where the console's VU would have
// cut the triangle at the view's edge (header_vs.glsl)
layout(location = 5) out vec4 v_colorP;
layout(location = 6) out vec2 v_clip;
#endif

void
main(void)
{
#ifdef SKIN
	// Each bone is the three rows of a 3x4 matrix, so the position multiplies from the left.
	uvec4 bone = in_bones*3u;
	mat4 skin;
	for(int i = 0; i < 3; i++) {
		skin[i] = u_bones[bone.x+i]*in_weights.x + u_bones[bone.y+i]*in_weights.y + u_bones[bone.z+i]*in_weights.z;
		if(FOUR_WEIGHTS)
			skin[i] += u_bones[bone.w+i]*in_weights.w;
	}
	skin[3] = vec4(0.0, 0.0, 0.0, 1.0);
	vec4 world = u_world*(vec4(in_pos, 1.0)*skin);
	vec3 normal = LIT ? mat3(u_world)*(in_normal*mat3(skin)) : mat3(u_world)*in_normal;
#else
	vec4 world = u_world*vec4(in_pos, 1.0);
	vec3 normal = mat3(u_world)*in_normal;
#endif
	vec4 position = u_projection*(u_view*world);

	vec4 color = VERTEX_COLOR ? in_color : u_globalColor;
	if(LIT) {
		vec3 ambient = COLOR_AMBIENT ? color.rgb : u_ambient.rgb;
		vec3 light = (COLOR_EMISSIVE ? color.rgb : u_emissive.rgb) + u_ambientLight.rgb*ambient;
		vec3 diffuse = vec3(0.0);
		for(uint i = 0u; i < LIGHTS; i++)
			diffuse += max(dot(u_lightDirection[i].xyz, normal), 0.0)*u_lightColor[i].rgb;
		light += diffuse*u_diffuse.rgb;
		if(SPECULAR)
			light += u_specularDirection.w*ambient +
				max(dot(u_specularDirection.xyz, normal), 0.0)*u_specularColor.w*u_diffuse.rgb;
		color = vec4(clamp(light, 0.0, 1.0 + u_emissive.w), u_diffuse.a);
	}
	v_color = color;

	v_tex0 = in_tex0;
	if(TEXTURE_MATRIX)
		v_tex0 = vec2(dot(vec3(in_tex0, 1.0), u_textureU.xyz), dot(vec3(in_tex0, 1.0), u_textureV.xyz));

	v_env = vec3(0.0, 0.0, 1.0);
	if(CONSOLE_PASS) {
		// As the console's vehicle program: a colour for the whole mesh, and the map where the camera-space
		// normal (z into the screen) points, moved by the second coordinates; or where the light is reflected
		// to, and only at the vertices that reflect it towards the viewer.
		vec3 way = mat3(u_view)*normal*vec3(1.0, 1.0, -1.0);
		v_color = vec4(u_envCombine.xxx, 0.0);
		if(u_envCombine.y > 0.5) {
			vec3 l = mat3(u_view)*u_specularDirection.xyz*vec3(1.0, 1.0, -1.0);
			way = l - 2.0*dot(way, l)*way;
			if(way.z >= 0.0)
				v_color = vec4(0.0);
		}
		v_env = vec3(dot(vec4(way, 1.0), u_envU) + in_tex1.x*u_envW.x,
			dot(vec4(way, 1.0), u_envV) + in_tex1.y*u_envW.y, 1.0);
	} else if(ENV_NORMAL || ENV_TEXCOORD) {
		// D3D9's camera space looks down +z.
		vec4 coord = ENV_TEXCOORD ? vec4(in_tex1, 1.0, 1.0) :
			vec4(mat3(u_view)*normal*vec3(1.0, 1.0, -1.0), 1.0);
		v_env = vec3(dot(coord, u_envU), dot(coord, u_envV), dot(coord, u_envW));
	}

	// The viewer is at infinity (D3DRS_LOCALVIEWER off).
	v_specular = vec3(0.0);
	if(SPECULAR) {
		vec3 n = normalize(mat3(u_view)*normal);
		vec3 l = normalize(mat3(u_view)*u_specularDirection.xyz);
		vec3 h = normalize(l + vec3(0.0, 0.0, 1.0));
		if(dot(n, l) > 0.0)
			v_specular = u_specularColor.rgb*pow(max(dot(n, h), 0.0), u_specularPower.x);
	}

	// Not clamped here: a triangle that reaches nearer than the fog's start would be fogged all over.
	v_fog = FOG ? (position.w - u_fog.x)*u_fog.y : 0.0;
	gl_Position = vec4(position.xy, (position.z + position.w)*0.5, position.w);
#ifdef GS
	v_fog = clamp(v_fog, 0.0, 1.0);
	v_colorP = v_color;
	v_clip = vec2(gl_Position.w <= 0.0 || gl_Position.z < 0.0 ? 1.0 :
		clamp((max(abs(position.x), abs(position.y))/position.w - 1.0)*2.0, 0.0, 1.0), v_fog);
#endif
}
