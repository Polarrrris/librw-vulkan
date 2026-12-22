#define ATTRIB_POS	0
#define ATTRIB_NORMAL	1
#define ATTRIB_COLOR	2
#define ATTRIB_WEIGHTS	3
#define ATTRIB_INDICES	4
#define ATTRIB_TEXCOORDS0	5
#define ATTRIB_TEXCOORDS1	6

vec3 DoDynamicLight(vec3 V, vec3 N)
{
	vec3 color = vec3(0.0, 0.0, 0.0);
	for(int i = 0; i < MAX_LIGHTS; i++){
		if(u_lightParams[i].x == 0.0)
			break;
#ifdef DIRECTIONALS
		if(u_lightParams[i].x == 1.0){
			// direct
			float l = max(0.0, dot(N, -u_lightDirection[i].xyz));
			color += l*u_lightColor[i].rgb;
		}else
#endif
#ifdef POINTLIGHTS
		if(u_lightParams[i].x == 2.0){
			// point
			vec3 dir = V - u_lightPosition[i].xyz;
			float dist = length(dir);
			float atten = max(0.0, (1.0 - dist/u_lightParams[i].y));
			float l = max(0.0, dot(N, -normalize(dir)));
			color += l*u_lightColor[i].rgb*atten;
		}else
#endif
#ifdef SPOTLIGHTS
		if(u_lightParams[i].x == 3.0){
			// spot
			vec3 dir = V - u_lightPosition[i].xyz;
			float dist = length(dir);
			float atten = max(0.0, (1.0 - dist/u_lightParams[i].y));
			dir /= dist;
			float l = max(0.0, dot(N, -dir));
			float pcos = dot(dir, u_lightDirection[i].xyz);	// cos to point
			float ccos = -u_lightParams[i].z;
			float falloff = (pcos-ccos)/(1.0-ccos);
			if(falloff < 0.0)	// outside of cone
				l = 0.0;
			l *= max(falloff, u_lightParams[i].w);
			return l*u_lightColor[i].rgb*atten;
		}else
#endif
			;
	}
	return color;
}

float DoFog(float w)
{
	return clamp((w - u_fogEnd)*u_fogRange, u_fogDisable, 1.0);
}

// GL clip space has z in [-w,w], Vulkan wants [0,w].
// Y is flipped with a negative viewport height instead.
#define FIXCLIP() gl_Position.z = (gl_Position.z + gl_Position.w)*0.5

#ifdef GS
// The GS interpolates colour and fog linearly on the screen, but only after VU1 has cut
// the triangle at the edges of the view, where the new vertices get their true values.
// Here nothing is cut: v_clip.x says how far a vertex lies outside, and the fragment
// shader goes over to the perspective values with it. It is 0 along an edge that has
// both ends in view, so neighbouring triangles still meet in the same colour.
layout(location = 5) out vec4 v_colorP;
layout(location = 6) out vec2 v_clip;
float Outside(vec4 p)
{
	if(p.w <= 0.0 || p.z < 0.0) return 1.0;
	return clamp((max(abs(p.x), abs(p.y))/p.w - 1.0)*2.0, 0.0, 1.0);
}
#define GSOUT() v_colorP = v_color; v_clip = vec2(Outside(gl_Position), v_fog)
#else
#define GSOUT()
#endif
