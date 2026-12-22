#version 450
layout(set = 0, binding = 1) uniform sampler2D scene;
// 256 entries. SMOOTH: high bytes in the first row, low bytes in the second.
layout(set = 0, binding = 2) uniform sampler2D table;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

#ifdef FXAA
vec3
antialias(vec2 uv, vec2 texel)
{
	const vec3 weights = vec3(0.299, 0.587, 0.114);
	vec3 m = texture(scene, uv).rgb;
	float lm = dot(m, weights);
	float lnw = dot(texture(scene, uv + vec2(-1.0, -1.0)*texel).rgb, weights);
	float lne = dot(texture(scene, uv + vec2( 1.0, -1.0)*texel).rgb, weights);
	float lsw = dot(texture(scene, uv + vec2(-1.0,  1.0)*texel).rgb, weights);
	float lse = dot(texture(scene, uv + vec2( 1.0,  1.0)*texel).rgb, weights);
	float lmin = min(lm, min(min(lnw, lne), min(lsw, lse)));
	float lmax = max(lm, max(max(lnw, lne), max(lsw, lse)));
	if(lmax - lmin < max(0.0312, lmax*0.125))
		return m;
	vec2 dir = vec2((lsw + lse) - (lnw + lne), (lnw + lsw) - (lne + lse));
	float reduce = max((lnw + lne + lsw + lse)*(0.25/8.0), 1.0/128.0);
	dir = clamp(dir/(min(abs(dir.x), abs(dir.y)) + reduce), vec2(-8.0), vec2(8.0))*texel;
	vec3 a = 0.5*(texture(scene, uv + dir*(1.0/3.0 - 0.5)).rgb + texture(scene, uv + dir*(2.0/3.0 - 0.5)).rgb);
	vec3 b = a*0.5 + 0.25*(texture(scene, uv - dir*0.5).rgb + texture(scene, uv + dir*0.5).rgb);
	float lb = dot(b, weights);
	return lb < lmin || lb > lmax ? a : b;
}
#endif

#ifdef SMOOTH
vec3
entry(float i)
{
	float u = (i + 0.5)/256.0;
	vec3 high = floor(texture(table, vec2(u, 0.25)).rgb*255.0 + 0.5);
	vec3 low = floor(texture(table, vec2(u, 0.75)).rgb*255.0 + 0.5);
	return (high*256.0 + low)/65535.0;
}

vec3
ramp(vec3 c)
{
	vec3 x = clamp(c, 0.0, 1.0)*255.0;
	vec3 i = floor(x);
	vec3 f = x - i;
	vec3 j = min(i + 1.0, vec3(255.0));
	return vec3(mix(entry(i.r).r, entry(j.r).r, f.r),
	            mix(entry(i.g).g, entry(j.g).g, f.g),
	            mix(entry(i.b).b, entry(j.b).b, f.b));
}

float
noise(vec2 p)
{
	return fract(52.9829189*fract(dot(p, vec2(0.06711056, 0.00583715))));
}
#endif

void
main(void)
{
#ifdef FXAA
	vec3 c = antialias(v_uv, 1.0/vec2(textureSize(scene, 0)));
#else
	vec3 c = texture(scene, v_uv).rgb;
#endif
#ifdef SMOOTH
	float n = noise(gl_FragCoord.xy) + noise(gl_FragCoord.xy + vec2(47.0, 17.0)) - 1.0;
	fragColor = vec4(ramp(c) + n/255.0, 1.0);
#else
	c = c*(255.0/256.0) + 0.5/256.0;
	fragColor = vec4(texture(table, vec2(c.r, 0.5)).r, texture(table, vec2(c.g, 0.5)).g,
	                 texture(table, vec2(c.b, 0.5)).b, 1.0);
#endif
}
