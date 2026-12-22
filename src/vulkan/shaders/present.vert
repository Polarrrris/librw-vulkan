#version 450
layout(location = 0) out vec2 v_uv;

void
main(void)
{
	vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
	gl_Position = vec4(p*2.0 - 1.0, 0.0, 1.0);
	// The scene's first row is the bottom one.
	v_uv = vec2(p.x, 1.0 - p.y);
}
