#version 450
// PS2 mode: scales the scene to the screen
layout(set = 0, binding = 0) uniform sampler2D scene;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

void
main(void)
{
	fragColor = vec4(texture(scene, v_uv).rgb, 1.0);
}
