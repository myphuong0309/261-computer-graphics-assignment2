#version 330 core
// Beauty pass vertex shader: model -> world -> view -> clip
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec3 a_color;

uniform mat4 u_model;
uniform mat3 u_normalMat;     // inverse-transpose of the model matrix (handles non-uniform scale)
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_worldPos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
out vec3 v_localPos;      // model space (box projection of UV-less meshes)
out vec3 v_localNormal;

void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_worldPos = wp.xyz;
    v_normal = u_normalMat * a_normal;
    v_uv = a_uv;
    v_color = a_color;
    v_localPos = a_pos;
    v_localNormal = a_normal;
    gl_Position = u_proj * u_view * wp;
}
