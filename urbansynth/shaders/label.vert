#version 330 core
// Label pass vertex shader: identical transform to the beauty pass so labels align
// pixel-exactly with the RGB image.  gl_Position is declared invariant because the
// amodal (occlusion) pass draws each object twice and relies on equal depths.
layout(location = 0) in vec3 a_pos;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out float v_viewDepth;
invariant gl_Position;

void main() {
    vec4 vp = u_view * u_model * vec4(a_pos, 1.0);
    v_viewDepth = -vp.z;                 // metric z-depth along the optical axis
    gl_Position = u_proj * vp;
}
