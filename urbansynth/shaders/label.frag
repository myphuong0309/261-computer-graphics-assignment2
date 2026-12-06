#version 330 core
// Label pass: multiple render targets
//   location 0 -> R32UI  : per-frame label id (instance or stuff part)
//   location 1 -> R32F   : linear depth in metres (perspective-correct interpolation)
in float v_viewDepth;

uniform uint u_labelId;

layout(location = 0) out uint o_id;
layout(location = 1) out float o_depth;

void main() {
    o_id = u_labelId;
    o_depth = v_viewDepth;
}
