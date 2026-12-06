#version 330 core
// Background: reconstruct the view ray of each pixel and evaluate the analytic sky.
#include "common.glsl"

in vec2 v_ndc;
out vec4 fragColor;
uniform mat4 u_invViewProj;   // inverse(projection * rotation-only view)

void main() {
    vec4 p = u_invViewProj * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(p.xyz / p.w);
    vec3 col = skyRadiance(dir, true);
    fragColor = vec4(encodeSRGB(toneMap(col * u_exposure)), 1.0);
}
