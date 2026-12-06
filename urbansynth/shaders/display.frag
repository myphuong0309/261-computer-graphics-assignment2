#version 330 core
// Interactive viewer: shows one of the render targets on screen.
in vec2 v_uv;
out vec4 fragColor;

uniform int  u_mode;              // 0 rgb, 1 depth, 2 semantic, 3 instance, 4 overlay image
uniform sampler2D  u_rgb;
uniform usampler2D u_ids;
uniform sampler2D  u_depth;
uniform sampler2D  u_lut;         // label id -> semantic colour (width = max id + 1)
uniform sampler2D  u_overlay;
uniform float u_maxDepth;
uniform uint  u_selected;         // label id of the selected object (0 = none)

vec3 turbo(float x) {             // polynomial approximation of the Turbo colormap
    x = clamp(x, 0.0, 1.0);
    vec4 kr = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    vec4 kg = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    vec4 kb = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    vec2 kr2 = vec2(-152.94239396, 59.28637943);
    vec2 kg2 = vec2(4.27729857, 2.82956604);
    vec2 kb2 = vec2(-89.90310912, 27.34824973);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x);
    vec2 v2 = v4.zw * v4.z;
    return vec3(dot(v4, kr) + dot(v2, kr2), dot(v4, kg) + dot(v2, kg2), dot(v4, kb) + dot(v2, kb2));
}

vec3 idColor(uint id) {
    uint h = id * 2654435761u;
    return vec3(float((h >> 8) & 255u), float((h >> 16) & 255u), float((h >> 24) & 255u)) / 255.0 * 0.8 + 0.2;
}

void main() {
    ivec2 px = ivec2(v_uv * vec2(textureSize(u_ids, 0)));
    uint id = texelFetch(u_ids, px, 0).r;
    vec3 c;
    if (u_mode == 0) {
        c = texture(u_rgb, v_uv).rgb;
    } else if (u_mode == 1) {
        float d = texture(u_depth, v_uv).r;
        c = d <= 0.0 ? vec3(0.0) : turbo(1.0 - clamp(log(1.0 + d) / log(1.0 + u_maxDepth), 0.0, 1.0));
    } else if (u_mode == 2) {
        int w = textureSize(u_lut, 0).x;
        c = texelFetch(u_lut, ivec2(min(int(id), w - 1), 0), 0).rgb;
    } else if (u_mode == 3) {
        c = id == 0u ? vec3(0.0) : idColor(id);
    } else {
        c = texture(u_overlay, v_uv).rgb;
    }
    if (u_selected != 0u && id == u_selected) {
        c = mix(c, vec3(1.0, 0.85, 0.1), 0.45);
    }
    fragColor = vec4(c, 1.0);
}
