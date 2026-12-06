#version 330 core
// Heads-up display: text panel rasterised with Pillow, alpha-blended over the view.
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_hud;
uniform vec4 u_rect;      // x, y, w, h in NDC-uv space [0,1] (origin bottom-left)

void main() {
    vec2 uv = (v_uv - u_rect.xy) / u_rect.zw;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) discard;
    fragColor = texture(u_hud, vec2(uv.x, 1.0 - uv.y));
}
