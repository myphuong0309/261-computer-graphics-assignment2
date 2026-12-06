#version 330 core
// Beauty pass: Blinn-Phong + hemispheric ambient + PCF shadow map + point lights
//              + Fresnel sky reflection + emissive + exponential fog + ACES tone mapping.
#include "common.glsl"

in vec3 v_worldPos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;
in vec3 v_localPos;
in vec3 v_localNormal;
out vec4 fragColor;

// material (colours are linear)
uniform vec3  u_kd;
uniform vec3  u_ks;
uniform vec3  u_ke;
uniform float u_ns;
uniform float u_reflectivity;
uniform bool  u_hasTex;
uniform sampler2D u_tex;
uniform bool  u_useVColor;
uniform int   u_uvMode;        // 0 = mesh UVs, 1 = world-space planar mapping, 2 = model-space box projection
uniform vec2  u_uvScale;       // texture repeats per metre in world / box mode
uniform vec2  u_uvOffset;      // added after scaling (box mode: maps the bounding box to [0,1])
uniform bool  u_facade;        // building facade: roof colour + lit windows (+ shop/floor split)
uniform int   u_facadeMode;    // 0 = procedural (shop front + repeated floor), 1 = photographic tile
uniform vec2  u_facadeCells;   // photo tile: window columns, floors
uniform float u_objectSeed;    // per-instance constant (lit-window pattern differs per building)
uniform vec3  u_roofColor;

// scene
uniform vec3  u_camPos;
uniform vec3  u_ambientSky;
uniform vec3  u_ambientGround;
uniform float u_fogDensity;
uniform float u_windowLights;  // fraction of lit windows (night)
uniform sampler2DShadow u_shadowMap;
uniform bool  u_shadows;
uniform mat4  u_lightVP;
uniform float u_shadowTexel;   // 1 / shadow map size
uniform float u_shadowWorldTexel;
uniform int   u_numLights;
uniform vec3  u_lightPos[16];
uniform vec3  u_lightColor[16];

float shadowPCF(vec3 n, float ndl) {
    // normal-offset shadow mapping: push the lookup point along the normal to avoid acne
    vec3 wp = v_worldPos + n * u_shadowWorldTexel * (1.5 + 2.0 * (1.0 - ndl));
    vec4 ls = u_lightVP * vec4(wp, 1.0);
    vec3 p = ls.xyz / ls.w * 0.5 + 0.5;
    if (p.z >= 1.0 || p.x <= 0.0 || p.x >= 1.0 || p.y <= 0.0 || p.y >= 1.0) return 1.0;
    float ref = p.z - 0.0002;
    float s = 0.0;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            s += texture(u_shadowMap, vec3(p.xy + vec2(x, y) * u_shadowTexel, ref));
    return s / 9.0;
}

void main() {
    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) n = -n;                   // two-sided lighting (open meshes, planes)

    vec3 albedo = u_kd;
    if (u_useVColor) albedo *= v_color;
    float windowMask = 0.0;
    vec2 cell = vec2(0.0);
    vec2 inCell = vec2(0.5);                       // position inside a window cell (photo facades)
    vec3 texRGB = vec3(0.0);
    bool roof = false;

    if (u_hasTex) {
        vec4 t;
        if (u_uvMode == 1) {
            vec3 an = abs(n);
            if (an.y > 0.5) {                          // horizontal surface: project on XZ
                if (u_facade) { roof = true; t = vec4(1.0); }
                else t = texture(u_tex, v_worldPos.xz * u_uvScale);
            } else {                                   // vertical surface: project on XY or ZY
                float hc = (an.x > an.z) ? v_worldPos.z : v_worldPos.x;
                vec2 uv = vec2(hc, v_worldPos.y) * u_uvScale;
                if (u_facade && u_facadeMode == 1) {
                    // photographic facade (ambientCG): the tile repeats over all floors; alpha = window mask
                    t = texture(u_tex, uv);
                    cell = floor(uv * u_facadeCells) + u_objectSeed * vec2(13.0, 7.0);
                    inCell = fract(uv * u_facadeCells);
                } else if (u_facade) {
                    // texture: lower half = ground-floor shop front, upper half = one floor bay
                    float fl = uv.y;
                    vec2 tuv = vec2(uv.x, fl < 1.0 ? fl * 0.5 : 0.5 + fract(fl) * 0.5);
                    vec2 cont = vec2(uv.x, fl * 0.5);  // continuous coords for mip selection
                    t = textureGrad(u_tex, tuv, dFdx(cont), dFdy(cont));
                    cell = floor(vec2(uv.x, fl)) + u_objectSeed * vec2(13.0, 7.0);
                } else {
                    t = texture(u_tex, uv);
                }
            }
        } else if (u_uvMode == 2) {
            // box projection for meshes without UVs: the dominant axis of the model-space normal
            // picks the plane; sides use (z, y), front/back (x, y), horizontal faces stay untextured
            vec3 ln = abs(v_localNormal);
            if (ln.y > max(ln.x, ln.z)) t = vec4(1.0);
            else {
                float h = (ln.x >= ln.z) ? v_localPos.z : v_localPos.x;
                t = texture(u_tex, vec2(h, v_localPos.y) * u_uvScale + u_uvOffset);
            }
        } else {
            t = texture(u_tex, v_uv);
        }
        albedo *= t.rgb;
        windowMask = t.a;
        texRGB = t.rgb;
    }
    if (roof) albedo = u_roofColor;

    vec3 V = normalize(u_camPos - v_worldPos);
    float ndl = max(dot(n, u_sunDir), 0.0);
    float sh = (u_shadows && ndl > 0.0) ? shadowPCF(n, ndl) : 1.0;
    vec3 H = normalize(u_sunDir + V);
    float spec = pow(max(dot(n, H), 0.0), u_ns) * (u_ns + 8.0) / 25.0;

    vec3 color = albedo * u_sunColor * ndl * sh;                       // direct sun (Lambert)
    color += u_ks * u_sunColor * spec * ndl * sh * 0.25;                // Blinn-Phong highlight
    color += albedo * mix(u_ambientGround, u_ambientSky, 0.5 + 0.5 * n.y); // hemispheric ambient

    for (int i = 0; i < u_numLights; ++i) {                             // street lamps (night)
        vec3 d = u_lightPos[i] - v_worldPos;
        float dist = length(d);
        vec3 l = d / max(dist, 1e-3);
        float window = clamp(1.0 - pow(dist / 26.0, 4.0), 0.0, 1.0);
        float spot = smoothstep(0.30, 0.80, l.y);                       // downward cone (~37..73 deg)
        float att = spot * window * window / (1.0 + 0.10 * dist * dist);
        float nl = max(dot(n, l), 0.0);
        float sp = pow(max(dot(n, normalize(l + V)), 0.0), u_ns) * 0.2;
        color += (albedo * nl + u_ks * sp * nl) * u_lightColor[i] * att;
    }

    if (u_reflectivity > 0.0) {                                         // glossy sky reflection
        vec3 R = reflect(-V, n);
        float fres = u_reflectivity + (1.0 - u_reflectivity) * pow(1.0 - max(dot(n, V), 0.0), 5.0);
        vec3 env = skyRadiance(R, false) * (R.y < 0.0 ? 0.35 : 1.0);
        color = mix(color, env, clamp(fres * 0.85, 0.0, 0.9));
    }

    color += u_ke;
    if (u_facade && u_windowLights > 0.0 && !roof) {                    // randomly lit windows
        float lit = step(1.0 - u_windowLights, hash12(cell * 1.731 + 0.5));
        vec3 tint = vec3(1.0, 0.72, 0.42);
        float k = 0.25 + 0.3 * hash12(cell + 3.1);
        if (u_facadeMode == 1) {                    // photo facade: warm or cool rooms, ceiling-lit,
            tint = mix(tint, vec3(0.78, 0.86, 1.0), step(0.6, hash12(cell + 7.7)));   // modulated by the glass
            k *= 0.55 * (0.35 + 0.65 * inCell.y) * (0.4 + 1.2 * dot(texRGB, vec3(0.333)));
        }
        color += windowMask * lit * tint * k;
    }

    float dist = length(u_camPos - v_worldPos);
    float fog = exp(-u_fogDensity * dist);
    color = mix(u_horizon, color, fog);

    fragColor = vec4(encodeSRGB(toneMap(color * u_exposure)), 1.0);
}
