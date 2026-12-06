// ---------------------------------------------------------------------------------
// common.glsl - shared by scene.frag and sky.frag (inserted with #include)
// All lighting is computed in linear space; colours are tone mapped + gamma encoded once.
// ---------------------------------------------------------------------------------
uniform vec3  u_sunDir;        // unit vector towards the sun
uniform vec3  u_sunColor;      // linear radiance (colour * intensity)
uniform vec3  u_zenith;        // linear sky colour straight up
uniform vec3  u_horizon;       // linear sky colour at the horizon (also the fog colour)
uniform vec3  u_groundColor;   // linear colour below the horizon
uniform float u_cloudCover;    // 0 = clear, 1 = overcast
uniform vec2  u_cloudOffset;   // random per scene
uniform float u_stars;         // > 0 at night
uniform float u_exposure;

// ACES filmic tone-mapping curve (Narkowicz 2015 fit)
vec3 toneMap(vec3 x) {
    x = max(x, vec3(0.0));
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 encodeSRGB(vec3 c) { return pow(c, vec3(1.0 / 2.2)); }

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1, 0)), u.x),
               mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), u.x), u.y);
}

float fbm(vec2 p) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < 5; ++i) { s += a * valueNoise(p); p = p * 2.03 + vec2(17.1, 9.2); a *= 0.5; }
    return s;
}

// Analytic sky: gradient + sun glow + procedural fbm clouds (+ stars at night)
vec3 skyRadiance(vec3 dir, bool withSunDisk) {
    float h = dir.y;
    if (h < 0.0) {
        return mix(u_horizon, u_groundColor * 0.6, clamp(-h * 3.0, 0.0, 1.0));
    }
    float t = pow(clamp(h, 0.0, 1.0), 0.45);
    vec3 col = mix(u_horizon, u_zenith, t);
    float sd = max(dot(dir, u_sunDir), 0.0);
    col += u_sunColor * 0.06 * pow(sd, 6.0) * (1.0 - 0.5 * t);           // glow around the sun
    if (u_stars > 0.0 && withSunDisk) {
        vec2 sp = floor(dir.xz / (h + 0.15) * 260.0);
        col += vec3(step(0.9975, hash12(sp))) * u_stars * smoothstep(0.05, 0.3, h);
    }
    if (withSunDisk) {
        col += u_sunColor * 6.0 * smoothstep(0.9993, 0.9997, sd);
    }
    if (u_cloudCover > 0.01) {
        vec2 uv = dir.xz / (h + 0.12) * 1.3 + u_cloudOffset;
        float n = fbm(uv);
        float c = smoothstep(1.0 - u_cloudCover, 1.0 - u_cloudCover + 0.3, n) * smoothstep(0.0, 0.12, h);
        float lum = max(dot(u_horizon, vec3(0.3333)), 0.02);
        vec3 cloudCol = mix(vec3(lum * 1.15), u_horizon * 1.1, 0.35) + u_sunColor * 0.05 * pow(sd, 3.0);
        col = mix(col, cloudCol, c * 0.9);
    }
    return col;
}
