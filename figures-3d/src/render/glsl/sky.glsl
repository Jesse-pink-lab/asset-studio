// The visible sky. Needs light.glsl's uniforms.
uniform sampler2D tClouds;
uniform vec3 uCloudLit;
uniform vec3 uCloudDark;
uniform float uCover;
uniform float uStars;
uniform vec3 uMoonDir;
uniform float uDisc;

vec3 skyBase(vec3 d) {
    // Warm toward the sun, cool and a little rosy on the far side.
    // (Exactly opposite the sun rounding can carry this a hair below nought; the root of that is no number, and one column of the picture went black.)
    float side = max(0.5 + 0.5 * dot(normalize(d.xz + 1e-5), normalize(uSunDir.xz + 1e-5)), 0.0);
    vec3 rim = mix(uHorizon * vec3(0.72, 0.84, 1.12), uHorizon * 1.08, side * sqrt(side));
    vec3 c = mix(rim, uZenith * 1.18, 1.0 - exp(-max(d.y, 0.0) * 4.6));
    float s = max(dot(d, uSunDir), 0.0);
    float low = exp(-max(d.y, 0.0) * 4.5);
    c += uGlow * (pow(s, 4.0) * 0.75 * (0.35 + 0.65 * low) + pow(s, 22.0) * 1.1 + pow(s, 180.0) * 2.6);
    return c / PI;
}
vec3 skyFull(vec3 d) {
    vec3 c = skyBase(d);
    float s = max(dot(d, uSunDir), 0.0);
    if (d.y > 0.0) {
        if (uStars > 0.01) {
            vec3 g = d * 190.0;
            vec3 id = floor(g);
            float r = hash12(id.xy + id.z * 17.0);
            vec3 f = fract(g) - 0.5;
            float tw = 0.65 + 0.35 * sin(uTime * (2.0 + 5.0 * r) + r * 90.0);
            c += vec3(0.75, 0.85, 1.0) * step(0.9875, r) * smoothstep(0.32, 0.0, length(f)) * tw * uStars * smoothstep(0.02, 0.25, d.y) * 0.5;
            float m = dot(d, uMoonDir);
            vec2 face = vec2(dot(d, normalize(cross(uMoonDir, vec3(0.0, 1.0, 0.0)))), d.y - uMoonDir.y) * 26.0;
            float seas = texture2D(tNoise, face * 0.55 + 0.2).r;
            c += (vec3(1.0, 0.95, 0.84) * smoothstep(0.99945, 0.9996, m) * mix(0.8, 2.2, seas) + vec3(0.3, 0.38, 0.55) * pow(max(m, 0.0), 420.0) * 0.5) * uStars;
        }
        c += uSunColor * smoothstep(0.99985, 0.99994, s) * 5.0 * uDisc;
        // Two layers: high streaks, then broken cumulus lit from the sun's side.
        vec2 hi = d.xz / (d.y + 0.2) * 0.1 + uTime * vec2(0.00022, 0.00011);
        vec4 a = texture2D(tClouds, hi);
        float cir = smoothstep(0.52, 1.0, a.b) * smoothstep(0.35, 0.8, a.a) * smoothstep(0.04, 0.3, d.y);
        vec3 lit = uCloudLit * (0.75 + 1.6 * pow(s, 6.0));
        c = mix(c, lit / PI, cir * 0.5);
        vec2 lo = d.xz / (d.y + 0.14) * 0.085 + uTime * vec2(0.0007, 0.0003) + 0.37;
        vec4 b = texture2D(tClouds, lo), b2 = texture2D(tClouds, lo * 3.3 + uTime * 0.0004), b3 = texture2D(tClouds, lo * 9.1 - uTime * 0.0006);
        float body = b.r * 0.86 + (b2.g - 0.45) * 0.3 + (b3.g - 0.45) * 0.12 + (b.a - 0.5) * 0.5;
        float den = smoothstep(uCover, uCover + 0.17, body);
        // Step toward the sun through the layer to find the shaded sides.
        vec2 toward = normalize(uSunDir.xz + 1e-4) * 0.0085;
        float shade = 0.0;
        for (int i = 1; i <= 4; i++) {
            vec4 q = texture2D(tClouds, lo + toward * float(i));
            float w = q.r * 0.86 + (b2.g - 0.45) * 0.2 + (q.a - 0.5) * 0.5;
            shade += smoothstep(uCover, uCover + 0.3, w);
        }
        float glow = exp(-shade * 0.62) * (0.82 + 0.36 * b2.g);
        float rim2 = pow(s, 7.0) * (1.0 - den) * 2.2;
        float flatb = smoothstep(uCover + 0.05, uCover + 0.5, body);
        vec3 cloud = mix(uCloudDark * mix(1.1, 0.78, flatb), uCloudLit * 1.15, sat(glow)) + uCloudLit * rim2;
        float fade = smoothstep(0.02, 0.2, d.y);
        c = mix(c, cloud / PI, den * fade * 0.96);
    }
    return c;
}
