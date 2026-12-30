vec4 surface(vec2 uv) {
    float big = fbm(uv * 4.0, vec2(4.0), 6);
    float clod = worley(uv * 14.0 + 0.3 * big, vec2(14.0), 3);
    vec2 q = uv + 0.012 * vec2(gnoise(uv * 40.0, vec2(40.0)), gnoise(uv * 40.0 + 9.0, vec2(40.0)));
    vec3 a = voro(q * 19.0, vec2(19.0));
    float ra = 0.12 + 0.34 * fract(a.z * 17.3);
    float s1 = smoothstep(ra, ra * 0.45, a.x) * step(0.7, a.z);
    vec3 b = voro(q * 43.0 + 0.5, vec2(43.0));
    float rb = 0.1 + 0.4 * fract(b.z * 23.7);
    float s2 = smoothstep(rb, rb * 0.4, b.x) * step(0.5, b.z);
    float grit = gnoise(uv * 200.0, vec2(200.0));
    float h = 0.35 + 0.28 * big + 0.2 * clod + 0.28 * s1 + 0.14 * s2 + 0.04 * grit;
    float tone = 0.4 + 0.34 * big + 0.12 * clod + 0.26 * s1 * (0.6 + a.z) + 0.16 * s2 + 0.08 * grit;
    return vec4(h, tone, 0.0, 1.0);
}
