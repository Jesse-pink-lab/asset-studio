vec4 surface(vec2 uv) {
    float lump = fbm(uv * 4.0, vec2(4.0), 4);
    vec2 w = uv + 0.03 * vec2(gnoise(uv * 6.0, vec2(6.0)), gnoise(uv * 6.0 + 3.0, vec2(6.0)));
    float trowel = fbm(vec2(w.x * 7.0 + w.y * 7.0, w.y * 28.0 - w.x * 28.0), vec2(7.0, 28.0), 3);
    float grit = gnoise(uv * 150.0, vec2(150.0)) * 0.6 + gnoise(uv * 310.0, vec2(310.0)) * 0.4;
    vec2 cw = uv + 0.05 * vec2(fbm(uv * 8.0, vec2(8.0), 3), fbm(uv * 8.0 + 5.0, vec2(8.0), 3));
    vec3 v = voro(cw * 4.0, vec2(4.0));
    float crack = (1.0 - smoothstep(0.0, 0.018, v.y - v.x)) * smoothstep(-0.05, 0.3, gnoise(uv * 3.0 + 1.7, vec2(3.0)));
    float pit = smoothstep(0.24, 0.42, fbm(uv * 26.0, vec2(26.0), 3));
    float h = 0.6 + 0.3 * lump + 0.1 * trowel + 0.045 * grit - 0.32 * crack - 0.16 * pit;
    float tone = 0.62 + 0.24 * fbm(uv * 3.0 + 4.0, vec2(3.0), 5) + 0.12 * trowel + 0.05 * grit - 0.34 * crack - 0.12 * pit;
    return vec4(h, tone, 0.0, 1.0);
}
