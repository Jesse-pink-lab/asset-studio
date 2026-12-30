vec4 surface(vec2 uv) {
    vec2 w = uv + 0.05 * vec2(fbm(uv * 5.0, vec2(5.0), 4), fbm(uv * 5.0 + 4.0, vec2(5.0), 4));
    float big = ridge(w * 3.0, vec2(3.0), 6);
    vec3 v = voro(w * vec2(4.0, 7.0), vec2(4.0, 7.0));
    float crack = 1.0 - smoothstep(0.0, 0.07, v.y - v.x);
    float strata = fbm(vec2(w.x * 3.0, w.y * 26.0), vec2(3.0, 26.0), 4);
    float grain = fbm(uv * 60.0, vec2(60.0), 3);
    float h = 0.2 + 0.75 * big + 0.2 * v.z - 0.28 * crack + 0.16 * strata + 0.07 * grain;
    float tone = 0.32 + 0.3 * big + 0.24 * v.z - 0.3 * crack + 0.2 * strata + 0.15 * grain;
    return vec4(h, tone, 0.0, 1.0);
}
