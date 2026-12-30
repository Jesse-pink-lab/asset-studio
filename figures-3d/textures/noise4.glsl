vec4 surface(vec2 uv) {
    float a = 0.5 + 0.62 * fbm(uv * 4.0, vec2(4.0), 6);
    float b = worley(uv * 5.0, vec2(5.0), 4);
    float c = 0.5 + 0.5 * fbm(uv * 32.0, vec2(32.0), 4);
    float d = ridge(uv * 4.0 + 0.3, vec2(4.0), 5);
    return clamp(vec4(a, b * 1.05 - 0.05, c, d), 0.0, 1.0);
}
