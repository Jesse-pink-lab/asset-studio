vec4 surface(vec2 uv) {
    vec2 w = uv + 0.03 * vec2(fbm(uv * 3.0, vec2(3.0), 4), fbm(uv * 3.0 + 8.0, vec2(3.0), 4));
    float p = 0.5 + 0.7 * fbm(w * 5.0, vec2(5.0), 7);
    float b = worley(w * 7.0, vec2(7.0), 5);
    float body = clamp(p * 0.55 + b * 0.62 - 0.12, 0.0, 1.0);
    float det = worley(w * 22.0 + 0.2, vec2(22.0), 4) * 0.7 + 0.3 * (0.5 + 0.7 * fbm(w * 40.0, vec2(40.0), 4));
    vec2 s = uv + vec2(0.0, 0.05) * fbm(uv * vec2(3.0, 2.0) + 5.0, vec2(3.0, 2.0), 4);
    float cir = 0.5 + 0.75 * fbm(vec2(s.x * 4.0, s.y * 18.0 + 2.0 * fbm(uv * 2.0, vec2(2.0), 3)), vec2(4.0, 18.0), 6);
    float broad = 0.5 + 0.8 * fbm(uv * 2.0 + 1.3, vec2(2.0), 4);
    return clamp(vec4(body, det, cir, broad), 0.0, 1.0);
}
