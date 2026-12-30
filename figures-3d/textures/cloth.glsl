vec4 surface(vec2 uv) {
    vec2 w = uv + 0.0018 * vec2(gnoise(uv * 9.0, vec2(9.0)), gnoise(uv * 9.0 + 2.0, vec2(9.0)));
    vec2 p = w * 64.0;
    float a = abs(sin(p.x * PI)), b = abs(sin(p.y * PI));
    float over = mod(floor(p.x) + floor(p.y), 2.0);
    float h = mix(a * (0.65 + 0.35 * b), b * (0.65 + 0.35 * a), over);
    float slub = fbm(uv * vec2(8.0, 40.0), vec2(8.0, 40.0), 3) + fbm(uv * vec2(40.0, 8.0) + 3.0, vec2(40.0, 8.0), 3);
    return vec4(0.35 + 0.5 * h + 0.12 * slub, 0.5 + 0.18 * h + 0.24 * slub, 0.0, 1.0);
}
