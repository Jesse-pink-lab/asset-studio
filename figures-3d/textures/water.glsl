vec4 surface(vec2 uv) {
    vec2 w = uv + 0.035 * vec2(fbm(uv * 4.0, vec2(4.0), 3), fbm(uv * 4.0 + 7.0, vec2(4.0), 3));
    float a = 1.0 - abs(gnoise(w * vec2(9.0, 7.0), vec2(9.0, 7.0)));
    float b = 1.0 - abs(gnoise(w * vec2(17.0, 15.0) + 3.0, vec2(17.0, 15.0)));
    float c = gnoise(w * 38.0, vec2(38.0));
    float h = 0.52 * a * a + 0.26 * b * b + 0.08 * c + 0.12 * fbm(uv * 3.0, vec2(3.0), 3);
    vec2 fw = uv + 0.05 * vec2(fbm(uv * 6.0 + 2.0, vec2(6.0), 4), fbm(uv * 6.0 + 9.0, vec2(6.0), 4));
    vec3 v = voro(fw * 10.0, vec2(10.0)), v2 = voro(fw * 23.0, vec2(23.0));
    float web = max(1.0 - smoothstep(0.0, 0.16, v.y - v.x), 0.75 * (1.0 - smoothstep(0.0, 0.2, v2.y - v2.x)));
    float foam = web * (0.55 + 0.6 * fbm(uv * 12.0, vec2(12.0), 4)) + 0.25 * worley(uv * 40.0, vec2(40.0), 2);
    return vec4(h, foam, 0.0, 1.0);
}
