vec4 surface(vec2 uv) {
    vec2 w = uv + vec2(0.045 * fbm(uv * vec2(4.0, 3.0), vec2(4.0, 3.0), 4), 0.0);
    vec3 v = voro(w * vec2(13.0, 4.0), vec2(13.0, 4.0));
    float plate = smoothstep(0.0, 0.42, v.y - v.x);
    float fibre = fbm(vec2(w.x * 60.0, w.y * 8.0), vec2(60.0, 8.0), 3);
    float h = 0.18 + 0.6 * sqrt(plate) + 0.16 * fibre;
    float tone = 0.2 + 0.4 * plate + 0.24 * fibre + 0.16 * v.z + 0.16 * fbm(uv * 5.0, vec2(5.0), 4);
    return vec4(h, tone, 0.0, 1.0);
}
