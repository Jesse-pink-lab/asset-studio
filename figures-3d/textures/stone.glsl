vec4 surface(vec2 uv) {
    float big = fbm(uv * 4.0, vec2(4.0), 6);
    float chip = ridge(uv * 7.0 + 0.1 * big, vec2(7.0), 4);
    float pn = fbm(uv * 34.0 + 0.6 * big, vec2(34.0), 3);
    float pit = smoothstep(0.17, 0.42, pn) + 0.6 * smoothstep(0.2, 0.45, fbm(uv * 90.0, vec2(90.0), 2));
    float grain = gnoise(uv * 220.0, vec2(220.0));
    vec3 l = voro(uv * 9.0 + 0.4 * vec2(gnoise(uv * 20.0, vec2(20.0)), gnoise(uv * 20.0 + 6.0, vec2(20.0))), vec2(9.0));
    float lichen = smoothstep(0.42, 0.3, l.x) * step(0.74, l.z);
    float h = 0.5 + 0.34 * big + 0.24 * (chip - 0.45) - 0.18 * pit + 0.05 * grain + 0.04 * lichen;
    float tone = 0.5 + 0.34 * big + 0.16 * (chip - 0.45) - 0.18 * pit + 0.09 * grain + 0.3 * lichen;
    return vec4(h, tone, 0.0, 1.0);
}
