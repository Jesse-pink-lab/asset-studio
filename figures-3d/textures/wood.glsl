vec4 surface(vec2 uv) {
    vec2 k = vec2(6.0, 2.0);
    float knot = 0.0, pull = 0.0;
    vec3 kv = voro(uv * vec2(3.0, 2.0) + 0.31, vec2(3.0, 2.0));
    float kd = kv.x * (0.8 + kv.z);
    if (kv.z > 0.45) { knot = smoothstep(0.17, 0.05, kd); pull = exp(-kd * kd * 16.0); }
    float warp = fbm(uv * k, k, 3) * 0.05 + pull * 0.05 * sin(kv.z * 40.0);
    float x = uv.x + warp;
    float grain = fbm(vec2(x * 36.0, uv.y * 3.0), vec2(36.0, 3.0), 4);
    float fine = gnoise(vec2(x * 170.0, uv.y * 9.0), vec2(170.0, 9.0));
    float rings = 0.5 + 0.5 * sin(6.2831853 * (x * 11.0 + 0.7 * fbm(uv * vec2(3.0, 1.0), vec2(3.0, 1.0), 2)));
    float cr = gnoise(vec2(x * 13.0, uv.y * 1.0) + 7.0, vec2(13.0, 1.0));
    float mask = smoothstep(0.05, 0.4, gnoise(uv * vec2(5.0, 4.0) + 2.0, vec2(5.0, 4.0)));
    float crack = (1.0 - smoothstep(0.0, 0.035, abs(cr))) * mask;
    float h = 0.62 + 0.26 * grain + 0.1 * fine + 0.1 * (rings - 0.5) - 0.55 * crack - 0.12 * knot;
    float tone = 0.52 + 0.34 * grain + 0.14 * fine + 0.12 * (rings - 0.5) - 0.42 * crack - 0.36 * knot + 0.1 * fbm(uv * vec2(4.0, 2.0) + 9.0, vec2(4.0, 2.0), 3);
    return vec4(h, tone, 0.0, 1.0);
}
