vec4 surface(vec2 uv) {
    vec2 w = uv + 0.012 * vec2(gnoise(uv * 14.0, vec2(14.0)), gnoise(uv * 14.0 + 5.0, vec2(14.0)));
    float h = 0.0, tone = 0.25;
    for (int l = 0; l < 4; l++) {
        float n = l == 0 ? 44.0 : l == 1 ? 27.0 : l == 2 ? 17.0 : 10.0;
        vec3 v = voro(w * n + float(l) * 0.37, vec2(n));
        float keep = l == 0 ? 0.0 : l == 1 ? 0.35 : l == 2 ? 0.6 : 0.78;
        float edge = clamp((v.y - v.x) * 1.5, 0.0, 1.0);
        float dome = sqrt(edge) * (0.16 + 0.13 * float(l));
        float top = 0.08 + 0.1 * float(l) + dome;
        if (v.z > keep && edge > 0.02 && top > h) { h = top; tone = 0.18 + 0.64 * fract(v.z * 37.7) + 0.1 * gnoise(uv * 90.0, vec2(90.0)); }
    }
    return vec4(h, tone, 0.0, 1.0);
}
