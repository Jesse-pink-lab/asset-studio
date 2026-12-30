vec4 surface(vec2 uv) {
    float best = 0.05, tone = 0.12;
    vec2 g = vec2(21.0);
    for (int l = 0; l < 14; l++) {
        float fl = float(l);
        vec2 p = uv * g + vec2(h11(fl * 3.17 + 1.0), h11(fl * 7.73 + 2.0)) * g;
        vec2 b = floor(p);
        for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            vec2 c = b + vec2(float(i), float(j));
            vec2 id = pmod(c, g) + fl * 53.0;
            vec2 r = h22(id);
            float a = 6.2831853 * h21(id + 4.1);
            vec2 q = p - c - r;
            q = vec2(cos(a) * q.x - sin(a) * q.y, sin(a) * q.x + cos(a) * q.y);
            q.x += 0.35 * q.y * q.y * (r.x - 0.5) * 4.0;
            float len = 1.0 - abs(q.y) / 0.62;
            float prof = 1.0 - abs(q.x) / (0.055 + 0.04 * r.y) / max(sqrt(max(len, 0.0)), 0.05);
            if (prof > 0.0 && len > 0.0) {
                float h = 0.12 + 0.6 * (fl + r.x) / 14.0 + 0.2 * prof;
                if (h > best) { best = h; tone = 0.2 + 0.52 * r.y + 0.18 * prof; }
            }
        }
    }
    float big = fbm(uv * 4.0, vec2(4.0), 4);
    return vec4(best + 0.12 * big, tone + 0.2 * big, 0.0, 1.0);
}
