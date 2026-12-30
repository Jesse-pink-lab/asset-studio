vec4 surface(vec2 uv) {
    float best = 0.0, tone = 0.2;
    vec2 g = vec2(46.0, 5.0);
    for (int l = 0; l < 12; l++) {
        float fl = float(l);
        vec2 p = uv * g + vec2(h11(fl * 3.17 + 1.0) * g.x, h11(fl * 7.73 + 2.0) * g.y);
        vec2 b = floor(p);
        for (int j = -1; j <= 1; j++) for (int i = -2; i <= 2; i++) {
            vec2 c = b + vec2(float(i), float(j));
            vec2 id = pmod(c, g) + fl * 61.0;
            vec2 r = h22(id);
            float r2 = h21(id + 9.3);
            vec2 q = p - c - vec2(r.x, 0.5);
            q.x -= (r2 - 0.5) * 2.6 * q.y;
            float w = 0.2 + 0.24 * r.y;
            float prof = 1.0 - abs(q.x) / w;
            float span = 1.0 - smoothstep(0.82, 0.98, abs(q.y));
            if (prof > 0.0 && span > 0.0) {
                float h = 0.1 + 0.55 * (fl + r.y) / 12.0 + 0.3 * sqrt(prof) * span;
                if (h > best) { best = h; tone = 0.22 + 0.5 * r2 + 0.2 * sqrt(prof) + 0.12 * (fl / 12.0); }
            }
        }
    }
    float rough = fbm(uv * vec2(5.0, 3.0), vec2(5.0, 3.0), 4);
    return vec4(best + 0.1 * rough, tone + 0.22 * rough, 0.0, 1.0);
}
