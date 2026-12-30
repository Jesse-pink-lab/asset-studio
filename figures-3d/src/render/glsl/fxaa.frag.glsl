// Luma sits in alpha.
uniform sampler2D tMap; uniform vec2 uTexel; uniform float uSharpen; varying vec2 vUv;
float lum(vec2 o) { return texture2D(tMap, vUv + o * uTexel).a; }
void main() {
    vec4 m = texture2D(tMap, vUv);
    float n = lum(vec2(0.0, 1.0)), s = lum(vec2(0.0, -1.0)), e = lum(vec2(1.0, 0.0)), w = lum(vec2(-1.0, 0.0));
    float hi = max(m.a, max(max(n, s), max(e, w))), lo = min(m.a, min(min(n, s), min(e, w)));
    float range = hi - lo;
    vec3 near4 = texture2D(tMap, vUv + vec2(0.0, 1.0) * uTexel).rgb + texture2D(tMap, vUv - vec2(0.0, 1.0) * uTexel).rgb + texture2D(tMap, vUv + vec2(1.0, 0.0) * uTexel).rgb + texture2D(tMap, vUv - vec2(1.0, 0.0) * uTexel).rgb;
    if (range < max(0.045, hi * 0.12)) {
        gl_FragColor = vec4(clamp(m.rgb + (m.rgb - near4 * 0.25) * uSharpen, 0.0, 1.0), 1.0);
        return;
    }
    float nw = lum(vec2(-1.0, 1.0)), ne = lum(vec2(1.0, 1.0)), sw = lum(vec2(-1.0, -1.0)), se = lum(vec2(1.0, -1.0));
    float eh = abs(nw + sw - 2.0 * w) + 2.0 * abs(n + s - 2.0 * m.a) + abs(ne + se - 2.0 * e);
    float ev = abs(nw + ne - 2.0 * n) + 2.0 * abs(w + e - 2.0 * m.a) + abs(sw + se - 2.0 * s);
    bool horz = eh >= ev;
    float l1 = horz ? s : w, l2 = horz ? n : e;
    float g1 = abs(l1 - m.a), g2 = abs(l2 - m.a);
    bool side = g1 >= g2;
    float grad = 0.25 * max(g1, g2);
    vec2 stepv = horz ? vec2(0.0, uTexel.y) : vec2(uTexel.x, 0.0);
    float avg = side ? 0.5 * (l1 + m.a) : 0.5 * (l2 + m.a);
    if (side) stepv = -stepv;
    vec2 uv = vUv + stepv * 0.5;
    vec2 along = horz ? vec2(uTexel.x, 0.0) : vec2(0.0, uTexel.y);
    vec2 a = uv - along, b = uv + along;
    float ea = texture2D(tMap, a).a - avg, eb = texture2D(tMap, b).a - avg;
    bool da = abs(ea) >= grad, db = abs(eb) >= grad;
    for (int i = 0; i < 9; i++) {
        float k = i < 3 ? 1.0 : i < 6 ? 2.0 : 4.0;
        if (!da) { a -= along * k; ea = texture2D(tMap, a).a - avg; da = abs(ea) >= grad; }
        if (!db) { b += along * k; eb = texture2D(tMap, b).a - avg; db = abs(eb) >= grad; }
        if (da && db) break;
    }
    float d1 = horz ? vUv.x - a.x : vUv.y - a.y, d2 = horz ? b.x - vUv.x : b.y - vUv.y;
    float o = 0.5 - min(d1, d2) / (d1 + d2);
    bool ok = ((m.a - avg) < 0.0) != ((d1 < d2 ? ea : eb) < 0.0);
    float sub = clamp(abs((2.0 * (n + s + e + w) + nw + ne + sw + se) / 12.0 - m.a) / range, 0.0, 1.0);
    sub = sub * sub * (3.0 - 2.0 * sub);
    o = max(ok ? o : 0.0, sub * sub * 0.6);
    gl_FragColor = vec4(texture2D(tMap, vUv + stepv * o).rgb, 1.0);
}
