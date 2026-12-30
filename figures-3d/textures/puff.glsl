vec4 surface(vec2 uv) {
    vec2 cell = floor(uv * 2.0);
    vec2 q = fract(uv * 2.0) * 2.0 - 1.0;
    float s = cell.x * 13.7 + cell.y * 29.3;
    vec2 o = vec2(s, s * 1.7);
    vec2 w = q + 0.3 * vec2(fbm(q * 1.6 + o, vec2(999.0), 4), fbm(q * 1.6 + o + 4.0, vec2(999.0), 4));
    float r = length(w * vec2(1.0, 1.06));
    float bil = 0.0, a = 0.5; vec2 bp = w * 2.2 + o;
    for (int i = 0; i < 4; i++) { bil += a * (1.0 - min(voro(bp, vec2(999.0)).x, 1.0)); bp *= 2.1; a *= 0.5; }
    float body = 1.0 - smoothstep(0.05, 0.86, r);
    float cover = clamp(body * 1.35 - (1.0 - bil) * 0.55 + 0.06, 0.0, 1.0) * (1.0 - smoothstep(0.78, 0.98, length(q)));
    float e = 0.03;
    float hx = 0.0, hy = 0.0;
    vec2 b1 = (w + vec2(e, 0.0)) * 2.2 + o, b2 = (w + vec2(0.0, e)) * 2.2 + o; float ax = 0.5;
    for (int i = 0; i < 3; i++) { hx += ax * (1.0 - min(voro(b1, vec2(999.0)).x, 1.0)); hy += ax * (1.0 - min(voro(b2, vec2(999.0)).x, 1.0)); b1 *= 2.1; b2 *= 2.1; ax *= 0.5; }
    float h0 = 0.0; vec2 b0 = w * 2.2 + o; ax = 0.5;
    for (int i = 0; i < 3; i++) { h0 += ax * (1.0 - min(voro(b0, vec2(999.0)).x, 1.0)); b0 *= 2.1; ax *= 0.5; }
    vec3 n = normalize(vec3(w * 1.25 - vec2(hx - h0, hy - h0) / e * 0.28, sqrt(max(0.05, 1.0 - r * r))));
    return vec4(n.xy * 0.5 + 0.5, bil, cover);
}
