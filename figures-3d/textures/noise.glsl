// Tileable noise for the texture bakes. Every function repeats over the period it is given.
#define PI 3.14159265359
float h11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float h21(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec2 h22(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
vec2 pmod(vec2 p, vec2 per) { return p - per * floor(p / per); }

float gnoise(vec2 p, vec2 per) {
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 ga = h22(pmod(i, per)) * 2.0 - 1.0;
    vec2 gb = h22(pmod(i + vec2(1.0, 0.0), per)) * 2.0 - 1.0;
    vec2 gc = h22(pmod(i + vec2(0.0, 1.0), per)) * 2.0 - 1.0;
    vec2 gd = h22(pmod(i + vec2(1.0, 1.0), per)) * 2.0 - 1.0;
    float a = dot(ga, f), b = dot(gb, f - vec2(1.0, 0.0)), c = dot(gc, f - vec2(0.0, 1.0)), d = dot(gd, f - vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 1.5;
}
float fbm(vec2 p, vec2 per, int oct) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < oct; i++) { s += a * gnoise(p, per); p = p * 2.0 + 0.0; per *= 2.0; a *= 0.5; }
    return s;
}
float ridge(vec2 p, vec2 per, int oct) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < oct; i++) { float n = 1.0 - abs(gnoise(p, per)); s += a * n * n; p *= 2.0; per *= 2.0; a *= 0.5; }
    return s;
}
// x: nearest, y: second nearest, z: id of the nearest cell
vec3 voro(vec2 p, vec2 per) {
    vec2 i = floor(p), f = fract(p);
    float a = 9.0, b = 9.0, id = 0.0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        vec2 o = vec2(float(x), float(y));
        vec2 c = pmod(i + o, per);
        vec2 r = o + 0.12 + 0.76 * h22(c) - f;
        float d = dot(r, r);
        if (d < a) { b = a; a = d; id = h21(c + 3.7); } else if (d < b) { b = d; }
    }
    return vec3(sqrt(a), sqrt(b), id);
}
float worley(vec2 p, vec2 per, int oct) {
    float s = 0.0, a = 0.55;
    for (int i = 0; i < oct; i++) { s += a * (1.0 - min(voro(p, per).x, 1.0)); p *= 2.0; per *= 2.0; a *= 0.5; }
    return s;
}
