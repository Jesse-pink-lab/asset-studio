uniform sampler2D tMap; uniform sampler2D tBloom; uniform float uExposure; uniform float uBloom; uniform float uFade;
uniform vec3 uShadowTint; uniform vec3 uLightTint; uniform float uSat; uniform float uContrast; uniform float uClock; uniform vec2 uSize; varying vec2 vUv;
vec3 curve(vec3 x) { vec3 a = x * x, b = a * a; return 15.5 * b * a - 40.14 * b * x + 31.96 * b - 6.868 * a * x + 0.4298 * a + 0.1191 * x - 0.00232; }
vec3 agx(vec3 c) {
    c = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104) * c;
    c = clamp((log2(max(c, vec3(1e-6))) + 12.47393) / 16.5, 0.0, 1.0);
    return curve(c);
}
vec3 agxOut(vec3 c) {
    return mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116) * c;
}
uniform sampler2D tBloomB; uniform sampler2D tBloomC; uniform vec2 uSizeB; uniform vec2 uSizeC;
// Smooth sampling of a small copy of the picture: four taps shaped like a cubic spline.
vec3 soft(sampler2D map, vec2 size) {
    vec2 st = vUv * size - 0.5, i = floor(st), f = st - i, f2 = f * f, f3 = f2 * f;
    vec2 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0, w3 = f3 / 6.0, w2 = 1.0 - w0 - w1 - w3;
    vec2 g0 = w0 + w1, g1 = w2 + w3, a = (i - 0.5 + w1 / g0) / size, b = (i + 1.5 + w3 / g1) / size;
    return (texture2D(map, a).rgb * g0.x + texture2D(map, vec2(b.x, a.y)).rgb * g1.x) * g0.y + (texture2D(map, vec2(a.x, b.y)).rgb * g0.x + texture2D(map, b).rgb * g1.x) * g1.y;
}
vec3 bloom() { return texture2D(tBloom, vUv).rgb * 0.36 + soft(tBloomB, uSizeB) * 0.37 + soft(tBloomC, uSizeC) * 0.27; }
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main() {
    vec2 q = vUv - 0.5;
    vec3 c = texture2D(tMap, vUv).rgb;
    c = mix(c, bloom(), uBloom);
    c *= uExposure;
    float vig = 1.0 - dot(q * vec2(0.9, 1.0), q) * 0.72;
    c *= vig;
    c = agx(c);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(c * uShadowTint, c * uLightTint, smoothstep(0.18, 0.72, l));
    c = pow(max(c, vec3(0.0)), vec3(uContrast));
    // Firm the toe so shadows settle on black.
    c = max(c - 0.012, 0.0) * 1.0122;
    c = mix(c, c * c * (3.0 - 2.0 * c), 0.28);
    l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = max(vec3(l) + (c - l) * uSat, vec3(0.0));
    c = clamp(agxOut(c), 0.0, 1.0);
    c += (hash(floor(vUv * uSize) + fract(uClock) * 91.0) - 0.5) * 0.012;
    c *= uFade;
    gl_FragColor = vec4(c, dot(c, vec3(0.299, 0.587, 0.114)));
}
