// Depth of field: one spiral gather, near objects spread over far ones.
uniform sampler2D tMap;
uniform float uFocus;
uniform float uAperture;
float blurOf(float z) { return clamp(abs(z - uFocus) / z * uAperture, 0.0, 1.0); }
void main() {
    float zc = linearZ(vUv);
    float sc = blurOf(zc) * 15.0;
    vec3 sum = texture2D(tMap, vUv).rgb;
    float tot = 1.0;
    float r = 0.6, a = ign(gl_FragCoord.xy) * 6.283;
    for (int i = 0; i < 64; i++) {
        vec2 uv = vUv + vec2(cos(a), sin(a)) * uTexel * r;
        vec3 c = min(texture2D(tMap, uv).rgb, vec3(24.0));
        float z = linearZ(uv);
        float s = blurOf(z) * 15.0;
        if (z > zc) s = clamp(s, 0.0, sc * 2.0);
        float m = smoothstep(r - 0.5, r + 0.5, s);
        sum += mix(sum / tot, c, m);
        tot += 1.0;
        a += 2.39996323;
        r += 0.5 / r * 1.75;
    }
    gl_FragColor = vec4(sum / tot, 1.0);
}
