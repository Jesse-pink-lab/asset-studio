// Bark, with moss on the weather side and in the damp near the ground, and pale lichen higher up.
uniform sampler2D tDetail;
uniform sampler2D tPhoto;
uniform float uClipY;
uniform float uMoss;
uniform float uBump;
uniform float uCav;
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;
varying vec3 vTree;
varying float vUp;
void main() {
    if (vW.y < uClipY) discard;
    vec3 view = normalize(cameraPosition - vW), n = normalize(vN);
    vec4 d = texture2D(tDetail, vUv);
    vec3 photo = texture2D(tPhoto, vUv).rgb;
    vec4 big = texture2D(tNoise, vec2(vW.x + vW.z, vW.y) * 0.13 + vTree.x * 7.0), fine = texture2D(tNoise, vec2(vW.x - vW.z, vW.y) * 0.9);
    Surface s;
    s.emit = vec3(0.0); s.thin = 0.0; s.thinColor = vec3(0.0);
    s.normal = bendNormal(n, vW, vUv, unpackXY(d) * uBump, view);
    float cav = smoothstep(0.05, 0.75, d.b);
    s.albedo = clamp(vC.rgb, 0.0, 1.0) * mix(vec3(0.82, 0.86, 0.92), vec3(1.12, 1.04, 0.94), fract(vTree.x * 7.3)) * photo * photo * 3.0 * mix(1.0 - 0.6 * uCav, 1.0 + 0.1 * uCav, cav);
    // North and west faces stay damp.
    float weather = dot(n.xz, vec2(-0.2, 0.98)), low = exp(-max(vW.y - 1.2, 0.0) * 0.32);
    float moss = smoothstep(0.52, 0.86, big.r * 0.62 + 0.24 * weather + 0.2 * low + 0.22 * n.y + 0.2 * (fine.g - 0.5) - 0.1 * d.b) * uMoss;
    float lichen = smoothstep(0.62, 0.74, big.g * 0.6 + fine.r * 0.45) * (1.0 - moss) * 0.5 * uMoss;
    s.albedo = mix(s.albedo, vec3(0.15, 0.17, 0.125) * mix(0.7, 1.25, d.a), lichen);
    s.albedo = mix(s.albedo, vec3(0.05, 0.068, 0.013) * mix(0.55, 1.7, fine.g), moss);
    s.ao = (0.12 + 0.88 * vC.a) * mix(1.0 - 0.45 * uCav, 1.0, cav) * canopySky(vUp, vTree.z);
    s.rough = 0.9; s.spec = 0.025;
    // Light thrown back by the ground and the leaves around.
    s.emit = s.albedo / PI * uSunColor * vec3(0.12, 0.125, 0.07) * sat(uSunDir.y * 5.0 + 0.1) * sat(dot(uSunColor, vec3(0.2))) * s.ao;
    float sh = getShadowMask();
    gl_FragColor = vec4(lightSurface(s, vW, view, sh, viewMatrix), 1.0);
}
