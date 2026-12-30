uniform sampler2D tPhoto;
uniform sampler2D tFacing;
uniform float uClipY;
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;
varying float vUp;
#ifdef MOWN
varying float vStub;
varying float vLaid;
#endif
void main() {
    if (vW.y < uClipY) discard;
#ifdef MOWN
    if (vUp > vStub) discard;
#endif
    vec3 view = normalize(cameraPosition - vW);
    bool plain = vUv.x < 0.0;
    vec4 twig = texture2D(tPhoto, vUv, -0.6), face = texture2D(tFacing, vUv, -0.6);
    vec2 dx = dFdx(vUv) * vec2(4096.0, 3072.0), dy = dFdy(vUv) * vec2(4096.0, 3072.0);
    float lod = 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-6)), cover = 1.0;
    if (!plain) {
        float sharp = clamp((twig.a - 0.45) / max(fwidth(twig.a), 0.002) + 0.5, 0.0, 1.0);
        cover = mix(sharp, clamp(twig.a * 1.7, 0.0, 1.0), clamp(lod * 0.5 - 0.1, 0.0, 1.0));
        if (isOrthographic || uClipY > -900.0) { if (cover < 0.4) discard; cover = 1.0; }
        vec3 flatN = normalize(cross(dFdx(vW), dFdy(vW)) + 1e-9);
        cover *= smoothstep(0.03, 0.22, abs(dot(flatN, view)));
        cover += (hash12(gl_FragCoord.xy + floor(vUv * 8.0) * 17.0) - 0.5) * cover * (1.0 - cover);
        if (cover < 0.12) discard;
    }
    vec3 albedo = clamp(vC.rgb, 0.0, 1.0) * (plain ? vec3(1.0) : twig.rgb * twig.rgb * 3.0);
    vec3 crown = normalize(vN), n = plain ? crown : bendNormal(crown, vW, vUv, (face.rg * 2.0 - 1.0) * 0.8, view);
    float ao = vC.a * mix(0.4, 1.0, smoothstep(0.0, 0.5, vUp)) * (plain ? 1.0 : 0.7 + 0.4 * face.b), leafy = plain ? 0.0 : 0.35 + 0.5 * face.a;
    float sh = getShadowMask() * mix(0.55, 1.0, smoothstep(0.02, 0.45, vUp));
#ifdef MOWN
    // Out of the shade of its neighbours, and paler where the blade went through.
    ao = mix(ao, 0.92 * vC.a, vLaid);
    sh = mix(sh, getShadowMask(), vLaid);
    albedo *= 1.0 + 0.35 * vLaid * (1.0 - smoothstep(0.0, 0.3, vUp));
#endif
    gl_FragColor = vec4(lightLeaves(albedo, n, crown, ao, leafy, vW, view, sh, viewMatrix), cover);
}
