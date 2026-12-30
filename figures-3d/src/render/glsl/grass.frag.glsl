varying vec3 vW;
varying vec3 vN;
varying vec3 vGround;
varying vec4 vG;
#ifdef TUFT
uniform sampler2D tPhoto;
varying vec2 vUv;
#endif
void main() {
    vec3 view = normalize(cameraPosition - vW);
    float t = clamp(vG.x, 0.0, 1.0), cover = 1.0;
#ifdef TUFT
    vec4 pic = texture2D(tPhoto, vUv, -0.6);
    vec2 dx = dFdx(vUv) * vec2(4096.0, 3072.0), dy = dFdy(vUv) * vec2(4096.0, 3072.0);
    float lod = 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-6));
    cover = mix(clamp((pic.a - 0.45) / max(fwidth(pic.a), 0.002) + 0.5, 0.0, 1.0), clamp(pic.a * 1.6, 0.0, 1.0), clamp(lod * 0.5 - 0.1, 0.0, 1.0));
    cover *= smoothstep(0.03, 0.25, abs(dot(normalize(cross(dFdx(vW), dFdy(vW)) + 1e-9), view)));
    cover += (hash12(gl_FragCoord.xy + floor(vUv * 8.0) * 17.0) - 0.5) * cover * (1.0 - cover);
    if (cover < 0.12) discard;
    vec3 c = 0.3 * pic.rgb * pic.rgb * 3.0 * mix(vec3(0.92, 0.94, 0.94), vec3(1.22, 1.04, 0.95), vG.y) * (0.76 + 0.44 * fract(vG.z * 7.7));
#else
    vec3 green = mix(vec3(0.07, 0.092, 0.029), vec3(0.135, 0.13, 0.05), vG.y), tip = mix(vec3(0.172, 0.205, 0.073), vec3(0.31, 0.27, 0.122), vG.y);
    vec3 c = mix(green, tip, t * t * 0.9) * (0.76 + 0.48 * fract(vG.z * 7.7));
    // Some blades are straw already; short turf is fresher.
    c = mix(c, vec3(0.34, 0.275, 0.135), step(0.9 - 0.12 * vG.y + 0.05 * vG.w, fract(vG.z * 23.1)) * 0.8);
#endif
    // Blades at the root stand in each other's shade.
    float deep = smoothstep(0.0, 0.6, t + 0.35 * vG.w), ao = mix(0.42, 1.0, deep), sh = getShadowMask() * mix(0.5, 1.0, deep);
    gl_FragColor = vec4(lightLeaves(c, normalize(vN), normalize(vGround), ao, 0.62 * t, vW, view, sh, viewMatrix), cover);
}
