// Falling water. uv: across, and distance fallen, both in metres. Colour: r cover, g raggedness.
uniform float uPour;
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;
void main() {
    float v = vUv.y;
    float fast = uTime * 3.4;
    float a = texture2D(tNoise, vec2(vUv.x * 0.9, v * 0.16 - fast * 0.16)).r;
    float b = texture2D(tNoise, vec2(vUv.x * 3.3 + 0.3, v * 0.34 - fast * 0.31)).g;
    float c = texture2D(tNoise, vec2(vUv.x * 8.0, v * 0.6 - fast * 0.5)).b;
    float s = a * 0.45 + b * 0.35 + c * 0.35;
    float cut = mix(0.34, 0.6, vC.g * smoothstep(0.0, 1.4, v));
    float edge = smoothstep(0.0, 0.06, vUv.x) * smoothstep(0.0, 0.06, vC.b - vUv.x);
    float al = smoothstep(cut, cut + 0.2, s) * vC.r * edge * uPour;
    if (al < 0.01) discard;
    vec3 view = normalize(cameraPosition - vW);
    float sh = getShadowMask();
    float fwd = pow(sat(dot(-view, uSunDir)), 4.0);
    vec3 sun = uSunColor * sh;
    vec3 lit = skyLight(normalize(vN + vec3(0.0, 0.6, 0.0))) + sun * (0.42 + 1.8 * fwd);
    vec3 col = vec3(0.62, 0.68, 0.68) / PI * lit * (0.55 + 0.7 * s);
    vec3 pv = (viewMatrix * vec4(vW, 1.0)).xyz, nv = (viewMatrix * vec4(view, 0.0)).xyz;
    col += vec3(0.6) / PI * lampLight(pv, nv);
    gl_FragColor = vec4(col, al * 0.86);
}
