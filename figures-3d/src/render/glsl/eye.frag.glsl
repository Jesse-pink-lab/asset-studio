// The clear film over an eye: nothing of its own, only the sky, the sun and the lamps in it. Added to what lies beneath.
varying vec3 vW;
varying vec3 vN;
varying vec4 vC;
uniform float uClipY;
void main() {
    if (vW.y < uClipY) discard;
    vec3 view = normalize(cameraPosition - vW), n = normalize(vN), r = reflect(-view, n);
    float f = 0.021 + 0.979 * pow(1.0 - sat(dot(n, view)), 5.0);
    // What an eye out of doors shows: a band of sky, cut off below by the skyline and above by brow and lashes. It veils the pupil a little and never fills it.
    float band = smoothstep(0.04, 0.34, r.y) * smoothstep(0.82, 0.44, r.y), low = 0.12 * smoothstep(-0.7, -0.05, r.y) * (1.0 - band);
    vec3 sky = skyMirror(r);
    sky *= min(1.0, 1.5 / max(dot(sky, vec3(0.3, 0.55, 0.15)), 0.01));
    vec3 c = sky * min(f, 0.12) * (band + low) * 2.7;
    c += uSunColor * min(ggx(n, view, uSunDir, 0.13), 60.0) * 0.021 * getShadowMask();
    c += lampLight((viewMatrix * vec4(vW, 1.0)).xyz, (viewMatrix * vec4(r, 0.0)).xyz) * 0.05;
    gl_FragColor = vec4(c, 1.0);
}
