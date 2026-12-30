uniform sampler2D tMap; uniform vec2 uTexel; uniform float uFirst; varying vec2 vUv;
vec3 at(float x, float y) { vec3 c = min(texture2D(tMap, vUv + uTexel * vec2(x, y)).rgb, vec3(60.0)); return uFirst > 0.5 ? c / (1.0 + 0.12 * max(c.r, max(c.g, c.b))) : c; }
void main() {
    vec3 s = at(0.0, 0.0) * 0.125;
    s += (at(-1.0, -1.0) + at(1.0, -1.0) + at(-1.0, 1.0) + at(1.0, 1.0)) * 0.125;
    s += (at(-2.0, 0.0) + at(2.0, 0.0) + at(0.0, -2.0) + at(0.0, 2.0)) * 0.0625;
    s += (at(-2.0, -2.0) + at(2.0, -2.0) + at(-2.0, 2.0) + at(2.0, 2.0)) * 0.03125;
    gl_FragColor = vec4(s, 1.0);
}
