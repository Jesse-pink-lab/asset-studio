// Marches the air in front of each pixel: river mist and dust, shadowed by a view from the sun.
uniform sampler2D tSun;
uniform mat4 uSunVP;
uniform mat4 uCamWorld;
uniform vec3 uCamPos;
uniform float uMist;
uniform float uMistTop;
uniform float uDust;
uniform vec3 uMistSun;
uniform vec3 uMistSky;
uniform vec3 uLampPos[8];
uniform vec3 uLampCol[8];

float sunAt(vec3 w) {
    vec4 q = uSunVP * vec4(w, 1.0);
    vec3 c = q.xyz * 0.5 + 0.5;
    if (c.x < 0.0 || c.y < 0.0 || c.x > 1.0 || c.y > 1.0) return 1.0;
    float d = 1.0 - texture2D(tSun, c.xy).r;
    return c.z - 0.0015 > d ? 0.0 : 1.0;
}
float phase(float c, float g) { float k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (12.566 * k * sqrt(k)); }
void main() {
    vec3 p = viewAt(vUv);
    vec3 world = (uCamWorld * vec4(p, 1.0)).xyz;
    vec3 ray = world - uCamPos;
    float len = length(ray);
    vec3 dir = ray / len;
    float reach = min(len, 190.0);
    float mu = dot(dir, uSunDir);
    float ph = phase(mu, 0.72) * 0.62 + phase(mu, 0.18) * 0.38;
    vec3 sun = uMistSun * ph * 12.566;
    vec3 acc = vec3(0.0);
    float tr = 1.0;
    float jitter = ign(gl_FragCoord.xy);
    float prev = 0.0;
    for (int i = 0; i < 30; i++) {
        float u = (float(i) + jitter) / 30.0;
        float t = reach * u * (0.35 + 0.65 * u);
        float dt = t - prev;
        prev = t;
        vec3 w = uCamPos + dir * t;
        float n = texture2D(tNoise, w.xz * 0.011 + vec2(uTime * 0.0026, uTime * 0.0011)).r;
        float n2 = texture2D(tNoise, w.xz * 0.037 - vec2(uTime * 0.005, 0.0) + w.y * 0.05).g;
        float body = smoothstep(0.25, 0.85, n * 0.65 + n2 * 0.5);
        float h = max(w.y, 0.0);
        float den = uMist * exp(-h / uMistTop) * (0.25 + 1.5 * body) + uDust * exp(-h * 0.03);
        float sh = sunAt(w);
        vec3 lit = sun * sh + uMistSky;
        if (uLamps > 0.02) {
            for (int k = 0; k < 8; k++) {
                vec3 q = uLampPos[k] - w;
                float d2 = dot(q, q);
                lit += uLampCol[k] * uLamps / (d2 + 1.2) * smoothstep(190.0, 20.0, d2);
            }
        }
        float ex = exp(-den * dt);
        acc += tr * (1.0 - ex) * lit;
        tr *= ex;
    }
    gl_FragColor = vec4(acc, tr);
}
