uniform sampler2D tScene;
uniform sampler2D tAo;
uniform sampler2D tMist;
uniform mat4 uCamWorld;
uniform vec3 uCamPos;
uniform float uHaze;
uniform float uAoPower;
uniform vec2 uHalf;
void main() {
    vec3 c = texture2D(tScene, vUv).rgb;
    float z = linearZ(vUv);
    // Joins the half-size air and shade to the picture, averaging out their dither without crossing depth edges.
    vec4 m = vec4(0.0); float shade = 0.0, tot = 0.0;
    for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
        vec2 o = vec2(float(i), float(j)) * 1.75 - 2.625, uv = vUv + o * uHalf;
        float k = exp(-dot(o, o) * 0.14) * exp(-abs(linearZ(uv) - z) / (0.06 + z * 0.018)) + 1e-5;
        m += texture2D(tMist, uv) * k; shade += texture2D(tAo, uv).r * k; tot += k;
    }
    m /= tot; shade /= tot;
    vec3 p = viewAt(vUv);
    vec3 world = (uCamWorld * vec4(p, 1.0)).xyz;
    vec3 ray = world - uCamPos;
    float len = length(ray);
    vec3 dir = ray / len;
    if (z < uProj.w * 0.96) {
        float ao = pow(shade, uAoPower);
        float lum = dot(c, vec3(0.25, 0.6, 0.15));
        // Direct sunlight should not be dimmed as much as skylight.
        ao = mix(ao, 1.0, 0.45 * smoothstep(0.25, 1.4, lum));
        c *= mix(vec3(ao), vec3(1.0), (1.0 - ao) * vec3(0.16, 0.1, 0.07));
        float hgt = exp(-max(world.y - 10.0, 0.0) * 0.0045);
        float f = 1.0 - exp(-pow(len * uHaze, 1.35) * mix(0.55, 1.0, hgt));
        vec3 flat3 = normalize(vec3(dir.x, max(dir.y, 0.0) * 0.4 + 0.015, dir.z));
        c = mix(c, skyBase(flat3), f);
    }
    c = c * m.a + m.rgb;
    gl_FragColor = vec4(max(c, 0.0), 1.0);
}
