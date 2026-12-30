// Ground-truth ambient occlusion from depth alone.
#define PI 3.14159265359
uniform float uRadius;
void main() {
    vec3 p = viewAt(vUv);
    if (-p.z > 260.0) { gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0); return; }
    vec3 r = viewAt(vUv + vec2(uTexel.x, 0.0)), l = viewAt(vUv - vec2(uTexel.x, 0.0));
    vec3 t = viewAt(vUv + vec2(0.0, uTexel.y)), b = viewAt(vUv - vec2(0.0, uTexel.y));
    vec3 dx = abs(r.z - p.z) < abs(p.z - l.z) ? r - p : p - l;
    vec3 dy = abs(t.z - p.z) < abs(p.z - b.z) ? t - p : p - b;
    vec3 n = normalize(cross(dx, dy));
    vec3 v = normalize(-p);
    if (dot(n, v) < 0.0) n = -n;
    p *= 0.9985;
    float world = uRadius * (1.0 + -p.z * 0.012);
    float px = world / (-p.z * uProj.y) * 0.5;
    px = min(px, 0.16);
    float rnd = ign(gl_FragCoord.xy), rnd2 = fract(rnd * 7.31 + 0.37);
    float vis = 0.0;
    for (int s = 0; s < 3; s++) {
        float phi = (float(s) + rnd) / 3.0 * PI;
        vec2 dir = vec2(cos(phi), sin(phi));
        vec3 d3 = vec3(dir, 0.0);
        vec3 ortho = d3 - dot(d3, v) * v;
        vec3 axis = normalize(cross(ortho, v));
        vec3 pn = n - axis * dot(n, axis);
        float pl = max(length(pn), 1e-4);
        float sg = dot(ortho, pn) < 0.0 ? -1.0 : 1.0;
        float cn = clamp(dot(pn, v) / pl, 0.0, 1.0);
        float ang = sg * acos(cn);
        float low0 = cos(ang + PI * 0.5), low1 = cos(ang - PI * 0.5);
        float h0 = low0, h1 = low1;
        for (int k = 0; k < 6; k++) {
            float q = (float(k) + rnd2) / 6.0;
            q = q * q + 0.012;
            vec2 off = dir * vec2(uProj.y / uProj.x, 1.0) * q * px;
            vec3 a = viewAt(vUv + off) - p, c = viewAt(vUv - off) - p;
            float da = length(a), dc = length(c);
            float wa = clamp(1.6 - da / world * 1.6, 0.0, 1.0), wc = clamp(1.6 - dc / world * 1.6, 0.0, 1.0);
            h0 = max(h0, mix(low0, dot(a / da, v), wa));
            h1 = max(h1, mix(low1, dot(c / dc, v), wc));
        }
        float a0 = -acos(clamp(h1, -1.0, 1.0)), a1 = acos(clamp(h0, -1.0, 1.0));
        float sn = sin(ang);
        vis += pl * ((cn + 2.0 * a0 * sn - cos(2.0 * a0 - ang)) + (cn + 2.0 * a1 * sn - cos(2.0 * a1 - ang))) * 0.25;
    }
    vis = clamp(vis / 3.0, 0.0, 1.0);
    vis = mix(vis, 1.0, smoothstep(120.0, 250.0, -p.z));
    gl_FragColor = vec4(vis, vis, vis, 1.0);
}
