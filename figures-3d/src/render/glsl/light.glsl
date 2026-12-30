// Lighting shared by every custom surface. World space throughout.
#define PI 3.14159265359
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform vec3 uGround;
uniform vec3 uGlow;
uniform float uLamps;
uniform sampler2D tNoise;

float sat(float x) { return clamp(x, 0.0, 1.0); }
float hash12(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }

// Light arriving from the sky and the sunlit ground around a normal.
vec3 skyLight(vec3 n) {
    float up = n.y * 0.5 + 0.5;
    vec3 c = mix(uGround, uHorizon, smoothstep(0.0, 0.62, up));
    // Open shade is less blue than the sky straight overhead.
    vec3 dome = mix(uZenith, vec3(dot(uZenith, vec3(0.3, 0.55, 0.15))), 0.42);
    c = mix(c, dome, smoothstep(0.45, 1.0, up));
    vec2 s = normalize(uSunDir.xz + 1e-4);
    float side = dot(n.xz, s) * 0.5 + 0.5;
    c += uGlow * side * side * (1.0 - 0.45 * abs(n.y));
    return c;
}
// A blurred look at the sky, for reflections.
vec3 skyMirror(vec3 d) {
    vec3 c = mix(uHorizon * 1.15, uZenith, 1.0 - exp(-max(d.y, 0.0) * 3.2));
    float s = max(dot(d, uSunDir), 0.0);
    c += uGlow * (pow(s, 5.0) * 1.2 + pow(s, 40.0) * 2.0);
    return mix(uGround * 0.8, c, smoothstep(-0.12, 0.08, d.y));
}
float ggx(vec3 n, vec3 v, vec3 l, float rough) {
    float a = max(rough * rough, 0.003);
    vec3 h = normalize(v + l);
    float nh = sat(dot(n, h)), nl = sat(dot(n, l)), nv = sat(dot(n, v)) + 1e-4;
    float d = nh * nh * (a * a - 1.0) + 1.0;
    float k = a * 0.5;
    return a * a / (PI * d * d) / (4.0 * mix(nl, 1.0, k) * mix(nv, 1.0, k)) * nl;
}
vec3 lampLight(vec3 pv, vec3 nv) {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < NUM_POINT_LIGHTS; i++) {
        vec3 l = pointLights[i].position - pv;
        float d2 = dot(l, l);
        float r = max(pointLights[i].distance, 0.01);
        float win = sat(1.0 - (d2 * d2) / (r * r * r * r));
        float nl = dot(nv, l) / sqrt(d2 + 1e-4);
        sum += pointLights[i].color * win * win / (d2 + 0.35) * sat(nl * 0.85 + 0.15);
    }
    return sum;
}

struct Surface { vec3 albedo; vec3 normal; float rough; float ao; float spec; float thin; vec3 thinColor; vec3 emit; };

// `shadow` is the sun's visibility from the engine's cascades.
vec3 lightSurface(Surface s, vec3 world, vec3 view, float shadow, mat4 vm) {
    vec3 n = s.normal;
    float nl = dot(n, uSunDir);
    float nv = sat(dot(n, view));
    vec3 sun = uSunColor * shadow;
    vec3 c = s.albedo / PI * sun * sat(nl);
    if (s.thin > 0.0) {
        float fwd = pow(sat(dot(-view, uSunDir)), 3.0);
        c += s.thinColor / PI * sun * s.thin * (0.55 * sat(-nl * 0.7 + 0.35) + 0.9 * fwd);
    }
    vec3 amb = skyLight(n);
    float ao = s.ao;
    vec3 multi = mix(vec3(ao), pow(vec3(ao), 1.0 - 0.45 * s.albedo), 0.8);
    c += s.albedo / PI * amb * multi;
    float f = s.spec + (1.0 - s.spec) * pow(1.0 - nv, 5.0) * (1.0 - s.rough * 0.85);
    c += sun * ggx(n, view, uSunDir, s.rough) * s.spec * 3.0;
    c += skyMirror(reflect(-view, n)) / PI * f * (1.0 - s.rough * 0.75) * ao * ao;
    vec3 pv = (vm * vec4(world, 1.0)).xyz, nvw = (vm * vec4(n, 0.0)).xyz;
    vec3 lamps = lampLight(pv, nvw);
    c += (s.albedo + s.thinColor * s.thin * 0.3) / PI * lamps * mix(1.0, ao, 0.6);
    return clamp(c + s.emit, 0.0, 400.0);
}

// Tangent frame from screen derivatives, so models need no tangents. Works whichever way dFdy runs.
vec3 bendNormal(vec3 n, vec3 p, vec2 uv, vec2 t, vec3 view) {
    vec3 dx = dFdx(p), dy = dFdy(p);
    vec2 ux = dFdx(uv), uy = dFdy(uv);
    float flip = dot(cross(dx, dy), view) < 0.0 ? -1.0 : 1.0;
    vec3 a = cross(dy, n), b = cross(n, dx);
    vec3 tt = a * ux.x + b * uy.x, bb = a * ux.y + b * uy.y;
    float m = inversesqrt(max(max(dot(tt, tt), dot(bb, bb)), 1e-12)) * flip;
    float z = sqrt(max(0.05, 1.0 - dot(t, t)));
    return normalize(tt * m * t.x + bb * m * t.y + n * z);
}
vec2 unpackXY(vec4 s) { return s.xy * 2.0 - 1.0; }
