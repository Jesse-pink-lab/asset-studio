// River surface. `normal` carries the flow direction, uv the distance (along, across) in metres.
uniform sampler2D tRipple;
uniform sampler2D tUnder;
uniform sampler2D tUnderDepth;
uniform sampler2D tMirror;
uniform mat4 uMirrorVP;
uniform vec4 uProj;
uniform float uPlanar;
uniform float uSpeed;
uniform float uRough;
uniform float uDeep;
uniform vec4 uFoam[24];
uniform vec4 uRing[10];
varying vec3 vW;
varying vec3 vFlow;
varying vec2 vS;
varying vec4 vClip;
varying vec4 vC;

float bedZ(vec2 uv) { float d = texture2D(tUnderDepth, uv).r; return uProj.z * uProj.w / (d * (uProj.w - uProj.z) + uProj.z); }
void main() {
    vec3 toEye = cameraPosition - vW;
    float dist = length(toEye);
    vec3 view = toEye / dist;
    vec3 along = normalize(vFlow), across = vec3(-along.z, 0.0, along.x);
    float t = uTime * uSpeed;
    // Three scales of ripple riding the current, the fine one fading with distance.
    vec2 r1 = texture2D(tRipple, vec2(vS.x - t * 0.95, vS.y) * vec2(0.085, 0.11)).xy * 2.0 - 1.0;
    vec2 r2 = texture2D(tRipple, vec2(vS.x - t * 1.35, vS.y * 1.1 + 0.4 * sin(vS.x * 0.21)) * vec2(0.21, 0.26) + 0.33).xy * 2.0 - 1.0;
    vec2 r3 = texture2D(tRipple, vec2(vS.x - t * 1.75, vS.y + 0.2 * sin(vS.x * 0.7)) * vec2(0.62, 0.7) + 0.71).xy * 2.0 - 1.0;
    vec2 w4 = texture2D(tRipple, vW.xz * 0.05 + uTime * vec2(0.013, 0.009)).xy * 2.0 - 1.0;
    float gust = smoothstep(0.35, 0.75, texture2D(tNoise, vW.xz * 0.012 - uTime * vec2(0.012, 0.005)).r);
    vec2 r = (r1 * 0.55 + r2 * 0.5 + w4 * 0.35) * (0.55 + 0.6 * gust) + r3 * 0.42 * smoothstep(48.0, 6.0, dist);

    // Foam sources: rocks, piers, the wheel, the race.
    float foam = 0.0, chop = 0.0;
    for (int i = 0; i < 24; i++) {
        vec4 f = uFoam[i];
        if (f.w <= 0.0) continue;
        vec2 q = vW.xz - f.xy;
        float a = dot(q, along.xz), b = dot(q, across.xz);
        // A tight collar upstream, a long wake below.
        float wake = a > 0.0 ? a / (f.z * 4.2) : -a / (f.z * 1.15);
        float side = abs(b) / (f.z * (1.05 + 0.32 * max(a, 0.0) / f.z));
        float k = max(0.0, 1.0 - sqrt(wake * wake + side * side));
        foam = max(foam, k * f.w);
        chop += k * f.w;
    }
    for (int i = 0; i < 10; i++) {
        vec4 f = uRing[i];
        if (f.w <= 0.0) continue;
        vec2 q = vW.xz - f.xy;
        float d = length(q);
        float ring = sin((d - f.z) * 11.0) * exp(-abs(d - f.z) * 2.2) * f.w * smoothstep(3.4, 0.2, d);
        r += (q.x * along.xz + q.y * across.xz) / max(d, 0.05) * ring * 0.5;
    }
    r *= 1.0 + 1.4 * min(chop, 1.0);
    float calm = 1.0 / (1.0 + dist * 0.012);
    vec3 n = normalize(vec3(0.0, 1.0, 0.0) + (along * r.x + across * r.y) * uRough * calm);

    vec2 suv = vClip.xy / vClip.w * 0.5 + 0.5;
    float zw = vClip.w;
    float stretch = dist / zw;
    float raw = max(bedZ(suv) - zw, 0.0) * stretch;
    vec2 bend = n.xz * vec2(1.0, 0.6) * 0.11 * clamp(raw, 0.0, 1.2) / (1.0 + dist * 0.05);
    float zb = bedZ(suv + bend);
    vec2 uv = zb < zw ? suv : suv + bend;
    float thick = max(bedZ(uv) - zw, 0.0) * stretch;
    float depth = thick * max(view.y, 0.06);
    vec3 bed = texture2D(tUnder, uv).rgb;
    float sh = getShadowMask();
    vec3 lit = uSunColor * sh * max(uSunDir.y, 0.05) + skyLight(vec3(0.0, 1.0, 0.0));
    vec3 pass = exp(-vec3(0.78, 0.46, 0.56) * thick * uDeep);
    vec3 body = vec3(0.014, 0.024, 0.0175) * lit * 0.55;
    vec3 c = bed * pass + body * (1.0 - pass);

    float f = 0.02 + 0.98 * pow(1.0 - sat(dot(n, view)), 5.0);
    vec3 dir = reflect(-view, n);
    dir.y = abs(dir.y);
    vec3 mirror = skyMirror(dir) / PI;
    if (uPlanar > 0.5) {
        vec4 m = uMirrorVP * vec4(vW + vec3(n.x, 0.0, n.z) * (0.9 + dist * 0.045), 1.0);
        vec2 muv = m.xy / m.w * 0.5 + 0.5;
        muv = clamp(muv, 0.002, 0.998);
        mirror = texture2D(tMirror, muv).rgb;
    }
    c = mix(c, mirror, f);
    vec3 sparkle = normalize(vec3(0.0, 1.0, 0.0) + (along * (r.x + r3.x * 0.6) + across * (r.y + r3.y * 0.6)) * uRough * calm * 1.5);
    c += uSunColor * sh * min(ggx(sparkle, view, uSunDir, 0.13), 14.0) * 0.055;

    // Foam and scum where the water is broken or shallow.
    float shore = smoothstep(0.13, 0.015, depth) * smoothstep(0.0, 0.012, depth) * 0.42 * uPlanar;
    float web = texture2D(tRipple, vec2(vS.x - t * 1.1, vS.y) * 0.31 + r * 0.02).a;
    float web2 = texture2D(tRipple, vec2(vS.x - t * 1.5, vS.y) * 0.83 + 0.4).a;
    float amount = clamp(max(foam, shore) + vC.r, 0.0, 1.0);
    float ff = smoothstep(1.02 - amount, 1.32 - amount * 0.8, web * 0.72 + web2 * 0.5) * smoothstep(0.02, 0.12, amount);
    ff = max(ff, smoothstep(0.72, 1.0, amount) * 0.8);
    vec3 white = vec3(0.74, 0.77, 0.76) / PI * lit;
    vec3 pv = (viewMatrix * vec4(vW, 1.0)).xyz, nv = (viewMatrix * vec4(n, 0.0)).xyz;
    vec3 lamps = lampLight(pv, nv);
    c += lamps * 0.02;
    white += vec3(0.7) / PI * lamps;
    c = mix(c, white, ff * 0.86);
    gl_FragColor = vec4(c, 1.0);
}
