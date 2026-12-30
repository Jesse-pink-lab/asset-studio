// Tiles of grass that wrap round the camera, rooted on the height map. normal: root x, root z, seed. uv: height, half width.
// Blades: position is across, along the blade, 0. Tufts (TUFT): photographed clumps on crossed cards; position is across, up, which card.
#include <common>
#include <shadowmap_pars_vertex>
uniform float uTime;
uniform sampler2D tNoise;
uniform sampler2D tHeight;
uniform sampler2D tGround;
uniform vec3 uEye;
uniform vec3 uLook;
uniform vec4 uRing; // tile size, tiles per side, near fade, far fade
uniform float uTall;
varying vec3 vW;
varying vec3 vN;
varying vec3 vGround;
varying vec4 vG; // along, dryness, seed, how short it is kept
#ifdef TUFT
uniform vec4 uCells[4];
varying vec2 vUv;
#endif
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float land(vec2 w) { vec4 h = textureLod(tHeight, w / 256.0 + 0.5, 0.0); return (h.r * 65280.0 + h.g * 255.0) / 65535.0 * 64.0 - 4.0; }
void main() {
    float T = uRing.x, K = uRing.y;
    vec2 cell = modelMatrix[3].xz;
    vec2 tile = cell + floor((uEye.xz / T - cell) / K + 0.5) * K;
    vec2 mid = (tile + 0.5) * T;
    vec2 to = mid - uEye.xz;
    float far = length(to);
    // Skip whole tiles behind the camera or past the ring.
    vec2 lk = normalize(uLook.xz + 1e-5);
    float hidden = step(uRing.w + T, far) + step(far, uRing.z - T * 1.5) + step(dot(to, lk), -T * 1.5 - abs(uLook.y) * 60.0);
    vec3 world = vec3(mid.x, -400.0, mid.y), n = vec3(0.0, 1.0, 0.0);
    vG = vec4(0.0);
    vGround = n;
#ifdef TUFT
    vUv = vec2(0.0);
#endif
    if (hidden < 0.5) {
        float spin = floor(hash(tile) * 4.0) * 1.5707963;
        vec2 q = normal.xy;
        q = vec2(cos(spin) * q.x - sin(spin) * q.y, sin(spin) * q.x + cos(spin) * q.y);
        vec2 root = mid + q * T;
        float seed = fract(normal.z + hash(tile + 3.7)), d = distance(root, uEye.xz);
        vec4 mask = textureLod(tGround, root / 256.0 + 0.5, 0.0);
        float edge = step(max(abs(root.x), abs(root.y)), 127.0), crop = textureLod(tHeight, root / 256.0 + 0.5, 0.0).b;
        vec4 big = textureLod(tNoise, root * 0.0093, 0.0), mids = textureLod(tNoise, root * 0.061 + 0.4, 0.0), knots = textureLod(tNoise, root * 0.42 + 0.7, 0.0);
        float live = mask.a * edge * smoothstep(0.02, 0.3, mask.a - seed * 0.85);
        float inn = smoothstep(uRing.z - 3.0, uRing.z + 1.0, d + (seed - 0.5) * 5.0);
        float outn = 1.0 - smoothstep(uRing.w * 0.72, uRing.w, d + (seed - 0.5) * uRing.w * 0.2);
        float dry = smoothstep(0.35, 0.78, big.r * 0.6 + mids.r * 0.4);
        // Knee-high in rough places, tussocky everywhere, cropped where sheep, scythes and feet go.
        float knot = smoothstep(0.3, 0.72, knots.r), rank = mix(0.5, 1.4, smoothstep(0.3, 0.75, mids.g * 0.55 + knot * 0.5)) * mix(0.62, 1.0, mask.a) * mix(1.0, 0.36 + 0.14 * knot, crop);
        float h = uv.x * uTall * rank * live * inn * outn;
#ifdef TUFT
        // Clumps stand apart, thick in the tussocks.
        // Whole patches of the meadow have few, others are all hummocks.
        h *= step(fract(seed * 7.31), (0.22 + 0.8 * knot) * mix(0.25, 1.15, smoothstep(0.36, 0.62, mids.b * 0.7 + big.g * 0.3)));
#endif
        if (h > 0.012) {
            float t = position.y, a = seed * 6.2831853 * 7.0, e = 0.6;
            vec2 face = vec2(cos(a), sin(a));
            vec3 base = vec3(root.x, land(root) - 0.015, root.y);
            float gust = textureLod(tNoise, root * 0.0085 - uTime * vec2(0.042, 0.015), 0.0).r, g = smoothstep(0.32, 0.78, gust);
            vec2 wind = vec2(0.94, 0.34) * (0.1 + 0.62 * g + 0.12 * sin(uTime * 3.1 + root.x * 1.7 + root.y * 1.3 + seed * 6.0) * (0.35 + g));
            vec3 ground = normalize(vec3(land(root - vec2(e, 0.0)) - land(root + vec2(e, 0.0)), 2.0 * e, land(root - vec2(0.0, e)) - land(root + vec2(0.0, e))));
#ifdef TUFT
            face = position.z < 0.5 ? face : vec2(-face.y, face.x);
            vec2 perp = vec2(-face.y, face.x);
            vec2 lean = (face * (fract(seed * 13.7) - 0.5) * 0.5 + wind * 0.8) * t * t * h;
            world = base + vec3(perp.x, 0.0, perp.y) * position.x * uv.y * h / max(uv.x * uTall, 0.05) + vec3(lean.x, t * h * 1.06, lean.y);
            float pick = fract(seed * 3.77);
            int k = pick < mix(0.72, 0.42, dry) ? 0 : pick < 0.8 ? 1 : pick < 0.93 ? 2 : 3;
            vUv = mix(uCells[k].xy, uCells[k].zw, vec2(position.x * (fract(seed * 5.1) < 0.5 ? 0.5 : -0.5) + 0.5, t));
            n = normalize(ground + vec3(face.x, 0.25, face.y) * 0.35);
#else
            vec2 lean = face * (0.28 + 0.62 * fract(seed * 13.7)) + wind;
            float bend = t * t, drop = dot(lean, lean) * bend * 0.32;
            // Far blades widen so the sward keeps its density.
            vec2 perp = vec2(-face.y, face.x);
            vec3 eyeDir = normalize(uEye - base);
            vec2 billboard = normalize(vec2(-eyeDir.z, eyeDir.x) + 1e-5);
            perp = normalize(mix(perp, billboard * sign(dot(perp, billboard) + 1e-4), 0.6));
            world = base + vec3(lean.x * bend * h, (t - drop) * h, lean.y * bend * h) + vec3(perp.x, 0.0, perp.y) * position.x * uv.y;
            vec3 blade = normalize(vec3(face.x, 0.35, face.y));
            n = normalize(ground + blade * 0.38 + vec3(perp.x, 0.0, perp.y) * position.x * 0.45);
#endif
            vGround = ground;
            vG = vec4(t, dry, seed, crop);
        }
    }
    vW = world;
    vN = n;
    vec3 transformedNormal = (viewMatrix * vec4(n, 0.0)).xyz;
    vec4 mvPosition = viewMatrix * vec4(world, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    #include <shadowmap_vertex>
}
