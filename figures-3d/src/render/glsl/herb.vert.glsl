// Weeds, flowers, grain and reeds: photographed plants on crossed cards that stand on the height map and bow in the wind.
// uv.x below 0 marks plain colour (stems, stones). color: tint and open sky. _root: offset of the plant's own foot, height up the plant 0..1.
#include <common>
#include <shadowmap_pars_vertex>
attribute vec3 _root;
uniform float uTime;
uniform float uSway;
uniform float uFade;
uniform vec3 uEye;
uniform sampler2D tNoise;
uniform sampler2D tHeight;
uniform sampler2D tGround;
uniform float uLawn; // meadow plants need this much grass round their foot
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;
varying float vUp;
#ifdef MOWN
varying float vStub; // what is left standing is no higher than this share of the plant
varying float vLaid; // 1: cut, and in the open light
#endif
float land(vec2 w) { vec4 h = textureLod(tHeight, w / 256.0 + 0.5, 0.0); return (h.r * 65280.0 + h.g * 255.0) / 65535.0 * 64.0 - 4.0; }
void main() {
    vUv = uv;
    vUp = _root.z;
    vec4 world = modelMatrix * vec4(position, 1.0);
    vec2 foot = (modelMatrix * vec4(_root.x, 0.0, _root.y, 1.0)).xz;
    float own = fract(sin(dot(floor(foot * 7.0), vec2(12.99, 78.23))) * 43758.5), far = distance(uEye.xz, foot);
    vC = vec4(color.rgb * color.rgb * (0.82 + 0.36 * own), color.a);
    // Plants thin out with distance and shrink away one by one.
    float stay = smoothstep(uFade * (0.62 + 0.38 * own), uFade * (0.5 + 0.38 * own), far);
    stay *= step(uLawn, textureLod(tGround, foot / 256.0 + 0.5, 0.0).a);
    float e = 0.6;
    vec3 ground = normalize(vec3(land(foot - vec2(e, 0.0)) - land(foot + vec2(e, 0.0)), 2.0 * e, land(foot - vec2(0.0, e)) - land(foot + vec2(0.0, e))));
    world.y += land(foot) - modelMatrix[3].y;
    // Things that lie flat follow the slope.
    world.y += dot(world.xz - foot, -ground.xz / ground.y) * step(_root.z, 0.06);
    world.xyz = mix(vec3(foot.x, land(foot) - 0.05, foot.y), world.xyz, stay);
    float down = 0.0;
#ifdef MOWN
    vStub = 9.0;
    vLaid = 0.0;
    down = mown(foot);
    vLaid = down;
    if (down > 0.0) {
        float other = fract(own * 17.31), third = fract(own * 43.7);
        if (own < 0.46) vStub = 0.10 + 0.07 * other;
        else {
            // Swept off its foot to the mower's left, into the swath.
            vec2 left = vec2(-uField.z, uField.w), q = foot - uField.xy;
            float u = q.x * uField.z - q.y * uField.w - uEdge.x, x = floor(u / uEdge.y) * uEdge.y + uEdge.z - u, a = (other - 0.5) * 1.3, up = world.y - land(foot), g = down * down * (3.0 - 2.0 * down), lie = 1.52 * g;
            left = vec2(left.x * cos(a) - left.y * sin(a), left.x * sin(a) + left.y * cos(a));
            vec2 slide = vec2(-uField.z, uField.w) * max(0.0, 0.30 + 0.35 * third - x) * g * (third < 0.34 ? 0.25 * other : 1.0), side = world.xz - foot;
            world.xz = foot + slide + side * (1.0 - 0.5 * g) + left * up * sin(lie);
            world.y = land(foot + slide) + up * cos(lie) * (1.0 - g) + (0.03 + 0.20 * other * other) * g + side.x * 0.25 * g;
        }
    }
#endif
    float gust = textureLod(tNoise, world.xz * 0.0085 - uTime * vec2(0.042, 0.015), 0.0).r, g = smoothstep(0.32, 0.78, gust), b = _root.z * _root.z;
    float w = 0.06 + 0.5 * g + 0.09 * sin(uTime * 2.9 + world.x * 1.3 + world.z * 1.1) + 0.05 * sin(uTime * 5.1 + own * 6.28);
    b *= 1.0 - down;
    world.xz += vec2(0.94, 0.34) * w * b * uSway;
    world.y -= w * w * b * uSway * 0.35;
    vW = world.xyz;
    vN = normalize(ground + normalize((modelMatrix * vec4(normal, 0.0)).xyz) * 0.55);
    vec3 transformedNormal = (viewMatrix * vec4(vN, 0.0)).xyz;
    vec4 mvPosition = viewMatrix * world;
    gl_Position = projectionMatrix * mvPosition;
    if (stay <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    #include <shadowmap_vertex>
}
