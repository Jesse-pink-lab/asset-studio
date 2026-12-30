// Leaves: photographed sprays on bent cards, lit from the front, through the leaf, and by the piece of sky each one sees.
uniform sampler2D tPhoto;
uniform sampler2D tFacing;
uniform float uClipY;
varying vec3 vW;
varying vec3 vN;
varying vec2 vUv;
varying vec4 vC;
varying vec3 vTree;
varying float vUp;
void main() {
    if (vW.y < uClipY) discard;
    vec3 view = normalize(cameraPosition - vW);
    // Leaves right in front of the lens step aside.
    if (!isOrthographic && uClipY < -900.0 && smoothstep(1.0, 2.4, distance(cameraPosition, vW)) < hash12(gl_FragCoord.xy)) discard;
    // Trunks of distant trees and fruit are plain colour.
    bool plain = vUv.x > 1.5;
    vec4 twig = texture2D(tPhoto, vUv, -0.5), face = texture2D(tFacing, vUv, -0.5);
    vec2 dx = dFdx(vUv) * vec2(4096.0, 3072.0), dy = dFdy(vUv) * vec2(4096.0, 3072.0);
    float lod = 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-6));
    vec3 flatN = normalize(cross(dFdx(vW), dFdy(vW)) + 1e-9);
    float cover = 1.0;
    if (!plain) {
        // Near by, the outline is cut sharp to one pixel. Far away a leaf is smaller than a pixel, so its share of the pixel counts.
        float sharp = clamp((twig.a - 0.5) / max(fwidth(twig.a), 0.002) + 0.5, 0.0, 1.0);
        cover = mix(sharp, clamp(twig.a * 1.55, 0.0, 1.0), clamp(lod * 0.55 - 0.35, 0.0, 1.0));
    }
    if (isOrthographic || uClipY > -900.0) {
        // Shadows and reflections have one sample per pixel.
        if (cover < 0.5) discard;
        cover = 1.0;
    } else if (!plain) {
        // A card seen on its edge would show as a line, and close by its leaves would smear.
        float near = smoothstep(38.0, 22.0, distance(cameraPosition, vW));
        cover *= smoothstep(mix(0.05, 0.17, near), mix(0.28, 0.19, near), abs(dot(flatN, view)));
        // Layers that each half-fill a pixel must not all fill the same half.
        cover += (hash12(gl_FragCoord.xy + floor(vUv * 8.0) * 17.0) - 0.5) * cover * (1.0 - cover);
        if (cover < mix(0.12, 0.38, near)) discard;
    }
    vec3 tint = clamp(vC.rgb, 0.0, 1.0), rel = plain ? vec3(1.0) : twig.rgb * twig.rgb * 3.0;
    // Ivy, needles and bark never turn.
    float leafy = plain ? 0.0 : face.a, turns = smoothstep(0.075, 0.085, tint.g) * step(tint.r, tint.g * 1.02);
    vec3 albedo = treeColour(tint * rel, vec3(vTree.x, vTree.y * turns, vTree.z), leafy, vW);
    vec3 crown = normalize(vN), n = plain ? crown : bendNormal(crown, vW, vUv, (face.rg * 2.0 - 1.0) * 1.15, view);
    float ao = (0.21 + 0.79 * vC.a) * (plain ? 1.0 : 0.62 + 0.5 * face.b) * canopySky(vUp, vTree.z);
    // Coarse shadow maps miss how a crown shades itself; the open sky at each spot fills that in.
    float self = smoothstep(0.08, 0.5, vC.a), beyond = smoothstep(115.0, 160.0, distance(cameraPosition, vW));
    float sh = getShadowMask() * mix(0.3, 1.0, self) * mix(1.0, canopySun(vUp, vTree.z) * mix(0.3, 1.0, self), beyond);
    gl_FragColor = vec4(lightLeaves(albedo, n, crown, ao, leafy, vW, view, sh, viewMatrix), cover > 0.93 ? 1.0 : cover);
}
