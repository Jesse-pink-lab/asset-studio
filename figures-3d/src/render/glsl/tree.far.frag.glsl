uniform sampler2D tFar;
uniform sampler2D tFarN;
uniform float uClipY;
varying vec3 vW;
varying vec2 vUvA;
varying vec2 vUvB;
varying vec3 vTree;
varying vec4 vPose;
void main() {
    if (vW.y < uClipY) discard;
    vec4 a = texture2D(tFar, vUvA, -0.6), b = texture2D(tFar, vUvB, -0.6);
    float wa = a.a * (1.0 - vPose.x), wb = b.a * vPose.x, alpha = wa + wb;
    vec2 dx = dFdx(vUvA) * vec2(2048.0, 4096.0), dy = dFdy(vUvA) * vec2(2048.0, 4096.0);
    float lod = 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-6));
    float cover = mix(clamp((alpha - 0.4) / max(fwidth(alpha), 0.05) + 0.5, 0.0, 1.0), clamp(alpha * 1.4, 0.0, 1.0), clamp(lod * 0.6 + 0.2, 0.0, 1.0));
    if (uClipY > -900.0) { if (cover < 0.5) discard; cover = 1.0; }
    cover += (hash12(gl_FragCoord.xy) - 0.5) * cover * (1.0 - cover);
    if (cover < 0.12) discard;
    vec3 root = (a.rgb * wa + b.rgb * wb) / max(alpha, 1e-3), base = root * root;
    vec4 f = mix(texture2D(tFarN, vUvA), texture2D(tFarN, vUvB), vPose.x);
    vec3 q = f.rgb * 2.0 - 1.0, n = normalize(vec3(q.x * vPose.w + q.z * vPose.z, q.y, q.z * vPose.w - q.x * vPose.z) + 1e-4);
    vec3 view = normalize(cameraPosition - vW);
    float leafy = smoothstep(0.95, 1.25, base.g / max(base.r, 1e-3)), turns = smoothstep(0.05, 0.065, base.g);
    vec3 albedo = treeColour(base, vec3(vTree.x, vTree.y * turns, vTree.z), leafy, vW);
    float up = vPose.y, ao = (0.1 + 0.9 * f.a) * mix(0.7, 1.05, f.a) * canopySky(up, vTree.z);
    // No shadow map reaches this far: the crown shades itself, and its neighbours shade its lower half.
    float sh = getShadowMask() * mix(0.1, 1.0, smoothstep(0.2, 0.6, f.a)) * canopySun(up, vTree.z);
    gl_FragColor = vec4(lightLeaves(albedo, n, n, ao, leafy, vW, view, sh, viewMatrix), cover);
}
