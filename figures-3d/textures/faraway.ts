// Photographs every kind of tree from eight sides, for the pictures that stand in for trees far away.
// Shared by faraway.png.ts (colour, outline) and faraway_n.png.ts (facing, open sky). Bake models/trees.ts first.
import { DoubleSide, HalfFloatType, IUniform, LinearFilter, Mesh, Object3D, OrthographicCamera, PlaneGeometry, ShaderMaterial, Vector2, Vector4, WebGLRenderTarget } from "three";
import { assets, renderer, scene } from "clay";
import { kinds, SIDES, SUNK } from "../src/world/species";
import { barkMaps, sprayMaps } from "../src/render/foliage";

const CELL = 256, OVER = 2, W = SIDES * CELL, H = kinds.length * CELL, UP = 0.105;
const what: IUniform<number> = { value: 0 };
const vertexShader = `
uniform vec4 uCell; uniform vec2 uTurn; uniform vec4 uBox;
varying vec3 vP; varying vec3 vN; varying vec2 vUv; varying vec4 vC; varying vec3 vD;
void main() {
    vUv = uv; vC = vec4(color.rgb * color.rgb, color.a); vN = normal; vP = position;
    vec3 to = vec3(uTurn.y, 0.0, uTurn.x);
    vD = to;
    float ahead = dot(position, to), tilt = ${UP};
    vec2 q = vec2(position.x * uTurn.x - position.z * uTurn.y, position.y - ahead * tilt);
    q = vec2(q.x / uBox.x, (q.y / uBox.y + uBox.z) / (1.0 + uBox.z) * 2.0 - 1.0);
    gl_Position = vec4(uCell.xy + q * uCell.zw, 0.5 + 0.45 * (ahead + position.y * tilt) / (uBox.x + uBox.y), 1.0);
}`;
const bend = `
uniform float uWhat; varying vec3 vP; varying vec3 vN; varying vec2 vUv; varying vec4 vC; varying vec3 vD;
vec3 bend(vec3 n, vec2 t) {
    vec3 dx = dFdx(vP), dy = dFdy(vP); vec2 ux = dFdx(vUv), uy = dFdy(vUv);
    float flip = dot(cross(dx, dy), vD) < 0.0 ? -1.0 : 1.0;
    vec3 a = cross(dy, n), b = cross(n, dx), tt = a * ux.x + b * uy.x, bb = a * ux.y + b * uy.y;
    float m = inversesqrt(max(max(dot(tt, tt), dot(bb, bb)), 1e-12)) * flip;
    return normalize(tt * m * t.x + bb * m * t.y + n * sqrt(max(0.05, 1.0 - dot(t, t))));
}
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
// 0: colour, 1: facing, 2: outline and open sky.
vec4 show(vec3 albedo, vec3 n, float ao, float cover) { return vec4(uWhat < 0.5 ? sqrt(clamp(albedo, 0.0, 1.0)) : uWhat < 1.5 ? n * 0.5 + 0.5 : vec3(1.0, ao, 0.0), cover); }`;
const leafFragment = bend + `
uniform sampler2D tPhoto; uniform sampler2D tFacing;
void main() {
    bool plain = vUv.x > 1.5;
    vec4 twig = texture2D(tPhoto, vUv, -1.0), face = texture2D(tFacing, vUv, -1.0);
    vec3 g = normalize(cross(dFdx(vP), dFdy(vP)) + 1e-9);
    float cover = plain ? 1.0 : clamp(twig.a * 1.35, 0.0, 1.0) * smoothstep(0.03, 0.2, abs(dot(g, vD)));
    cover += plain ? 0.0 : (hash(gl_FragCoord.xy + floor(vUv * 9.0) * 13.0) - 0.5) * 0.25 * step(0.02, cover);
    if (cover < 0.1) discard;
    vec3 n = normalize(vN);
    gl_FragColor = show(vC.rgb * (plain ? vec3(1.0) : twig.rgb * twig.rgb * 3.0), plain ? n : bend(n, (face.rg * 2.0 - 1.0) * 0.9), vC.a * (plain ? 1.0 : 0.7 + 0.4 * face.b), cover);
}`;
const barkFragment = bend + `
uniform sampler2D tPhoto; uniform sampler2D tDetail;
void main() {
    vec4 d = texture2D(tDetail, vUv); vec3 c = texture2D(tPhoto, vUv).rgb;
    gl_FragColor = show(vC.rgb * c * c * 3.0 * mix(0.42, 1.1, smoothstep(0.05, 0.75, d.b)), normalize(vN), vC.a, 1.0);
}`;
const flat = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.5, 1.0); }`;

export function photograph(facing: boolean): WebGLRenderTarget {
    const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
    camera.position.z = 1;
    scene.add(camera);
    const model = assets.gltf("assets/models/trees.glb").scene, shown: Object3D[] = [];
    for (let r = 0; r < kinds.length; r++) for (let c = 0; c < SIDES; c++) for (const part of ["leaves", "bark"]) {
        const k = kinds[r], o = model.getObjectByName(`${k.id}_0_${part}`), a = (c / SIDES) * Math.PI * 2, bark = barkMaps[k.bark];
        if (!(o instanceof Mesh)) continue;
        const place = {
            uWhat: what, uTurn: { value: new Vector2(Math.cos(a), Math.sin(a)) }, uBox: { value: new Vector4(k.wide, k.tall, SUNK, 0) },
            uCell: { value: new Vector4(((c + 0.5) / SIDES) * 2 - 1, 1 - ((r + 0.5) / kinds.length) * 2, 0.985 / SIDES, 0.985 / kinds.length) },
        };
        const m = new Mesh(o.geometry, part === "leaves"
            ? new ShaderMaterial({ side: DoubleSide, alphaToCoverage: true, uniforms: { ...place, tPhoto: { value: sprayMaps.photo }, tFacing: { value: sprayMaps.facing } }, vertexShader, fragmentShader: leafFragment })
            : new ShaderMaterial({ side: DoubleSide, uniforms: { ...place, tPhoto: { value: bark[1] }, tDetail: { value: bark[0] } }, vertexShader, fragmentShader: barkFragment }));
        m.frustumCulled = false;
        scene.add(m);
        shown.push(m);
    }
    renderer.setClearColor(0x000000, 0);
    const big = new WebGLRenderTarget(W * OVER, H * OVER, { samples: 4, type: HalfFloatType });
    const quad = new Mesh(new PlaneGeometry(2, 2));
    quad.frustumCulled = false;
    quad.visible = false;
    scene.add(quad);
    // Each picture is taken large and shrunk, so thin twigs keep their share of a pixel.
    const small = [0, 1, 2].map((q: number): WebGLRenderTarget => {
        for (const o of shown) o.visible = true;
        what.value = q;
        renderer.setRenderTarget(big);
        renderer.render(scene, camera);
        for (const o of shown) o.visible = false;
        const t = new WebGLRenderTarget(W, H, { type: HalfFloatType, minFilter: LinearFilter, magFilter: LinearFilter });
        quad.material = new ShaderMaterial({ depthTest: false, depthWrite: false, uniforms: { tMap: { value: big.texture } }, vertexShader: flat, fragmentShader: `uniform sampler2D tMap; varying vec2 vUv; void main() { gl_FragColor = vec4(texture2D(tMap, vUv).rgb, 1.0); }` });
        quad.visible = true;
        renderer.setRenderTarget(t);
        renderer.render(scene, camera);
        quad.visible = false;
        return t;
    });
    const out = new WebGLRenderTarget(W, H);
    quad.material = new ShaderMaterial({
        depthTest: false, depthWrite: false, uniforms: { tMap: { value: small[facing ? 1 : 0].texture }, tCover: { value: small[2].texture }, uSize: { value: new Vector2(W, H) }, uCells: { value: new Vector2(SIDES, kinds.length) } }, vertexShader: flat,
        fragmentShader: `
            uniform sampler2D tMap; uniform sampler2D tCover; uniform vec2 uSize; uniform vec2 uCells; varying vec2 vUv;
            void main() {
                vec4 own = vec4(texture2D(tMap, vUv).rgb, 0.0); vec2 c0 = texture2D(tCover, vUv).rg; vec4 sum = vec4(own.rgb, c0.g); float w = c0.r;
                // Colour spreads outwards into the empty part, so edges and small copies never darken.
                vec2 cell = floor(vUv * uCells);
                for (int i = 1; i <= 72; i++) {
                    if (w > 0.35) break;
                    float r = 0.6 + float(i) * 0.32, a = float(i) * 2.39996; vec2 p = vUv + vec2(cos(a), sin(a)) * r / uSize;
                    if (floor(p * uCells) != cell) continue;
                    vec2 c = texture2D(tCover, p).rg; float k = exp(-r * 0.16);
                    sum += vec4(texture2D(tMap, p).rgb, c.g) * k; w += c.r * k;
                }
                vec4 v = sum / max(w, 1e-4);
                gl_FragColor = ${facing ? "vec4(w > 1e-3 ? v.rgb : vec3(0.5, 0.9, 0.5), w > 1e-3 ? v.a : 0.6)" : "vec4(w > 1e-3 ? v.rgb : vec3(0.25, 0.32, 0.16), c0.r)"};
            }`,
    });
    quad.visible = true;
    renderer.setRenderTarget(out);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    return out;
}
