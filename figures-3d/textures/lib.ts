// Shared by the .png.ts scripts: draws a GLSL surface, then packs it for the game's materials.
import { FloatType, Material, Mesh, NearestFilter, OrthographicCamera, PlaneGeometry, ShaderMaterial, WebGLRenderTarget } from "three";
import { renderer, scene } from "clay";
import noise from "./noise.glsl";

const vertexShader = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

function draw(material: Material, target: WebGLRenderTarget): void {
    const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
    camera.position.z = 1;
    scene.add(camera);
    const quad = new Mesh(new PlaneGeometry(2, 2), material);
    quad.frustumCulled = false;
    scene.add(quad);
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    scene.remove(quad);
    scene.remove(camera);
}

/** Runs `vec4 surface(vec2 uv)` once per pixel and keeps the four channels as they are. */
export function plain(surface: string, size: number): WebGLRenderTarget {
    const target = new WebGLRenderTarget(size, size);
    draw(new ShaderMaterial({
        depthTest: false, depthWrite: false, vertexShader,
        fragmentShader: noise + surface + `varying vec2 vUv; void main() { gl_FragColor = surface(vUv); }`,
    }), target);
    return target;
}

/**
 * `surface` returns (height 0..1, tone 0..1, unused, unused). The result holds the tangent-space normal in RG,
 * the height in B and the tone in A. `bump` is the height range as a fraction of the tile's width.
 */
export function detail(surface: string, size: number, bump: number): WebGLRenderTarget {
    const first = new WebGLRenderTarget(size, size, { type: FloatType, minFilter: NearestFilter, magFilter: NearestFilter });
    draw(new ShaderMaterial({
        depthTest: false, depthWrite: false, vertexShader,
        fragmentShader: noise + surface + `varying vec2 vUv; void main() { gl_FragColor = surface(vUv); }`,
    }), first);
    const target = new WebGLRenderTarget(size, size);
    draw(new ShaderMaterial({
        depthTest: false, depthWrite: false, vertexShader,
        uniforms: { tHeight: { value: first.texture }, size: { value: size }, bump: { value: bump } },
        fragmentShader: `
            uniform sampler2D tHeight; uniform float size; uniform float bump; varying vec2 vUv;
            float at(vec2 o) { return texture2D(tHeight, fract(vUv + o / size)).r; }
            void main() {
                vec4 c = texture2D(tHeight, vUv);
                float tl = at(vec2(-1.0, 1.0)), t = at(vec2(0.0, 1.0)), tr = at(vec2(1.0, 1.0));
                float l = at(vec2(-1.0, 0.0)), r = at(vec2(1.0, 0.0));
                float bl = at(vec2(-1.0, -1.0)), b = at(vec2(0.0, -1.0)), br = at(vec2(1.0, -1.0));
                vec2 g = vec2((tr + 2.0 * r + br) - (tl + 2.0 * l + bl), (tl + 2.0 * t + tr) - (bl + 2.0 * b + br)) / 8.0;
                vec3 n = normalize(vec3(-g * bump * size, 1.0));
                gl_FragColor = vec4(n.xy * 0.5 + 0.5, clamp(c.r, 0.0, 1.0), clamp(c.g, 0.0, 1.0));
            }`,
    }), target);
    return target;
}
