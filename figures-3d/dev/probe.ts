import {
    BoxGeometry, DepthTexture, DirectionalLight, FloatType, HalfFloatType, HemisphereLight, InstancedMesh, Matrix4, Mesh,
    MeshStandardMaterial, PerspectiveCamera, PlaneGeometry, ShaderMaterial, SphereGeometry, Vector2, Vector3, WebGLRenderTarget, Color,
} from "three";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { renderer, scene, Sky } from "clay";
import type { Page } from "clay/test";

const W = 1280, H = 720;
const camera = new PerspectiveCamera(45, W / H, 0.1, 400);
camera.position.set(8, 5, 12);
camera.lookAt(0, 1, 0);
camera.aspect = W / H;
scene.add(camera);
renderer.camera = camera;
renderer.shadowMap.enabled = true;

const sun = new DirectionalLight(0xffd9a8, 4);
sun.position.set(-30, 18, -20);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.far = 120;
sun.shadow.cascades = { count: 3, fade: true };
scene.add(sun);
scene.add(new HemisphereLight(0x9ec4ff, 0x6b5a3a, 1.2));
const sky = new Sky({ sunPosition: new Vector3(-30, 18, -20), cloudCoverage: 0.4, cloudDensity: 0.5 });
scene.background = sky;
scene.environment = sky;
scene.environmentIntensity = 0.05;

const lit = new ShaderMaterial({
    lights: true,
    uniforms: { tint: { value: new Color(0.7, 0.6, 0.45) }, uTime: { value: 0 } },
    vertexShader: `
        #include <common>
        #include <shadowmap_pars_vertex>
        varying vec3 vN; varying vec3 vW; varying vec2 vUv2;
        void main() {
            vUv2 = uv;
            vec3 transformedNormal = normalMatrix * normal;
            vN = transformedNormal;
            vec4 wp = modelMatrix * vec4(position, 1.0);
            vW = wp.xyz;
            vec4 mvPosition = viewMatrix * wp;
            gl_Position = projectionMatrix * mvPosition;
            #include <shadowmap_vertex>
        }`,
    fragmentShader: `
        #include <common>
        #include <lights_pars_begin>
        #include <shadowmap_pars_fragment>
        #include <shadowmask_pars_fragment>
        #include <clay_planar_environment>
        uniform vec3 tint; uniform float uTime;
        varying vec3 vN; varying vec3 vW; varying vec2 vUv2;
        void main() {
            vec3 n = normalize(vN);
            vec3 dp = cross(dFdx(vW), dFdy(vW));
            float sh = getShadowMask();
            vec3 l = vec3(0.0);
            for (int i = 0; i < NUM_HEMI_LIGHTS; i++) l += getHemisphereLightIrradiance(hemisphereLights[i], n);
            for (int i = 0; i < NUM_DIR_LIGHTS; i++) l += directionalLights[i].color * max(dot(n, directionalLights[i].direction), 0.0) * sh;
            float checker = step(0.5, fract(vW.x * 0.5)) * 0.2 + 0.8;
            gl_FragColor = vec4(tint * checker * l / 3.14159 + 0.0 * dp, 1.0);
        }`,
});
const floor = new Mesh(new PlaneGeometry(80, 80), lit);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
const std = new MeshStandardMaterial({ color: new Color(0.7, 0.6, 0.45), roughness: 0.9 });
for (let i = 0; i < 7; i++) {
    const m = new Mesh(i % 2 === 0 ? new BoxGeometry(1, 3, 1) : new SphereGeometry(0.9, 32, 20), i < 4 ? lit : std);
    m.position.set(-6 + i * 2, 1.5, Math.sin(i) * 2);
    m.castShadow = true;
    m.receiveShadow = true;
    scene.add(m);
}
const inst = new InstancedMesh(new BoxGeometry(0.05, 1, 0.05), lit, 400);
const mat = new Matrix4();
for (let i = 0; i < 400; i++) {
    mat.makeTranslation(-10 + (i % 20), 0.5, 4 + Math.floor(i / 20) * 0.3);
    inst.setMatrixAt(i, mat);
}
inst.castShadow = true;
inst.receiveShadow = true;
scene.add(inst);

const depthTexture = new DepthTexture(W, H, FloatType);
const target = new WebGLRenderTarget(W, H, { type: HalfFloatType, samples: 4, depthTexture });
const post = new ShaderMaterial({
    uniforms: {
        tColor: { value: target.texture }, tDepth: { value: depthTexture },
        invProj: { value: new Matrix4() }, invView: { value: new Matrix4() }, res: { value: new Vector2(W, H) }, mode: { value: 0 },
    },
    depthTest: false, depthWrite: false,
    vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: `
        uniform sampler2D tColor; uniform sampler2D tDepth; uniform mat4 invProj; uniform mat4 invView; uniform vec2 res; uniform float mode;
        varying vec2 vUv;
        void main() {
            vec3 c = texture2D(tColor, vUv).rgb;
            float d = texture2D(tDepth, vUv).r;
            float n = 0.1; float f = 400.0;
            float lz = n * f / (d * (f - n) + n);
            vec2 ndc = vUv * 2.0 - 1.0;
            vec4 v = vec4(ndc * vec2(0.41421356 * res.x / res.y, 0.41421356) * lz, -lz, 1.0);
            vec3 w = (invView * v).xyz;
            if (mode > 1.5) gl_FragColor = vec4(fract(w), 1.0);
            else if (mode > 0.5) gl_FragColor = vec4(vec3(-v.z / 40.0), 1.0);
            else gl_FragColor = vec4(c / (1.0 + c), 1.0);
            #include <colorspace_fragment>
        }`,
});
const quad = new FullScreenQuad(post);

export function lateUpdate(): void {
    post.uniforms.invProj.value.copy(camera.projectionMatrix).invert();
    post.uniforms.invView.value.copy(camera.matrixWorld);
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    quad.render(renderer);
}

export default async function shot(page: Page): Promise<void> {
    await page.step(3);
    const sheet = page.sheet({ columns: 2 });
    sheet.add(await page.capture(), { width: 960 });
    post.uniforms.mode.value = 1; await page.step(2);
    sheet.add(await page.capture(), { width: 960 });
    post.uniforms.mode.value = 2; await page.step(2);
    sheet.add(await page.capture(), { width: 960 });
    console.log("proj", camera.projectionMatrix.elements.map((v) => v.toFixed(4)).join(" "));
    await sheet.save({ path: "probe.png" });
}
