// Draws the frame: helper views, the lit scene, then air, bloom, lens and grade.
import {
    Color, DepthTexture, FloatType, HalfFloatType, LinearFilter, Matrix4, Mesh, Object3D, OrthographicCamera, PerspectiveCamera,
    ShaderMaterial, SphereGeometry, Texture, UnsignedByteType, Vector2, Vector3, Vector4, WebGLRenderTarget,
} from "three";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { renderer, scene } from "clay";
import { mood } from "../day";
import { clip, heavens, maps, sky } from "./globals";
import { LAYER_MIRROR, LAYER_SUN, LAYER_UNDER } from "./materials";
import light from "./glsl/light.glsl";
import skyLib from "./glsl/sky.glsl";
import skyVert from "./glsl/sky.vert.glsl";
import skyFrag from "./glsl/sky.frag.glsl";
import postVert from "./glsl/post.vert.glsl";
import depthLib from "./glsl/depth.glsl";
import aoFrag from "./glsl/ao.frag.glsl";
import mistFrag from "./glsl/mist.frag.glsl";
import composeFrag from "./glsl/compose.frag.glsl";
import downFrag from "./glsl/down.frag.glsl";
import lensFrag from "./glsl/lens.frag.glsl";
import gradeFrag from "./glsl/grade.frag.glsl";
import fxaaFrag from "./glsl/fxaa.frag.glsl";

/** light.glsl without its point lights, for passes that light nothing. */
const plainLight = light.split("vec3 lampLight")[0];

export const skyDome = new Mesh(new SphereGeometry(1, 48, 32), new ShaderMaterial({
    name: "sky", side: 2, transparent: true, depthTest: true, depthWrite: false,
    uniforms: { ...sky, ...heavens },
    vertexShader: skyVert,
    fragmentShader: plainLight + skyLib + skyFrag,
}));
skyDome.frustumCulled = false;
skyDome.renderOrder = -10;
skyDome.layers.enable(LAYER_MIRROR);
scene.add(skyDome);

const blank: Texture = maps.noise;
/** Clay picks the sampler type when a uniform is created, so depth inputs start out as depth textures. */
const blankDepth = new DepthTexture(4, 4, FloatType);
const proj = { value: new Vector4(1, 1, 0.1, 1000) };
const camWorld = { value: new Matrix4() };
const camPos = { value: new Vector3() };
const depthRef = { value: blankDepth };

/** steady: shadows are drawn anew for every picture, not for every other one. */
export const lens = { focus: 30, aperture: 0, enabled: false, fade: 1, steady: true };
export const lamps = {
    uLampPos: { value: Array.from({ length: 8 }, () => new Vector3(0, -500, 0)) },
    uLampCol: { value: Array.from({ length: 8 }, () => new Color(0, 0, 0)) },
};

function full(fragmentShader: string): string { return depthLib + fragmentShader; }
const flat = { depthTest: false, depthWrite: false, vertexShader: postVert };

const aoMat = new ShaderMaterial({ ...flat, uniforms: { tDepth: depthRef, uProj: proj, uTexel: { value: new Vector2() }, uRadius: { value: 1.7 } }, fragmentShader: full(aoFrag) });
const sunVP = { value: new Matrix4() };
const mistMat = new ShaderMaterial({
    ...flat,
    uniforms: {
        ...sky, tDepth: depthRef, uProj: proj, uTexel: { value: new Vector2() }, tSun: { value: blankDepth }, uSunVP: sunVP, uCamWorld: camWorld, uCamPos: camPos,
        uMist: mood.uMist, uMistTop: mood.uMistTop, uDust: mood.uDust, uMistSun: mood.uMistSun, uMistSky: mood.uMistSky, uLampPos: lamps.uLampPos, uLampCol: lamps.uLampCol,
    },
    fragmentShader: plainLight + depthLib + mistFrag,
});
const composeMat = new ShaderMaterial({
    ...flat,
    uniforms: {
        ...sky, ...heavens, tDepth: depthRef, uProj: proj, uTexel: { value: new Vector2() }, tScene: { value: blank }, tAo: { value: blank }, tMist: { value: blank },
        uCamWorld: camWorld, uCamPos: camPos, uHaze: mood.uHaze, uAoPower: { value: 1.35 }, uHalf: { value: new Vector2() },
    },
    fragmentShader: plainLight + skyLib + depthLib + composeFrag,
});
const downMat = new ShaderMaterial({ ...flat, uniforms: { tMap: { value: blank }, uTexel: { value: new Vector2() }, uFirst: { value: 0 } }, fragmentShader: downFrag });
const lensMat = new ShaderMaterial({ ...flat, uniforms: { tDepth: depthRef, uProj: proj, uTexel: { value: new Vector2() }, tMap: { value: blank }, uFocus: { value: 30 }, uAperture: { value: 0 } }, fragmentShader: full(lensFrag) });
export const gradeMat = new ShaderMaterial({
    ...flat,
    uniforms: {
        tMap: { value: blank }, tBloom: { value: blank }, tBloomB: { value: blank }, tBloomC: { value: blank }, uSizeB: { value: new Vector2(1, 1) }, uSizeC: { value: new Vector2(1, 1) }, uExposure: mood.uExposure, uBloom: { value: 0.075 }, uFade: mood.uFade, uShadowTint: mood.uShadowTint, uLightTint: mood.uLightTint,
        uSat: mood.uSat, uContrast: mood.uContrast, uClock: { value: 0 }, uSize: { value: new Vector2(1, 1) },
    },
    fragmentShader: gradeFrag,
});
const fxaaMat = new ShaderMaterial({ ...flat, uniforms: { tMap: { value: blank }, uTexel: { value: new Vector2() }, uSharpen: { value: 0.16 } }, fragmentShader: fxaaFrag });

const quadAo = new FullScreenQuad(aoMat), quadMist = new FullScreenQuad(mistMat), quadCompose = new FullScreenQuad(composeMat);
const quadDown = new FullScreenQuad(downMat), quadLens = new FullScreenQuad(lensMat), quadGrade = new FullScreenQuad(gradeMat), quadFxaa = new FullScreenQuad(fxaaMat);

/** What the water reads: the bed below it and the world above it, upside down. */
export const waterViews = {
    tUnder: { value: blank }, tUnderDepth: { value: blankDepth }, tMirror: { value: blank }, uMirrorVP: { value: new Matrix4() }, uProj: proj, uScreen: { value: new Vector2(1, 1) },
};

const SUN_SIZE = 2048, SUN_HALF = 125;
const sunDepth = new DepthTexture(SUN_SIZE, SUN_SIZE, FloatType);
const sunTarget = new WebGLRenderTarget(SUN_SIZE, SUN_SIZE, { depthTexture: sunDepth, type: UnsignedByteType });
const sunCam = new OrthographicCamera(-SUN_HALF, SUN_HALF, SUN_HALF, -SUN_HALF, 1, 520);
sunCam.layers.set(LAYER_SUN);
mistMat.uniforms.tSun.value = sunDepth;

const mirrorCam = new PerspectiveCamera(50, 1, 0.1, 1800);
mirrorCam.layers.set(LAYER_MIRROR);
const underCam = new PerspectiveCamera(50, 1, 0.1, 1800);
underCam.layers.set(LAYER_UNDER);

type Buffers = {
    w: number; h: number; main: WebGLRenderTarget; mainDepth: DepthTexture; under: WebGLRenderTarget; underDepth: DepthTexture; mirror: WebGLRenderTarget;
    ao: WebGLRenderTarget; mist: WebGLRenderTarget; small: WebGLRenderTarget[]; comp: WebGLRenderTarget; lens: WebGLRenderTarget; ldr: WebGLRenderTarget;
};
function hdr(w: number, h: number): WebGLRenderTarget {
    return new WebGLRenderTarget(Math.max(1, w), Math.max(1, h), { type: HalfFloatType, depthBuffer: false, minFilter: LinearFilter, magFilter: LinearFilter });
}
function build(w: number, h: number): Buffers {
    const hw = Math.ceil(w / 2), hh = Math.ceil(h / 2);
    const mainDepth = new DepthTexture(w, h, FloatType), underDepth = new DepthTexture(hw, hh, FloatType);
    // The picture at a half, an eighth and a thirty-second of its size, for bloom.
    const small = [1, 3, 5].map((k) => hdr(w >> k, h >> k));
    return {
        w, h, mainDepth, underDepth, small,
        main: new WebGLRenderTarget(w, h, { type: HalfFloatType, samples: 4, depthTexture: mainDepth }),
        under: new WebGLRenderTarget(hw, hh, { type: HalfFloatType, depthTexture: underDepth }),
        mirror: new WebGLRenderTarget(hw, hh, { type: HalfFloatType }),
        ao: new WebGLRenderTarget(hw, hh, { depthBuffer: false }), mist: hdr(hw, hh), comp: hdr(w, h), lens: hdr(w, h), ldr: new WebGLRenderTarget(w, h, { depthBuffer: false }),
    };
}
function release(b: Buffers): void {
    for (const t of [b.main, b.under, b.mirror, b.ao, b.mist, ...b.small, b.comp, b.lens, b.ldr]) t.dispose();
    b.mainDepth.dispose();
    b.underDepth.dispose();
}

let buffers: Buffers | undefined;
let sunAge = 99;
const lastSun = new Vector3();
const forward = new Vector3(), upv = new Vector3(), eye = new Vector3(), spot = new Vector3();

/** Draws one frame through `camera`. `scale` renders above or below the window's own resolution. */
let settled = false, turn = 0;
const wasAt = new Vector3(), wasTo = new Vector3(), nowTo = new Vector3();
export function drawFrame(camera: PerspectiveCamera, scale: number, water: Object3D | undefined): void {
    const w = Math.max(16, Math.round(window.innerWidth * scale)), h = Math.max(16, Math.round(window.innerHeight * scale));
    if (buffers === undefined || buffers.w !== w || buffers.h !== h) {
        if (buffers !== undefined) release(buffers);
        buffers = build(w, h);
    }
    const b = buffers;
    camera.aspect = w / h;
    const th = Math.tan((camera.fov * Math.PI) / 360);
    proj.value.set(th * camera.aspect, th, camera.near, camera.far);
    camWorld.value.copy(camera.matrixWorld);
    camera.getWorldPosition(eye);
    camPos.value.copy(eye);

    // Helper views reuse the shadows drawn for the last full view instead of each drawing their own.
    renderer.shadowMap.autoUpdate = !settled;
    // The view from the sun, for shafts of light in the mist. Refreshed when the sun or the leaves have moved a little.
    sunAge += 1;
    if (sunAge > 5 || lastSun.distanceTo(sky.uSunDir.value) > 0.004) {
        sunAge = 0;
        lastSun.copy(sky.uSunDir.value);
        sunCam.position.copy(lastSun).multiplyScalar(260).add(spot.set(8, 4, -14));
        sunCam.lookAt(8, 4, -14);
        renderer.setRenderTarget(sunTarget);
        renderer.render(scene, sunCam);
        sunVP.value.multiplyMatrices(sunCam.projectionMatrix, sunCam.matrixWorldInverse);
    }

    // The reflection is drawn every other frame and placed by its own matrices in between. A cut or a fast turn refreshes it at once.
    turn = 1 - turn;
    camera.getWorldDirection(nowTo);
    const jump = !settled || wasAt.distanceTo(eye) > 1.2 || wasTo.distanceTo(nowTo) > 0.09;
    wasAt.copy(eye);
    wasTo.copy(nowTo);
    if (water !== undefined) {
        water.visible = false;
        camera.getWorldDirection(forward);
        // Mirrored about y = 0.
        mirrorCam.fov = camera.fov;
        mirrorCam.aspect = camera.aspect;
        mirrorCam.near = camera.near;
        mirrorCam.far = camera.far;
        mirrorCam.position.set(eye.x, -eye.y, eye.z);
        upv.set(0, 1, 0).applyQuaternion(camera.quaternion);
        mirrorCam.up.set(-upv.x, upv.y, -upv.z);
        mirrorCam.lookAt(eye.x + forward.x, -eye.y - forward.y, eye.z + forward.z);
        if (turn === 0 || jump) {
            clip.uClipY.value = 0.02;
            renderer.setRenderTarget(b.mirror);
            renderer.render(scene, mirrorCam);
            clip.uClipY.value = -1000;
            waterViews.uMirrorVP.value.multiplyMatrices(mirrorCam.projectionMatrix, mirrorCam.matrixWorldInverse);
        }
        underCam.fov = camera.fov;
        underCam.aspect = camera.aspect;
        underCam.near = camera.near;
        underCam.far = camera.far;
        underCam.position.copy(eye);
        underCam.quaternion.copy(camera.quaternion);
        renderer.setRenderTarget(b.under);
        renderer.render(scene, underCam);
        water.visible = true;
        waterViews.tUnder.value = b.under.texture;
        waterViews.tUnderDepth.value = b.underDepth;
        waterViews.tMirror.value = b.mirror.texture;
    }
    waterViews.uScreen.value.set(w, h);

    // Drawn for every other picture only, shadows save a third of the time. But a broom then moves smoothly and its shadow beside it jumps at half the pace, and everybody who judged such
    // films called the people jerky. So this is allowed only while nobody is near (main.ts).
    renderer.shadowMap.autoUpdate = lens.steady || turn === 1 || jump;
    renderer.setRenderTarget(b.main);
    renderer.render(scene, camera);
    settled = true;

    depthRef.value = b.mainDepth;
    aoMat.uniforms.uTexel.value.set(1 / b.w, 1 / b.h);
    renderer.setRenderTarget(b.ao);
    quadAo.render(renderer);
    mistMat.uniforms.uTexel.value.set(1 / b.w, 1 / b.h);
    renderer.setRenderTarget(b.mist);
    quadMist.render(renderer);

    composeMat.uniforms.uHalf.value.set(1 / b.mist.width, 1 / b.mist.height);
    composeMat.uniforms.tScene.value = b.main.texture;
    composeMat.uniforms.tAo.value = b.ao.texture;
    composeMat.uniforms.tMist.value = b.mist.texture;
    renderer.setRenderTarget(b.comp);
    quadCompose.render(renderer);
    let picture = b.comp;
    if (lens.enabled && lens.aperture > 0.001) {
        lensMat.uniforms.tMap.value = b.comp.texture;
        lensMat.uniforms.uTexel.value.set(1080 / h / w, 1080 / h / h).multiplyScalar(h / 1080 * h / 1080);
        lensMat.uniforms.uFocus.value = lens.focus;
        lensMat.uniforms.uAperture.value = lens.aperture;
        renderer.setRenderTarget(b.lens);
        quadLens.render(renderer);
        picture = b.lens;
    }

    let from = picture;
    for (let i = 0; i < b.small.length; i++) {
        const step = i === 0 ? 1 : 2;
        downMat.uniforms.tMap.value = from.texture;
        downMat.uniforms.uTexel.value.set(step / from.width, step / from.height);
        downMat.uniforms.uFirst.value = i === 0 ? 1 : 0;
        renderer.setRenderTarget(b.small[i]);
        quadDown.render(renderer);
        from = b.small[i];
    }

    gradeMat.uniforms.tMap.value = picture.texture;
    gradeMat.uniforms.tBloom.value = b.small[0].texture;
    gradeMat.uniforms.tBloomB.value = b.small[1].texture;
    gradeMat.uniforms.tBloomC.value = b.small[2].texture;
    gradeMat.uniforms.uSizeB.value.set(b.small[1].width, b.small[1].height);
    gradeMat.uniforms.uSizeC.value.set(b.small[2].width, b.small[2].height);
    gradeMat.uniforms.uFade.value = lens.fade;
    gradeMat.uniforms.uClock.value = sky.uTime.value;
    gradeMat.uniforms.uSize.value.set(w, h);
    renderer.setRenderTarget(b.ldr);
    quadGrade.render(renderer);
    fxaaMat.uniforms.tMap.value = b.ldr.texture;
    fxaaMat.uniforms.uTexel.value.set(1 / w, 1 / h);
    renderer.setRenderTarget(null);
    quadFxaa.render(renderer);
}
