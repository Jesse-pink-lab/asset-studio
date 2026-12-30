// Materials for everything that grows on wood: leaves, bark, and the pictures that stand in for distant trees.
import { DoubleSide, Material, ShaderMaterial, Texture, Vector3, Vector4 } from "three";
import { assets } from "clay";
import { clip, maps, sky, tiled } from "./globals";
import light from "./glsl/light.glsl";
import leaves from "./glsl/foliage.glsl";
import head from "./glsl/surface.head.glsl";
import treeVert from "./glsl/tree.vert.glsl";
import leafFrag from "./glsl/tree.leaf.frag.glsl";
import barkFrag from "./glsl/tree.bark.frag.glsl";
import harvest from "./glsl/harvest.glsl";
import herbVert from "./glsl/herb.vert.glsl";
import herbFrag from "./glsl/herb.frag.glsl";
import farVert from "./glsl/tree.far.vert.glsl";
import farFrag from "./glsl/tree.far.frag.glsl";
import { kinds, SIDES, SUNK } from "../world/species";

export const sprayMaps = { photo: tiled(assets.texture("assets/textures/sprays.png")), facing: tiled(assets.texture("assets/textures/sprays_n.png")) };
export const barkMaps: Record<string, Texture[]> = {
    rough: [tiled(assets.texture("assets/textures/bark_rough.png")), tiled(assets.texture("assets/textures/bark_rough_c.png"))],
    smooth: [tiled(assets.texture("assets/textures/bark_smooth.png")), tiled(assets.texture("assets/textures/bark_smooth_c.png"))],
    scaly: [tiled(assets.texture("assets/textures/bark_scaly.png")), tiled(assets.texture("assets/textures/bark_scaly_c.png"))],
    birch: [tiled(assets.texture("assets/textures/bark_birch.png")), tiled(assets.texture("assets/textures/bark_birch_c.png"))],
};
/** The uniforms every lit surface shares. */
export const lit = {
    uTime: sky.uTime, uSunDir: sky.uSunDir, uSunColor: sky.uSunColor, uZenith: sky.uZenith, uHorizon: sky.uHorizon, uGround: sky.uGround, uGlow: sky.uGlow, uLamps: sky.uLamps, tNoise: sky.tNoise, uClipY: clip.uClipY,
};

export const leafMaterial: Material = new ShaderMaterial({
    name: "leaf", lights: true, side: DoubleSide, alphaToCoverage: true,
    uniforms: { ...lit, tPhoto: { value: sprayMaps.photo }, tFacing: { value: sprayMaps.facing }, uSway: { value: 1 } },
    vertexShader: "#define LEAF\n" + treeVert, fragmentShader: head + light + leaves + leafFrag,
});
function bark(maps: Texture[], moss: number, bump: number, cavity: number): Material {
    return new ShaderMaterial({
        name: "bark", lights: true,
        uniforms: { ...lit, tDetail: { value: maps[0] }, tPhoto: { value: maps[1] }, uSway: { value: 1 }, uMoss: { value: moss }, uBump: { value: bump }, uCav: { value: cavity } },
        vertexShader: treeVert, fragmentShader: head + light + leaves + barkFrag,
    });
}
export const barkMaterials: Record<string, Material> = { rough: bark(barkMaps["rough"], 1, 1.25, 1), smooth: bark(barkMaps["smooth"], 0.7, 0.28, 0.3), scaly: bark(barkMaps["scaly"], 0.55, 1.1, 0.9), birch: bark(barkMaps["birch"], 0.45, 0.6, 0.4) };
/** The camera, for plants that thin out with distance; shadow passes have a camera of their own. */
export const viewer = { uEye: { value: new Vector3() } };
/** What the mowers have cut: the field's frame, its edge with width, line and reach of a swath, and for each mower lane, place before and after this stroke
 * and where the blade is. Written by life/harvest.ts. */
export const swaths = { uField: { value: new Vector4(0, 0, 1, 0) }, uEdge: { value: new Vector4(-1e5, 1.6, 0.3, 1.3) }, uMow: { value: [new Vector4(0, 1e5, 1e5, -9), new Vector4(1, 1e5, 1e5, -9)] } };
/** Low plants. `fade` is how far off, in metres, the last of them are drawn; with `lawn` they keep off paths, fields and banks. */
export function herbs(sway: number, fade: number, lawn: boolean, mown = false): Material {
    return new ShaderMaterial({
        name: "herb", lights: true, side: DoubleSide, alphaToCoverage: true,
        uniforms: { ...lit, ...viewer, ...swaths, tHeight: { value: maps.height }, tPhoto: { value: sprayMaps.photo }, tFacing: { value: sprayMaps.facing }, uSway: { value: sway }, uFade: { value: fade }, tGround: { value: maps.ground }, uLawn: { value: lawn ? 0.5 : -1 } },
        vertexShader: (mown ? "#define MOWN\n" + harvest : "") + herbVert, fragmentShader: (mown ? "#define MOWN\n" : "") + head + light + leaves + herbFrag,
    });
}

/** Where the camera stood when the near trees were last chosen. Pictures stand in for every tree further off than `uReach`, measured the same way. */
export const farView = { uFrom: { value: new Vector3(0, -1e5, 0) }, uZoom: { value: 1 }, uReach: { value: 150 } };
/** Distant trees: one flat picture each, turned to the camera, lit by the way every part of the real crown faces. */
export const farMaterial: Material = new ShaderMaterial({
    name: "faraway", lights: true, side: DoubleSide, alphaToCoverage: true,
    uniforms: {
        ...lit, ...farView, tFar: { value: tiled(assets.texture("assets/textures/faraway.png")) }, tFarN: { value: tiled(assets.texture("assets/textures/faraway_n.png")) },
        uKinds: { value: kinds.map((k): Vector4 => new Vector4(k.wide, k.tall, k.reach, 0)) },
    },
    vertexShader: `#define KINDS ${kinds.length}\n#define SIDES ${SIDES}.0\n#define SUNK ${SUNK}\n` + farVert, fragmentShader: head + light + leaves + farFrag,
});
