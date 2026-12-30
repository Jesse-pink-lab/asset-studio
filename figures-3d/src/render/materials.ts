// Material factories. Every model names its meshes after one of these looks.
import { AdditiveBlending, DoubleSide, FrontSide, Material, Mesh, Object3D, ShaderMaterial, Texture, Vector2, Vector4 } from "three";
import { assets } from "clay";
import { CASTLE, fields } from "../world/layout";
import { clip, maps, sky, tiled } from "./globals";
import light from "./glsl/light.glsl";
import head from "./glsl/surface.head.glsl";
import surfaceVert from "./glsl/surface.vert.glsl";
import surfaceFrag from "./glsl/surface.frag.glsl";
import eyeFrag from "./glsl/eye.frag.glsl";
import { swaths } from "./foliage";
import harvest from "./glsl/harvest.glsl";
import terrainVert from "./glsl/terrain.vert.glsl";
import terrainFrag from "./glsl/terrain.frag.glsl";

export type Look = { rough?: number; bump?: number; moss?: number; wet?: number; thin?: number; wind?: number; twoSided?: boolean; glow?: number };

/** Scanned surfaces of the buildings, packed by art/buildings.py. */
const wall = tiled(assets.texture("assets/textures/rubble.png")), wallColor = tiled(assets.texture("assets/textures/rubble_c.png"));
const oak = tiled(assets.texture("assets/textures/oak.png")), oakColor = tiled(assets.texture("assets/textures/oak_c.png"));
const lime = tiled(assets.texture("assets/textures/lime.png")), clay = tiled(assets.texture("assets/textures/daub.png")), clayColor = tiled(assets.texture("assets/textures/daub_c.png"));
const strawColor = tiled(assets.texture("assets/textures/thatch_c.png"));

/** `layer` is a second surface some looks show in places: clay under limewash, plain rock beside rubble. */
function surface(define: string, map: Texture, look: Look, photo?: Texture, layer?: Texture, layerPhoto?: Texture): Material {
    const cloth = look.wind !== undefined;
    const pre = (define === "" ? "" : "#define " + define + "\n") + (cloth ? "#define WIND\n" : "") + (look.twoSided === true ? "#define TWO_SIDED\n" : "") + (photo !== undefined ? "#define PHOTO\n" : "");
    return new ShaderMaterial({
        name: define,
        lights: true,
        side: look.twoSided === true ? DoubleSide : FrontSide,
        uniforms: {
            uTime: sky.uTime, uSunDir: sky.uSunDir, uSunColor: sky.uSunColor, uZenith: sky.uZenith, uHorizon: sky.uHorizon, uGround: sky.uGround,
            uGlow: sky.uGlow, uLamps: sky.uLamps, tNoise: sky.tNoise, uClipY: clip.uClipY, tDetail: { value: map }, tPhoto: { value: photo ?? map },
            tLayer: { value: layer ?? map }, tLayerPhoto: { value: layerPhoto ?? map },
            uMoss: { value: look.moss ?? 0 }, uWet: { value: look.wet ?? 0 }, uThin: { value: look.thin ?? 0 }, uBump: { value: look.bump ?? 0.6 },
            uRough: { value: look.rough ?? 0.85 }, uWind: { value: look.wind ?? 0 }, uGlowPower: { value: look.glow ?? 6 },
        },
        vertexShader: pre + surfaceVert,
        fragmentShader: pre + head + light + surfaceFrag,
    });
}

export const looks: Record<string, Material> = {
    timber: surface("WOOD", maps.wood, {}, maps.woodColor),
    board: surface("WOOD", maps.wood, {}, maps.woodColor),
    plaster: surface("PLASTER", maps.plaster, {}, maps.plasterColor),
    stone: surface("STONE", maps.stone, { moss: 0.55, wet: 0 }, maps.stoneColor),
    wetstone: surface("STONE", maps.stone, { moss: 1, wet: 1 }, maps.stoneColor),
    sack: surface("CLOTH", maps.sack, { thin: 0.1, twoSided: true }, maps.sackColor),
    thatch: surface("THATCH", maps.thatch, { moss: 0.55, twoSided: true }, strawColor),
    oak: surface("OAK", oak, {}, oakColor),
    rubble: surface("RUBBLE", wall, { moss: 0.7, wet: 1 }, wallColor, maps.stone, maps.stoneColor),
    daub: surface("DAUB", lime, {}, clayColor, clay),
    shingle: surface("WOOD", maps.wood, {}, maps.woodColor),
    slate: surface("STONE", maps.stone, { moss: 0.8 }, maps.stoneColor),
    cloth: surface("CLOTH", maps.cloth, { thin: 0.75, twoSided: true }),
    awning: surface("CLOTH", maps.cloth, { thin: 0.85, twoSided: true, wind: 0.045 }),
    flag: surface("CLOTH", maps.cloth, { thin: 0.85, twoSided: true, wind: 0.22 }),
    metal: surface("METAL", maps.stone, {}),
    pool: surface("POOL", maps.noise, {}),
    glass: surface("GLASS", maps.noise, {}),
    glow: surface("GLOW", maps.noise, { glow: 9 }),
    clay: surface("", maps.stone, { rough: 0.7, bump: 0.35 }),
    lamp: surface("LAMP", maps.noise, { glow: 14 }),
    cabbage: surface("", maps.turf, { rough: 0.7, bump: 0.4, twoSided: true, thin: 0 }),
    leafy: surface("", maps.turf, { rough: 0.8, bump: 0.5, twoSided: true }),
};

/** Scanned ground (art/twigs.py ground) and the maps that say what lies where (textures/lanes.png.ts, textures/floor.png.ts). */
const ground = {
    tEarth: { value: tiled(assets.texture("assets/textures/earth.png")) }, tSward: { value: tiled(assets.texture("assets/textures/sward.png")) }, tMud: { value: tiled(assets.texture("assets/textures/mud.png")) },
    tGravel: { value: tiled(assets.texture("assets/textures/gravel.png")) },
    tLitter: { value: tiled(assets.texture("assets/textures/litter.png")) },
    tLanes: { value: assets.texture("assets/textures/lanes.png") }, tFloor: { value: assets.texture("assets/textures/floor.png") },
};
export const terrainMaterial = new ShaderMaterial({
    name: "terrain",
    lights: true,
    uniforms: {
        uTime: sky.uTime, uSunDir: sky.uSunDir, uSunColor: sky.uSunColor, uZenith: sky.uZenith, uHorizon: sky.uHorizon, uGround: sky.uGround,
        uGlow: sky.uGlow, uLamps: sky.uLamps, tNoise: sky.tNoise, uClipY: clip.uClipY,
        ...ground, uKeep: { value: new Vector2(CASTLE.x, CASTLE.z) }, tTurf: { value: maps.turf }, tPebble: { value: maps.pebble }, tRock: { value: maps.rock },
        tGround: { value: maps.ground }, tRipple: { value: maps.water }, ...swaths,
        uPlough: { value: fields.filter((f) => f.kind === "plough").map((f) => new Vector4(f.x, f.z, f.ry, Math.hypot(f.w, f.d) * 0.5)) },
    },
    vertexShader: terrainVert,
    fragmentShader: head + light + harvest + terrainFrag,
});

/** The wet film over eyes that turn (src/life/shine.ts). */
export const filmMaterial = new ShaderMaterial({
    name: "film",
    lights: true,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    uniforms: { uTime: sky.uTime, uSunDir: sky.uSunDir, uSunColor: sky.uSunColor, uZenith: sky.uZenith, uHorizon: sky.uHorizon, uGround: sky.uGround, uGlow: sky.uGlow, uLamps: sky.uLamps, tNoise: sky.tNoise, uClipY: clip.uClipY },
    vertexShader: surfaceVert,
    fragmentShader: head + light + eyeFrag,
});

/** Layers other than 0 pick what each helper view draws. */
export const LAYER_UNDER = 1, LAYER_MIRROR = 2, LAYER_SUN = 3;

export type Role = { under?: boolean; mirror?: boolean; sun?: boolean; cast?: boolean; receive?: boolean };

/** Looks too small or too bright to throw a shadow worth drawing. */
const still = new Set(["pool", "glass", "glow", "lamp", "clay", "cabbage", "leafy"]);
/** Gives a loaded model its materials by mesh name ("timber_12" uses "timber"), and its shadow and layer roles. */
export function dress(root: Object3D, role: Role): Object3D {
    root.traverse((o: Object3D): void => {
        if (!(o instanceof Mesh)) return;
        const key = o.name.split("_")[0];
        const look = looks[key];
        if (look !== undefined) o.material = look;
        assign(o, still.has(key) ? { ...role, cast: false, sun: false } : role);
    });
    return root;
}

export function assign(o: Object3D, role: Role): void {
    o.castShadow = role.cast ?? true;
    o.receiveShadow = role.receive ?? true;
    if (role.under === true) o.layers.enable(LAYER_UNDER);
    if (role.mirror ?? true) o.layers.enable(LAYER_MIRROR);
    if (role.sun ?? true) o.layers.enable(LAYER_SUN);
}
