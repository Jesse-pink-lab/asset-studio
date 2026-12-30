// Uniforms every custom material shares, and the lights that go with them.
import { Color, RepeatWrapping, Texture, Vector3, LinearMipmapLinearFilter } from "three";
import { assets } from "clay";

export function tiled(t: Texture): Texture {
    t.wrapS = RepeatWrapping;
    t.wrapT = RepeatWrapping;
    t.minFilter = LinearMipmapLinearFilter;
    t.anisotropy = 8;
    return t;
}

export const maps = {
    noise: tiled(assets.texture("assets/textures/noise4.png")),
    wood: tiled(assets.texture("assets/textures/wood.png")),
    plaster: tiled(assets.texture("assets/textures/plaster.png")),
    stone: tiled(assets.texture("assets/textures/stone.png")),
    thatch: tiled(assets.texture("assets/textures/thatch.png")),
    rock: tiled(assets.texture("assets/textures/rock.png")),
    pebble: tiled(assets.texture("assets/textures/pebble.png")),
    turf: tiled(assets.texture("assets/textures/turf.png")),
    cloth: tiled(assets.texture("assets/textures/cloth.png")),
    water: tiled(assets.texture("assets/textures/water.png")),
    clouds: tiled(assets.texture("assets/textures/clouds.png")),
    woodColor: tiled(assets.texture("assets/textures/wood_c.png")),
    plasterColor: tiled(assets.texture("assets/textures/plaster_c.png")),
    stoneColor: tiled(assets.texture("assets/textures/stone_c.png")),
    sack: tiled(assets.texture("assets/textures/sack.png")),
    sackColor: tiled(assets.texture("assets/textures/sack_c.png")),
    twigs: tiled(assets.texture("assets/textures/twigs.png")),
    puff: assets.texture("assets/textures/puff.png"),
    height: assets.texture("assets/textures/height.png"),
    ground: assets.texture("assets/textures/ground.png"),
};

export const sky = {
    uTime: { value: 0 },
    uSunDir: { value: new Vector3(-0.6, 0.3, -0.6).normalize() },
    uSunColor: { value: new Color(4, 3.2, 2.2) },
    uZenith: { value: new Color(0.6, 0.9, 1.6) },
    uHorizon: { value: new Color(1.4, 1.3, 1.2) },
    uGround: { value: new Color(0.3, 0.26, 0.18) },
    uGlow: { value: new Color(1.2, 0.7, 0.3) },
    uLamps: { value: 0 },
    tNoise: { value: maps.noise },
};

export const heavens = {
    tClouds: { value: maps.clouds },
    uCloudLit: { value: new Color(4, 3.4, 3) },
    uCloudDark: { value: new Color(1, 1.1, 1.3) },
    uCover: { value: 0.5 },
    uStars: { value: 0 },
    uMoonDir: { value: new Vector3(0.4, 0.5, -0.7).normalize() },
    uDisc: { value: 1 },
};

/** Set above the water while the mirror is drawn, so nothing below it shows. */
export const clip = { uClipY: { value: -1000 } };
