// The light of every hour. Keyframes are blended, so any time of day can be shown.
import { Color, DirectionalLight, HemisphereLight, Vector3 } from "three";
import { scene } from "clay";
import { clamp } from "./world/noise";
import { heavens, sky } from "./render/globals";

export const mood = {
    uMist: { value: 0.02 }, uMistTop: { value: 4 }, uDust: { value: 0.0012 }, uMistSun: { value: new Color() }, uMistSky: { value: new Color() },
    uHaze: { value: 0.0012 }, uExposure: { value: 1 }, uShadowTint: { value: new Color(1, 1, 1) }, uLightTint: { value: new Color(1, 1, 1) },
    uSat: { value: 1.1 }, uContrast: { value: 1.1 }, uFade: { value: 1 },
};

type Key = {
    t: number; sun: number[]; zenith: number[]; horizon: number[]; ground: number[]; glow: number[]; cloudLit: number[]; cloudDark: number[];
    mistSun: number[]; mistSky: number[]; shadowTint: number[]; lightTint: number[];
    /** mist, mist height, dust, haze, exposure, lamps, stars, saturation, contrast, cloud cover */
    k: number[];
};

const night: Key = {
    t: 0, sun: [0.3, 0.44, 0.78], zenith: [0.05, 0.085, 0.2], horizon: [0.08, 0.12, 0.23], ground: [0.02, 0.026, 0.04], glow: [0.02, 0.035, 0.07],
    cloudLit: [0.12, 0.17, 0.28], cloudDark: [0.03, 0.045, 0.08], mistSun: [0.05, 0.075, 0.14], mistSky: [0.012, 0.018, 0.035],
    shadowTint: [0.9, 0.98, 1.12], lightTint: [1.04, 1, 0.95], k: [0.0085, 3.0, 0.0005, 0.001, 2.1, 1, 1, 1.12, 1.2, 0.6],
};
const keys: Key[] = [
    night,
    { ...night, t: 4.7 },
    {
        t: 5.55, sun: [0.5, 0.3, 0.26], zenith: [0.2, 0.31, 0.62], horizon: [0.85, 0.56, 0.5], ground: [0.09, 0.08, 0.08], glow: [1.3, 0.55, 0.26],
        cloudLit: [1.6, 0.8, 0.62], cloudDark: [0.3, 0.3, 0.45], mistSun: [0.42, 0.22, 0.16], mistSky: [0.09, 0.09, 0.12],
        shadowTint: [0.94, 0.98, 1.08], lightTint: [1.05, 0.99, 0.94], k: [0.0105, 2.4, 0.0006, 0.001, 1.55, 0.75, 0.12, 1.2, 1.2, 0.5],
    },
    {
        t: 6.45, sun: [5.4, 2.95, 1.35], zenith: [0.46, 0.84, 1.75], horizon: [1.75, 1.2, 0.86], ground: [0.34, 0.27, 0.19], glow: [2.5, 1.18, 0.46],
        cloudLit: [4.6, 2.7, 1.75], cloudDark: [0.85, 0.8, 0.98], mistSun: [0.92, 0.55, 0.29], mistSky: [0.17, 0.17, 0.2],
        shadowTint: [0.96, 0.99, 1.06], lightTint: [1.05, 1, 0.94], k: [0.0082, 2.5, 0.0006, 0.0009, 0.98, 0.25, 0, 1.2, 1.22, 0.5],
    },
    {
        t: 7.6, sun: [6.6, 4.5, 2.7], zenith: [0.6, 1.18, 2.5], horizon: [1.9, 1.62, 1.35], ground: [0.5, 0.42, 0.3], glow: [1.9, 1.15, 0.58],
        cloudLit: [4.8, 3.9, 3.1], cloudDark: [1.15, 1.2, 1.42], mistSun: [0.68, 0.47, 0.29], mistSky: [0.2, 0.22, 0.26],
        shadowTint: [0.97, 0.99, 1.05], lightTint: [1.04, 1, 0.95], k: [0.0045, 2.6, 0.0005, 0.0008, 0.88, 0, 0, 1.2, 1.24, 0.5],
    },
    {
        t: 10, sun: [6.9, 6, 4.9], zenith: [0.66, 1.42, 3.2], horizon: [1.85, 1.95, 2], ground: [0.6, 0.55, 0.42], glow: [0.7, 0.55, 0.36],
        cloudLit: [5, 4.7, 4.3], cloudDark: [1.5, 1.62, 1.85], mistSun: [0.36, 0.32, 0.26], mistSky: [0.2, 0.24, 0.3],
        shadowTint: [0.98, 1, 1.04], lightTint: [1.02, 1, 0.97], k: [0.0012, 3.4, 0.0003, 0.0006, 0.8, 0, 0, 1.2, 1.26, 0.52],
    },
    {
        t: 14.5, sun: [7, 6.25, 5.2], zenith: [0.64, 1.42, 3.3], horizon: [1.85, 2, 2.1], ground: [0.62, 0.57, 0.44], glow: [0.6, 0.5, 0.36],
        cloudLit: [5, 4.8, 4.5], cloudDark: [1.5, 1.65, 1.9], mistSun: [0.34, 0.31, 0.26], mistSky: [0.2, 0.25, 0.31],
        shadowTint: [0.98, 1, 1.04], lightTint: [1.02, 1, 0.97], k: [0.0005, 3.4, 0.0002, 0.00055, 0.78, 0, 0, 1.2, 1.26, 0.5],
    },
    {
        t: 17.7, sun: [6.9, 4.9, 2.95], zenith: [0.6, 1.2, 2.6], horizon: [1.85, 1.62, 1.38], ground: [0.52, 0.43, 0.3], glow: [1.35, 0.86, 0.45],
        cloudLit: [5, 3.9, 2.9], cloudDark: [1.2, 1.22, 1.45], mistSun: [0.5, 0.36, 0.22], mistSky: [0.17, 0.18, 0.21],
        shadowTint: [0.97, 0.99, 1.05], lightTint: [1.04, 1, 0.94], k: [0.0012, 3.6, 0.0005, 0.0007, 0.88, 0, 0, 1.2, 1.24, 0.49],
    },
    {
        t: 19.3, sun: [6.1, 3.05, 1.28], zenith: [0.42, 0.74, 1.62], horizon: [1.75, 1.1, 0.76], ground: [0.36, 0.27, 0.18], glow: [2.2, 0.98, 0.38],
        cloudLit: [5, 2.5, 1.45], cloudDark: [0.8, 0.72, 0.92], mistSun: [0.72, 0.4, 0.2], mistSky: [0.12, 0.12, 0.15],
        shadowTint: [0.96, 0.98, 1.06], lightTint: [1.05, 1, 0.93], k: [0.0032, 3.6, 0.0007, 0.0009, 1.04, 0.4, 0, 1.22, 1.22, 0.48],
    },
    {
        t: 20.35, sun: [0.9, 0.36, 0.2], zenith: [0.2, 0.3, 0.68], horizon: [0.92, 0.52, 0.45], ground: [0.1, 0.09, 0.1], glow: [1.5, 0.52, 0.24],
        cloudLit: [1.9, 0.8, 0.6], cloudDark: [0.3, 0.29, 0.46], mistSun: [0.3, 0.14, 0.1], mistSky: [0.06, 0.065, 0.1],
        shadowTint: [0.94, 0.98, 1.09], lightTint: [1.05, 1, 0.94], k: [0.006, 3.3, 0.0007, 0.001, 1.55, 1, 0.2, 1.2, 1.2, 0.5],
    },
    {
        t: 21.1, sun: [0.06, 0.07, 0.12], zenith: [0.1, 0.16, 0.38], horizon: [0.3, 0.26, 0.36], ground: [0.04, 0.045, 0.06], glow: [0.32, 0.14, 0.12],
        cloudLit: [0.4, 0.26, 0.3], cloudDark: [0.09, 0.1, 0.17], mistSun: [0.03, 0.03, 0.05], mistSky: [0.028, 0.034, 0.058],
        shadowTint: [0.92, 0.98, 1.1], lightTint: [1.05, 1, 0.95], k: [0.008, 3.2, 0.0006, 0.001, 1.85, 1, 0.7, 1.18, 1.2, 0.54],
    },
    { ...night, t: 22 },
    { ...night, t: 24 },
];

const RISE = 5.6, SET = 20.4;
const east = new Vector3(-0.783, 0, -0.622), south = new Vector3(0.622, 0, -0.783);
const TOP = (50 * Math.PI) / 180;
const moonDir = new Vector3(-0.5, 0.52, -0.69).normalize();

export const sun = new DirectionalLight(0xffffff, 1);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.camera.far = 170;
sun.shadow.cascades = { count: 3, splitMode: "practical", practicalLambda: 0.72, lightMargin: 90, fade: true, fadeStart: 0.82 };
sun.shadow.normalBias = 0.035;
sun.shadow.bias = -0.00012;
sun.shadow.radius = 2.2;
scene.add(sun);
/** Lights only the characters, whose skinned material does not read the sky uniforms. */
/** Sky light for people and animals; a touch strong, so faces read in the shade. */
export const fill = new HemisphereLight(0xffffff, 0xffffff, 1.4);
scene.add(fill);

export const clock = { hour: 6.9, speed: 0 };

function mix3(out: Color, a: number[], b: number[], f: number): void {
    out.setRGB(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f);
}

export function setHour(hour: number): void {
    const t = ((hour % 24) + 24) % 24;
    clock.hour = t;
    let i = 0;
    while (i < keys.length - 2 && keys[i + 1].t <= t) i++;
    const a = keys[i], b = keys[i + 1];
    const u = clamp((t - a.t) / Math.max(b.t - a.t, 1e-4), 0, 1), f = u * u * (3 - 2 * u);
    mix3(sky.uSunColor.value, a.sun, b.sun, f);
    mix3(sky.uZenith.value, a.zenith, b.zenith, f);
    mix3(sky.uHorizon.value, a.horizon, b.horizon, f);
    mix3(sky.uGround.value, a.ground, b.ground, f);
    mix3(sky.uGlow.value, a.glow, b.glow, f);
    mix3(heavens.uCloudLit.value, a.cloudLit, b.cloudLit, f);
    mix3(heavens.uCloudDark.value, a.cloudDark, b.cloudDark, f);
    mix3(mood.uMistSun.value, a.mistSun, b.mistSun, f);
    mix3(mood.uMistSky.value, a.mistSky, b.mistSky, f);
    mix3(mood.uShadowTint.value, a.shadowTint, b.shadowTint, f);
    mix3(mood.uLightTint.value, a.lightTint, b.lightTint, f);
    const k = (n: number): number => a.k[n] + (b.k[n] - a.k[n]) * f;
    mood.uMist.value = k(0);
    mood.uMistTop.value = k(1);
    mood.uDust.value = k(2);
    mood.uHaze.value = k(3);
    // A little more light by day than the keys were first set for.
    const lift = Math.min(1, Math.max(0, (t - 7) / 1.5)) * Math.min(1, Math.max(0, (20 - t) / 1.5));
    mood.uExposure.value = k(4) * (1.04 + 0.15 * lift);
    sky.uLamps.value = k(5);
    heavens.uStars.value = k(6);
    mood.uSat.value = k(7);
    mood.uContrast.value = k(8);
    heavens.uCover.value = k(9);

    const day = t > 4.6 && t < 21.35;
    const dir = sky.uSunDir.value;
    if (day) {
        const th = (Math.PI * (t - RISE)) / (SET - RISE);
        const s = Math.sin(th);
        dir.copy(east).multiplyScalar(Math.cos(th)).addScaledVector(south, s * Math.cos(TOP));
        dir.y = s * Math.sin(TOP);
        // Hold the light just above the horizon through the twilight.
        dir.y = Math.max(dir.y, 0.035);
        dir.normalize();
    } else {
        dir.copy(moonDir);
    }
    heavens.uMoonDir.value.copy(moonDir);
    heavens.uDisc.value = day && t > RISE && t < SET ? 1 : 0;
    sun.position.copy(dir).multiplyScalar(180);
    const c = sky.uSunColor.value;
    const m = Math.max(c.r, c.g, c.b, 1e-4);
    sun.color.setRGB(c.r / m, c.g / m, c.b / m);
    sun.intensity = m;
    // Average the sky terms for the plain hemisphere light.
    const z = sky.uZenith.value, h = sky.uHorizon.value, g = sky.uGround.value, w = sky.uGlow.value;
    fill.color.setRGB(z.r * 0.62 + h.r * 0.38 + w.r * 0.2, z.g * 0.62 + h.g * 0.38 + w.g * 0.2, z.b * 0.62 + h.b * 0.38 + w.b * 0.2);
    fill.groundColor.setRGB(g.r * 0.75 + h.r * 0.22, g.g * 0.75 + h.g * 0.22, g.b * 0.75 + h.b * 0.22);
}
setHour(clock.hour);
