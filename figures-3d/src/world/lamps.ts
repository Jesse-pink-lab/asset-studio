// Lanterns, the forge and the inn door: real point lights after dark, and pools of light in the mist.
import { Color, PointLight, Vector3 } from "three";
import { scene } from "clay";
import { sky } from "../render/globals";
import { lamps } from "../render/pipeline";
import { mark } from "./town";
import { siteHeight } from "./height";
import { site } from "./layout";

type Lamp = { light: PointLight; power: number; seed: number; always: number; slot: number; color: Color };
const list: Lamp[] = [];
function add(at: Vector3, color: number, power: number, reach: number, always: number, slot: number): void {
    const light = new PointLight(color, 0, reach);
    light.position.copy(at);
    scene.add(light);
    const c = new Color(color);
    list.push({ light, power, seed: list.length * 7.3, always, slot, color: c });
    if (slot >= 0) lamps.uLampPos.value[slot].copy(at);
}
const warm = 0xff9a4a;
const smithy = site("smithy");
/** A place in the smithy's own frame. */
function forgeSpot(x: number, y: number, z: number): Vector3 { return new Vector3(smithy.x + x * Math.cos(smithy.ry) + z * Math.sin(smithy.ry), siteHeight("smithy") + y, smithy.z - x * Math.sin(smithy.ry) + z * Math.cos(smithy.ry)); }
add(forgeSpot(-2.05, 1.22, 0.2), 0xff8242, 27, 11, 0.55, 0);
add(mark("bridge.lamp_west").at, warm, 26, 17, 0, 1);
add(mark("bridge.lamp_east").at, warm, 26, 17, 0, 2);
add(mark("inn.lamp_0").at, warm, 26, 16, 0, 3);
add(mark("mill.lamp_yard").at, warm, 20, 14, 0, 4);
add(mark("mill.lamp_gears").at, warm, 17, 9, 0.4, 5);
add(mark("chapel.lamp_porch").at, warm, 17, 12, 0, 6);
add(mark("smithy.lamp_0").at, warm, 16, 12, 0, 7);
add(mark("houseB.lamp_0").at, warm, 16, 12, 0, -1);
add(mark("barn.lamp_0").at, warm, 16, 13, 0, -1);

/** Extra glow at the hearth when the bellows blow, 0..1. */
export const forge = { heat: 0 };

// The iron on the anvil lights the smith from below. By day the lamp of house B is out, so its light does this work until dusk.
const spare = list.length - 2, porch = list[spare].light.position.clone();
const bar = forgeSpot(-1.2, 1.16, 1.2);
const ember = new Color(0xff9250), lamplight = new Color(warm);

export function burnLamps(time: number): void {
    const on = sky.uLamps.value;
    for (let i = 0; i < list.length; i++) {
        const l = list[i];
        const flick = 1 + 0.07 * Math.sin(time * 9.1 + l.seed) * Math.sin(time * 5.7 + l.seed * 2) + 0.04 * Math.sin(time * 17 + l.seed);
        const level = Math.max(on, l.always) * flick * (i === 0 ? 1 + forge.heat * 0.9 : 1);
        l.light.intensity = l.power * level;
        if (i === spare) {
            const day = on < 0.1;
            l.light.position.copy(day ? bar : porch);
            l.light.color.copy(day ? ember : lamplight);
            l.light.distance = day ? 3 : 12;
            l.light.intensity = day ? 0.75 * (1 - on * 10) * flick * (1 + 0.5 * forge.heat) : l.power * flick * ((on - 0.1) / 0.9);
        }
        if (l.slot >= 0) lamps.uLampCol.value[l.slot].copy(l.color).multiplyScalar(0.5 * flick * (i === 0 ? 0.7 : 1));
    }
}
