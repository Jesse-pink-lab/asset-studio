import { noise2 } from "../../src/world/noise";
import { hex } from "../lib/kit";
import { fowl } from "../lib/fowl";
export default function bake() {
    const white = hex(0xe9e4d8), grey = hex(0xb9b2a4);
    return fowl({ name: "goose", size: 0.78, neck: 0.46, neckR: 0.05, tail: 0.08, comb: false, bill: "flat", legs: true, paint: (x, y, z, p) => {
        const n = 0.9 + 0.16 * noise2(x * 18, z * 18 + y * 14), c = p === "wing" && z < 0 ? grey : white;
        return { r: c.r * n, g: c.g * n, b: c.b * n };
    } });
}
