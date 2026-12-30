// clay run dev/cuts.ts --size 1920x1080 --frames 1900 : how long the first picture after each cut takes, the first time round and the second. Needs a real window.
import "../main";
import { film, shots } from "../src/camera";
let n = 0, last = 0, worst = 0;
const rows: number[][] = [[], []];
export function update(): void {
    const t = performance.now(), k = n - 90;
    if (k >= 0) {
        const at = Math.floor(k / 36), into = k % 36;
        if (into > 0 && into < 8) worst = Math.max(worst, t - last);
        if (into === 8 && at < shots.length * 2) { rows[Math.floor(at / shots.length)].push(worst); worst = 0; }
        if (into === 0 && at < shots.length * 2) film(at % shots.length);
        if (at === shots.length * 2 && into === 0) for (let i = 0; i < shots.length; i++) console.log(shots[i].id.padEnd(10) + rows[0][i].toFixed(0).padStart(6) + " ms the first time" + rows[1][i].toFixed(0).padStart(6) + " ms the second");
    }
    last = t;
    n++;
}
