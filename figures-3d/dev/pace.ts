// clay run dev/pace.ts --size 1920x1080 --frames 2400 : real pictures a second in a real window, over the first shots of the tour, printed every 300 pictures.
import { time } from "clay";
import "../main";
let n = 0, from = 0, worst = 0, last = 0;
export function update(): void {
    const t = performance.now();
    n++;
    if (n > 300) worst = Math.max(worst, t - last);
    last = t;
    if (n === 300) from = t;
    if (n > 300 && n % 300 === 0) {
        console.log(`${(300000 / (t - from)).toFixed(1)} pictures a second, slowest ${worst.toFixed(1)} ms, at ${time.elapsed.toFixed(0)} s`);
        from = t;
        worst = 0;
    }
}
