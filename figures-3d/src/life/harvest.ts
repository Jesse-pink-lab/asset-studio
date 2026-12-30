// The harvest: two mowers go down the standing corn, a swath each, the second a few steps behind the first and one swath further in. What their blades
// have passed falls to their left (render/glsl/herb.vert.glsl); at the end of a swath they shoulder the scythe, walk back and begin the next.
import { swaths } from "../render/foliage";
import { fields } from "../world/layout";
import { Actor } from "./actor";
import { folkKind, moveOf, roles } from "./folk";
import { tool } from "./gear";

const f = fields[0], c = Math.cos(f.ry), s = Math.sin(f.ry), EDGE = -f.w / 2, WIDE = 1.6, LINE = 0.3, TOP = f.d / 2 + 0.3, END = -f.d / 2 + 0.7, LANES = Math.floor((f.w - 1) / WIDE);
swaths.uField.value.set(f.x, f.z, c, s);
swaths.uEdge.value.set(EDGE, WIDE, LINE, 1.36);
const at = (u: number, v: number): [number, number] => [f.x + u * c + v * s, f.z - u * s + v * c];
type Mower = { who: Actor; lane: number; v: number; before: number; angle: number; home: number; first: number };
function mower(kind: string, first: number, v: number): Mower {
    const who = folkKind(kind, { from: 6.5, to: 19.8 });
    who.equip("scythe", tool("scythe"));
    who.equip("shoulder", tool("scythe"));
    who.play("scythe", 0, first * 0.7);
    return { who, lane: first, v, before: v, angle: -2, home: 0, first };
}
const mowers = [mower("farmer", 0, 2.6), mower("farmer2", 1, 7.4)];
roles.mower = mowers[0].who;
/** Down the field, towards smaller v, the corn on their right. */
const HEAD = f.ry + Math.PI;
export function liveHarvest(dt: number): void {
    mowers.forEach((m, i) => {
        const a = m.who, cut = moveOf(a.kind, "scythe"), line = EDGE + m.lane * WIDE + LINE;
        if (a.hidden) return;
        if (m.home === 0) {
            const t = a.clock(), n = cut.track.length;
            m.v -= cut.speed * dt;
            const [x, z] = at(line, m.v);
            a.stand(x, z, HEAD);
            if (n > 1 && a.current === "scythe") {
                const q = ((t / cut.secs) % 1) * n, k = Math.floor(q) % n, angle = cut.track[k] + (cut.track[(k + 1) % n] - cut.track[k]) * (q - Math.floor(q));
                // Only the way from right to left cuts; when the blade swings back the bite is done.
                if (angle > m.angle + 1e-4) swaths.uMow.value[i].set(m.lane, m.before, m.v, angle);
                else {
                    m.before = m.v;
                    swaths.uMow.value[i].set(m.lane, m.before, m.v, -9);
                }
                m.angle = angle;
            }
            if (m.v < END) {
                m.home = 1;
                m.lane += 2;
                // When the field is done the corn stands again: another year.
                if (m.lane >= LANES) m.lane = m.first;
                swaths.uMow.value[i].set(m.lane, TOP + 2, TOP + 2, -9);
                a.play("shoulder", 0.6);
                a.speed = moveOf(a.kind, "shoulder").speed;
            }
            return;
        }
        // Back along the stubble and round to the top of the next swath.
        const way: [number, number][] = [[EDGE + (m.lane - 2) * WIDE - 1.0, END - 0.4], [EDGE + (m.lane - 2) * WIDE - 1.4, TOP + 0.9], [line + 0.2, TOP + 1.5], [line, TOP + 0.35]], [x, z] = at(way[m.home - 1][0], way[m.home - 1][1]);
        if (a.toward(x, z, dt, m.home === way.length ? 0.12 : 0.6)) m.home++;
        if (m.home > way.length) {
            m.home = 0;
            m.v = m.before = TOP;
            m.angle = -9;
            a.play("scythe", 0.7);
        }
    });
}
/** For films and tests: where the first mower is, as a share of the field's length. */
export function mowTo(share: number): void { mowers.forEach((m, i) => { m.home = 0; m.v = m.before = TOP + (END - TOP) * share + i * 4.8; }); }
