// A rope that sags, swings and pulls tight: points in a row, each kept at its distance from the next. Used by the village and by dev/stage.ts.
import { CylinderGeometry, Mesh, MeshStandardMaterial, Vector3 } from "three";
import { scene } from "clay";

const hemp = new MeshStandardMaterial({ color: 0x8a744c, roughness: 0.95 }), UP = new Vector3(0, 1, 0), way = new Vector3(), next = new Vector3();

export class Hanging {
    private readonly parts: Mesh[] = [];
    private readonly at: Vector3[] = [];
    private readonly was: Vector3[] = [];
    private readonly step: number;
    private hung = false;

    /** So many pieces, so many metres long, so thick (radius). */
    constructor(pieces: number, long: number, thick: number) {
        this.step = long / pieces;
        for (let i = 0; i < pieces; i++) {
            const m = new Mesh(new CylinderGeometry(thick, thick, 1, 6), hemp);
            m.castShadow = true;
            m.visible = false;
            scene.add(m);
            this.parts.push(m);
        }
        for (let i = 0; i <= pieces; i++) {
            this.at.push(new Vector3());
            this.was.push(new Vector3());
        }
    }

    hide(): void {
        this.hung = false;
        for (const m of this.parts) m.visible = false;
    }

    /** One picture on. `to` is where the other end is tied; without it that end hangs free. */
    swing(from: Vector3, to: Vector3 | undefined, dt: number): void {
        const n = this.parts.length, at = this.at, was = this.was;
        if (!this.hung || at[0].distanceToSquared(from) > 0.6) {
            // It begins as it would hang: a curve that takes up the slack.
            const far = to === undefined ? 0 : from.distanceTo(to), drop = Math.sqrt(Math.max(0, 0.375 * far * (n * this.step - far)));
            for (let i = 0; i <= n; i++) {
                if (to !== undefined) at[i].lerpVectors(from, to, i / n).y -= 4 * drop * (i / n) * (1 - i / n);
                else at[i].set(from.x, from.y - i * this.step, from.z);
                was[i].copy(at[i]);
            }
            this.hung = true;
            for (const m of this.parts) m.visible = true;
        }
        const steps = Math.max(1, Math.min(4, Math.round(dt * 120))), h = Math.min(dt, 1 / 20) / steps, hold = Math.pow(0.12, h);
        for (let s = 0; s < steps; s++) {
            for (let i = 1; i <= n; i++) {
                next.copy(at[i]);
                way.subVectors(at[i], was[i]).multiplyScalar(hold);
                at[i].add(way);
                at[i].y -= 9.81 * h * h;
                was[i].copy(next);
            }
            for (let k = 0; k < 14; k++) {
                at[0].copy(from);
                if (to !== undefined) at[n].copy(to);
                for (let i = 0; i < n; i++) {
                    way.subVectors(at[i + 1], at[i]);
                    const l = Math.max(1e-5, way.length()), off = (l - this.step) / l, first = i === 0, last = to !== undefined && i === n - 1;
                    if (first && last) continue;
                    if (!first) at[i].addScaledVector(way, last ? off : off * 0.5);
                    if (!last) at[i + 1].addScaledVector(way, first ? -off : -off * 0.5);
                }
            }
        }
        for (let i = 0; i < n; i++) {
            const m = this.parts[i];
            way.subVectors(at[i + 1], at[i]);
            const l = Math.max(1e-4, way.length());
            m.position.addVectors(at[i], at[i + 1]).multiplyScalar(0.5);
            m.scale.set(1, l * 1.05, 1);
            m.quaternion.setFromUnitVectors(UP, way.multiplyScalar(1 / l));
        }
    }
}
