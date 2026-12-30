// Drives the mill: one wheel turns everything else at the ratios its cogs allow.
import { BufferGeometry, Float32BufferAttribute, Group, Mesh, MeshStandardMaterial, Object3D } from "three";
import { assets, scene } from "clay";
import { MILL, RACE, SHAFT, STONES, WHEEL } from "./layout";
import { dress } from "../render/materials";
import { spill } from "./water";

const base = MILL.floor - 0.1;
const works = assets.gltf("assets/models/works.glb");
export function part(name: string): Object3D {
    const o = works.scene.getObjectByName(name);
    if (o === undefined) throw new Error("works.glb has no " + name);
    const holder = new Group();
    holder.add(o.clone());
    dress(holder, { under: name === "wheel" });
    return holder;
}

const wheel = part("wheel");
wheel.position.set(WHEEL.x, WHEEL.y, WHEEL.z);
const shaft = part("shaft");
shaft.position.set(WHEEL.x, base + SHAFT.y, MILL.z + SHAFT.z);
const runner = part("runner");
runner.position.set(WHEEL.x + STONES.x, base + STONES.y, MILL.z + STONES.z);
scene.add(wheel, shaft, runner);

// Water standing in the buckets: a level quad per bucket, from the lip in to the sole.
const n = WHEEL.buckets, step = (Math.PI * 2) / n;
const R = WHEEL.radius, inner = R - 0.4;
const quads = new Float32BufferAttribute(new Float32Array(n * 4 * 3), 3);
const flat = new Float32Array(n * 4 * 3);
for (let i = 0; i < n * 4; i++) flat[i * 3 + 1] = 1;
const order: number[] = [];
for (let i = 0; i < n; i++) order.push(i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3);
const pools = new BufferGeometry();
pools.setAttribute("position", quads);
pools.setAttribute("normal", new Float32BufferAttribute(flat, 3));
pools.setIndex(order);
const pool = new Mesh(pools, new MeshStandardMaterial({ color: 0x33463f, roughness: 0.06, metalness: 0, side: 2 }));
pool.frustumCulled = false;
pool.receiveShadow = true;
scene.add(pool);

export const mill = { angle: 0, speed: (WHEEL.rpm / 60) * Math.PI * 2 };

export function turnMill(dt: number, time: number): void {
    // Uneven loading gives the wheel a slight surge.
    mill.angle += dt * mill.speed * (1 + 0.05 * Math.sin(time * 1.9) + 0.025 * Math.sin(time * 4.3));
    wheel.rotation.z = -mill.angle;
    // Pit wheel 40 cogs on a 12-peg wallower, then a 48-cog spur wheel on a 10-peg nut.
    shaft.rotation.y = mill.angle * (40 / 12);
    runner.rotation.y = -mill.angle * (40 / 12) * (48 / 10);

    let k = 0;
    const half = WHEEL.width * 0.475;
    for (let i = 0; i < n; i++) {
        const a = i * step - mill.angle;
        const lip = a + step * 0.72;
        const turn = Math.atan2(Math.sin(lip), Math.cos(lip));
        const x = Math.cos(lip) * R, y = Math.sin(lip) * R;
        const o = i * 4;
        const full = turn < 1.35 && turn > -0.62;
        if (full) {
            // Level surface at the lip, sinking as the bucket tips.
            const sink = turn < -0.1 ? (-0.1 - turn) * 0.32 : 0;
            const ly = y - 0.02 - sink;
            const ix = Math.abs(ly) < inner ? Math.sqrt(inner * inner - ly * ly) : Math.cos(a) * inner;
            const ox = Math.max(ix + 0.01, x - 0.02 - sink * 0.6);
            quads.setXYZ(o, WHEEL.x + ix, WHEEL.y + ly, WHEEL.z - half);
            quads.setXYZ(o + 1, WHEEL.x + ix, WHEEL.y + ly, WHEEL.z + half);
            quads.setXYZ(o + 2, WHEEL.x + ox, WHEEL.y + ly, WHEEL.z + half);
            quads.setXYZ(o + 3, WHEEL.x + ox, WHEEL.y + ly, WHEEL.z - half);
        } else {
            for (let q = 0; q < 4; q++) quads.setXYZ(o + q, WHEEL.x, WHEEL.y, WHEEL.z);
        }
        // Buckets empty between a quarter past three and six o'clock.
        if (turn < 0.12 && turn > -1.42 && k < 7) {
            const pour = turn > -0.2 ? 0.25 * (0.12 - turn) / 0.32 : turn > -0.95 ? 1 : (turn + 1.42) / 0.47;
            const wy = WHEEL.y + y;
            const v = mill.speed * R;
            spill.set(k, { x: WHEEL.x + x, y: wy, z: WHEEL.z, wide: WHEEL.width * 0.92, vx: v * Math.sin(lip) + 0.12, vz: 0, drop: Math.max(0.05, wy - RACE.water), cover: Math.max(0, Math.min(1, pour)), ragged: 0.75 });
            k++;
        }
    }
    for (; k < 7; k++) spill.set(k, { x: WHEEL.x, y: WHEEL.y, z: WHEEL.z, wide: 0.01, vx: 0, vz: 0, drop: 0.01, cover: 0, ragged: 0 });
    spill.commit();
    quads.needsUpdate = true;
}
