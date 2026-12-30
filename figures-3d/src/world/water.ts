// The river, the leat in its timber trough, the mill race, and every place water falls.
import { BufferGeometry, DoubleSide, Float32BufferAttribute, Group, Material, Mesh, ShaderMaterial, Vector4 } from "three";
import { scene } from "clay";
import { BRIDGE, FLUME, JETTY, RACE, river, riverRocks, WHEEL } from "./layout";
import { maps, sky } from "../render/globals";
import { waterViews } from "../render/pipeline";
import light from "../render/glsl/light.glsl";
import head from "../render/glsl/surface.head.glsl";
import waterVert from "../render/glsl/water.vert.glsl";
import waterFrag from "../render/glsl/water.frag.glsl";
import surfaceVert from "../render/glsl/surface.vert.glsl";
import fallFrag from "../render/glsl/fall.frag.glsl";

/** Things that break the surface: x, z, radius, strength. Slots 0-3 belong to the race and wheel. */
export const foam: Vector4[] = Array.from({ length: 24 }, () => new Vector4(0, 0, 1, 0));
/** Rings spreading from ducks, boats and fishing floats: x, z, ring radius, strength. */
export const rings: Vector4[] = Array.from({ length: 10 }, () => new Vector4(0, 0, 0, 0));

function waterMaterial(planar: number, speed: number, rough: number, deep: number): Material {
    return new ShaderMaterial({
        name: "water",
        lights: true,
        uniforms: {
            uTime: sky.uTime, uSunDir: sky.uSunDir, uSunColor: sky.uSunColor, uZenith: sky.uZenith, uHorizon: sky.uHorizon, uGround: sky.uGround, uGlow: sky.uGlow,
            uLamps: sky.uLamps, tNoise: sky.tNoise, tRipple: { value: maps.water }, tUnder: waterViews.tUnder, tUnderDepth: waterViews.tUnderDepth, tMirror: waterViews.tMirror,
            uMirrorVP: waterViews.uMirrorVP, uProj: waterViews.uProj, uPlanar: { value: planar }, uSpeed: { value: speed }, uRough: { value: rough }, uDeep: { value: deep },
            uFoam: { value: foam }, uRing: { value: rings },
        },
        vertexShader: waterVert,
        fragmentShader: head + light + waterFrag,
    });
}

type Strip = { x: number; y: number; z: number; half: number; foam: number };
function strip(points: Strip[], cells: number): BufferGeometry {
    const pos: number[] = [], nor: number[] = [], uv: number[] = [], col: number[] = [], idx: number[] = [];
    let run = 0;
    for (let i = 0; i < points.length; i++) {
        const a = points[Math.max(0, i - 1)], b = points[Math.min(points.length - 1, i + 1)], p = points[i];
        if (i > 0) run += Math.hypot(p.x - points[i - 1].x, p.z - points[i - 1].z);
        const l = Math.hypot(b.x - a.x, b.z - a.z), tx = (b.x - a.x) / l, tz = (b.z - a.z) / l;
        for (let k = 0; k <= cells; k++) {
            const o = (k / cells) * 2 - 1;
            pos.push(p.x - tz * o * p.half, p.y, p.z + tx * o * p.half);
            nor.push(tx, 0, tz);
            uv.push(run, o * p.half);
            col.push(p.foam, 0, 0, 1);
        }
    }
    const side = cells + 1;
    for (let i = 0; i < points.length - 1; i++) for (let k = 0; k < cells; k++) {
        const q = i * side + k;
        idx.push(q, q + 1, q + side, q + 1, q + side + 1, q + side);
    }
    const g = new BufferGeometry();
    g.setAttribute("position", new Float32BufferAttribute(pos, 3));
    g.setAttribute("normal", new Float32BufferAttribute(nor, 3));
    g.setAttribute("uv", new Float32BufferAttribute(uv, 2));
    g.setAttribute("color", new Float32BufferAttribute(col, 4));
    g.setIndex(idx);
    return g;
}

/** Everything that must be hidden while the water's own views are drawn. */
export const water = new Group();
scene.add(water);

const riverMesh = new Mesh(strip(river.filter((p) => p.z > -330 && p.x < 330).map((p): Strip => ({ x: p.x, y: 0, z: p.z, half: p.w * 0.5 + 2.8, foam: 0 })), 8), waterMaterial(1, 0.85, 0.3, 1));
riverMesh.receiveShadow = true;
riverMesh.frustumCulled = false;
water.add(riverMesh);

const racePoints: Strip[] = [];
for (let i = 0; i <= 16; i++) {
    const x = RACE.x0 + ((RACE.x1 + 1.4 - RACE.x0) * i) / 16;
    const near = Math.abs(x - WHEEL.x - 0.8);
    racePoints.push({ x, y: x > RACE.x1 ? RACE.water * (1 - (x - RACE.x1) / 1.4) + 0.006 : RACE.water, z: RACE.z, half: RACE.half + 0.06, foam: Math.max(0.06, 0.85 - near * 0.17) });
}
const race = new Mesh(strip(racePoints, 4), waterMaterial(1, 1.7, 0.42, 1));
race.receiveShadow = true;
water.add(race);

const leatPoints: Strip[] = [];
for (let i = 0; i <= 30; i++) {
    const t = -0.5 + (i / 30) * 1.512;
    const x = FLUME.x0 + (FLUME.x1 - FLUME.x0) * t;
    const back = Math.max(0, -t);
    leatPoints.push({
        x, y: (t < 0 ? FLUME.y0 + back * 41 * 0.045 : FLUME.y0 + (FLUME.y1 - FLUME.y0) * t) + 0.17,
        z: (t < 0 ? FLUME.z0 + 1.1 * Math.sin(back * 41.3 * 0.31) : FLUME.z0 + (FLUME.z1 - FLUME.z0) * t), half: t < 0 ? 0.72 : FLUME.width * 0.5, foam: t > 0.95 ? 0.3 : 0.04,
    });
}
const leat = new Mesh(strip(leatPoints, 2), waterMaterial(0, 1.5, 0.3, 0.6));
leat.receiveShadow = true;
water.add(leat);

// ---- Falls -------------------------------------------------------------------------------------------------------

const fallMaterial = new ShaderMaterial({
    name: "fall", lights: true, transparent: true, depthWrite: false, side: DoubleSide,
    uniforms: {
        uTime: sky.uTime, uSunDir: sky.uSunDir, uSunColor: sky.uSunColor, uZenith: sky.uZenith, uHorizon: sky.uHorizon, uGround: sky.uGround, uGlow: sky.uGlow, uLamps: sky.uLamps,
        tNoise: sky.tNoise, uPour: { value: 1 }, uWind: { value: 0 },
    },
    vertexShader: surfaceVert,
    fragmentShader: head + light + fallFrag,
});

const ROWS = 9;
type Curtain = { x: number; y: number; z: number; wide: number; vx: number; vz: number; drop: number; cover: number; ragged: number };

/** A set of falling sheets in one mesh, rebuilt in place when they move. */
export class Falls {
    readonly mesh: Mesh;
    private readonly geometry = new BufferGeometry();
    private readonly pos: Float32BufferAttribute;
    private readonly uv: Float32BufferAttribute;
    private readonly col: Float32BufferAttribute;
    private readonly count: number;
    constructor(count: number) {
        this.count = count;
        const n = count * (ROWS + 1) * 2;
        this.pos = new Float32BufferAttribute(new Float32Array(n * 3), 3);
        this.uv = new Float32BufferAttribute(new Float32Array(n * 2), 2);
        this.col = new Float32BufferAttribute(new Float32Array(n * 4), 4);
        const nor = new Float32Array(n * 3);
        for (let i = 0; i < n; i++) nor[i * 3 + 2] = 1;
        const idx: number[] = [];
        for (let c = 0; c < count; c++) for (let r = 0; r < ROWS; r++) {
            const a = (c * (ROWS + 1) + r) * 2;
            idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
        }
        this.geometry.setAttribute("position", this.pos);
        this.geometry.setAttribute("normal", new Float32BufferAttribute(nor, 3));
        this.geometry.setAttribute("uv", this.uv);
        this.geometry.setAttribute("color", this.col);
        this.geometry.setIndex(idx);
        this.mesh = new Mesh(this.geometry, fallMaterial);
        this.mesh.frustumCulled = false;
        this.mesh.receiveShadow = true;
        this.mesh.renderOrder = 2;
        water.add(this.mesh);
    }
    /** `wide` runs along Z when `alongX` is false. */
    set(i: number, c: Curtain, alongX = false): void {
        const g = 9.81;
        for (let r = 0; r <= ROWS; r++) {
            const d = c.drop * (r / ROWS), t = Math.sqrt((2 * d) / g);
            const k = (i * (ROWS + 1) + r) * 2;
            const x = c.x + c.vx * t, z = c.z + c.vz * t, h = c.wide * 0.5 * (1 - 0.12 * (r / ROWS));
            this.pos.setXYZ(k, alongX ? x - h : x, c.y - d, alongX ? z : z - h);
            this.pos.setXYZ(k + 1, alongX ? x + h : x, c.y - d, alongX ? z : z + h);
            this.uv.setXY(k, 0, d + i * 3.7);
            this.uv.setXY(k + 1, c.wide, d + i * 3.7);
            // The vertex shader squares colour, so cover is stored as a root.
            const root = Math.sqrt(c.cover), rag = Math.sqrt(c.ragged), w = Math.sqrt(c.wide);
            this.col.setXYZW(k, root, rag, w, 1);
            this.col.setXYZW(k + 1, root, rag, w, 1);
        }
    }
    commit(): void {
        this.pos.needsUpdate = true;
        this.uv.needsUpdate = true;
        this.col.needsUpdate = true;
    }
}

// Spout onto the wheel, plus the drips every old trough has.
export const spout = new Falls(8);
spout.set(0, { x: FLUME.x1 + 0.52, y: FLUME.y1 + 0.03, z: FLUME.z1, wide: FLUME.width * 0.86, vx: 1.9, vz: 0, drop: 0.62, cover: 1, ragged: 0.1 });
spout.set(1, { x: FLUME.x1 + 0.52, y: FLUME.y1 - 0.02, z: FLUME.z1, wide: FLUME.width * 0.8, vx: 1.5, vz: 0, drop: 0.52, cover: 0.9, ragged: 0.3 });
const leaks = [0.985, 0.94, 0.87, 0.8, 0.66, 0.52];
for (let i = 0; i < leaks.length; i++) {
    const t = leaks[i], x = FLUME.x0 + (FLUME.x1 - FLUME.x0) * t, y = FLUME.y0 + (FLUME.y1 - FLUME.y0) * t - 0.12, z = FLUME.z0 + (FLUME.z1 - FLUME.z0) * t;
    spout.set(i + 2, { x, y, z: z + (i % 2 === 0 ? 0.42 : -0.38), wide: 0.05 + 0.03 * (i % 3), vx: 0.12, vz: 0.02, drop: i < 2 ? y - 0.16 : y - 1.7 - i * 0.28, cover: 0.75, ragged: 0.8 }, true);
}
spout.commit();

/** Spill from the buckets, driven by the wheel. */
export const spill = new Falls(7);

foam[0].set(WHEEL.x + 1.4, WHEEL.z, 1.5, 1);
foam[1].set(RACE.x1 + 0.4, RACE.z, 1.0, 0.9);
foam[2].set(JETTY.x + 3.2, JETTY.z + 0.4, 0.3, 0.4);
foam[3].set(BRIDGE.x - 2.52, BRIDGE.z, 1.0, 0.62);
foam[4].set(BRIDGE.x + 2.52, BRIDGE.z, 1.0, 0.62);
for (let i = 0; i < riverRocks.length; i++) foam[5 + i].set(riverRocks[i][0], riverRocks[i][1], riverRocks[i][2] * 1.05, 0.72);
