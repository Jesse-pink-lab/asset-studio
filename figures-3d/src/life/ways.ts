// Whether a way is free: asks the physics for anything solid between two places, the ground itself left out.
import { Ball, Collider, RigidBody, world } from "clay/physics";
import { walkHeight } from "../world/height";

/** The ground never stands in anybody's way. */
export const ground: Collider[] = [];
const level = { x: 0, y: 0, z: 0, w: 1 }, solid = (c: Collider): boolean => !ground.includes(c);

/** How far one gets on the way from a to b before touching something: 0 not at all, 1 all the way. `half` is half the walker's width. */
export function clear(ax: number, az: number, bx: number, bz: number, half: number, own?: RigidBody): number {
    const y = walkHeight(ax, az) + half + 0.06, to = walkHeight(bx, bz) + half + 0.06;
    const hit = world.castShape({ x: ax, y, z: az }, level, { x: bx - ax, y: to - y, z: bz - az }, new Ball(half), 0, 1, false, undefined, undefined, undefined, own, solid);
    return hit === undefined ? 1 : hit.timeOfImpact;
}
/** Is there room to stand here? */
export function room(x: number, z: number, half: number, own?: RigidBody): boolean {
    let full = false;
    world.intersectionsWithShape({ x, y: walkHeight(x, z) + half + 0.06, z }, level, new Ball(half), () => { full = true; return false; }, undefined, undefined, undefined, own, solid);
    return !full;
}
