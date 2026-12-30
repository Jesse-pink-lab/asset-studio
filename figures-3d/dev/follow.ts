// clay run dev/follow.ts --headless --capture-video ... : the camera walks along with one villager after another (dev/follow.json).
import { Vector3 } from "three";
import { camera, play } from "../main";
import { setHour } from "../src/day";
import { people } from "../src/life/folk";
import { lens } from "../src/render/pipeline";
import list from "./follow.json";

type View = { who: number; secs: number; turn: number; far: number; high: number; fov: number };
const views: View[] = list.views;
play.camera = false;
lens.fade = 1;
setHour(list.hour);
let t = 0, i = 0;
const at = new Vector3(), eye = new Vector3();
let fresh = true;
export function update(dt: number): void {

    t += dt;
    if (t > views[i].secs && i < views.length - 1) {
        t = 0;
        i++;
        fresh = true;
    }
    const v = views[i], a = people[v.who], h = (v.turn * Math.PI) / 180, p = a.root.position, k = fresh ? 1 : Math.min(1, dt * 5);
    at.lerp(new Vector3(p.x, p.y + 0.95, p.z), k);
    eye.set(at.x + Math.sin(h) * v.far, at.y + v.high, at.z + Math.cos(h) * v.far);
    fresh = false;
    camera.position.copy(eye);
    camera.lookAt(at);
    camera.fov = v.fov;
    lens.enabled = false;
}
