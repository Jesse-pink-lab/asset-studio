import type { WebGLRenderTarget } from "three";
import { detail } from "./lib";
import surface from "./pebble.glsl";

export default function bake(): WebGLRenderTarget {
    return detail(surface, 1024, 0.045);
}
