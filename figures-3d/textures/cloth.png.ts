import type { WebGLRenderTarget } from "three";
import { detail } from "./lib";
import surface from "./cloth.glsl";

export default function bake(): WebGLRenderTarget {
    return detail(surface, 512, 0.006);
}
