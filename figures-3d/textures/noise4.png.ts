import type { WebGLRenderTarget } from "three";
import { plain } from "./lib";
import surface from "./noise4.glsl";

export default function bake(): WebGLRenderTarget {
    return plain(surface, 512);
}
