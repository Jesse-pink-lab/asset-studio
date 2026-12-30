import type { WebGLRenderTarget } from "three";
import { plain } from "./lib";
import surface from "./puff.glsl";

export default function bake(): WebGLRenderTarget {
    return plain(surface, 1024);
}
