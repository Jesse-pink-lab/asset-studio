import type { WebGLRenderTarget } from "three";
import { plain } from "./lib";
import surface from "./clouds.glsl";

export default function bake(): WebGLRenderTarget {
    return plain(surface, 2048);
}
