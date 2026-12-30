import type { WebGLRenderTarget } from "three";
import { detail } from "./lib";
import surface from "./rock.glsl";

export default function bake(): WebGLRenderTarget {
    return detail(surface, 1024, 0.05);
}
