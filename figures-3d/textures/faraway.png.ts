// Distant trees: colour as its square root in RGB, outline in A. A row per kind (src/world/species.ts), a column per side.
import { WebGLRenderTarget } from "three";
import { photograph } from "./faraway";
export default function bake(): WebGLRenderTarget { return photograph(false); }
