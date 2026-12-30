// Distant trees: the way each part faces, in the tree's own frame, in RGB; how much sky it sees in A. Same layout as faraway.png.
import { WebGLRenderTarget } from "three";
import { photograph } from "./faraway";
export default function bake(): WebGLRenderTarget { return photograph(true); }
