// What his eyes mirror: the harbour itself, drawn from the place of his head into the six sides of a small cube. One side for every picture of the page is enough and costs next to nothing.
import * as THREE from 'three';
export class Mirror {
  constructor(size = 256) { this.rt = new THREE.WebGLCubeRenderTarget(size, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }); this.cam = new THREE.CubeCamera(.05, 3000, this.rt); this.side = 0; this.at = new THREE.Vector3(1e9, 0, 0) }
  get texture() { return this.rt.texture }
  /** head: where he looks from. Everything at once the first time and when he has been put somewhere else. */
  draw(renderer, scene, head) {
    const was = [renderer.getRenderTarget(), renderer.shadowMap.autoUpdate, renderer.autoClear, renderer.toneMapping], c = this.cam, far = this.at.distanceTo(head) > 1.5; c.position.copy(head); this.at.copy(head); c.updateMatrixWorld(true); if (c.coordinateSystem !== renderer.coordinateSystem) { c.coordinateSystem = renderer.coordinateSystem; c.updateCoordinateSystem() } renderer.shadowMap.autoUpdate = false; renderer.autoClear = true; renderer.toneMapping = THREE.NoToneMapping;
    for (let i = 0; i < (far ? 6 : 1); i++) { const k = far ? i : this.side; this.rt.texture.generateMipmaps = !far || i === 5; renderer.setRenderTarget(this.rt, k); renderer.render(scene, c.children[k]) } this.side = (this.side + 1) % 6; this.rt.texture.generateMipmaps = true; renderer.setRenderTarget(was[0]);[, renderer.shadowMap.autoUpdate, renderer.autoClear, renderer.toneMapping] = was;
  }
}
