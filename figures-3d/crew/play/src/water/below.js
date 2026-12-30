// What the water mirrors: the whole harbour with the man in it, drawn once more by a camera that lies as far under the surface as ours is above it (the way of three.js' Reflector, MIT).
import * as THREE from 'three';
const P = new THREE.Plane(), C = new THREE.Vector4(), Q = new THREE.Vector4(), at = new THREE.Vector3(), to = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0), R = new THREE.Matrix4(), t = new THREE.Vector3();
export class Below {
  constructor(level, share = .5) { this.level = level; this.share = share; this.cam = new THREE.PerspectiveCamera(); this.rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }); this.rt.depthTexture = new THREE.DepthTexture(4, 4, THREE.UnsignedIntType); this.toImage = new THREE.Matrix4(); this.toWorld = new THREE.Matrix4(); this.size = new THREE.Vector2(4, 4) }
  resize(w, h) { this.rt.setSize(Math.max(4, Math.round(w * this.share)), Math.max(4, Math.round(h * this.share))); this.size.set(this.rt.width, this.rt.height) }
  /** hide: what is not to be seen in the mirror. */
  draw(renderer, scene, cam, hide) {
    const c = this.cam, h = this.level; at.setFromMatrixPosition(cam.matrixWorld); R.extractRotation(cam.matrixWorld); to.set(0, 0, -1).applyMatrix4(R).add(at); c.position.set(at.x, 2 * h - at.y, at.z); c.up.set(0, 1, 0).applyMatrix4(R).reflect(up); c.lookAt(to.x, 2 * h - to.y, to.z); c.near = cam.near; c.far = cam.far; c.layers.mask = cam.layers.mask; c.updateMatrixWorld();
    // a little wider than the picture, because the waves look past its edge
    const e = c.projectionMatrix.copy(cam.projectionMatrix).elements; e[0] *= .92; e[5] *= .92;
    P.setFromNormalAndCoplanarPoint(up, t.set(0, h - .10, 0) /* a little lower than the mean surface: in a trough one sees more of a hull */).applyMatrix4(c.matrixWorldInverse); C.set(P.normal.x, P.normal.y, P.normal.z, P.constant); Q.set((Math.sign(C.x) + e[8]) / e[0], (Math.sign(C.y) + e[9]) / e[5], -1, (1 + e[10]) / e[14]); C.multiplyScalar(2 / C.dot(Q)); e[2] = C.x; e[6] = C.y; e[10] = C.z + 1; e[14] = C.w; c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
    this.toImage.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse); this.toWorld.copy(this.toImage).invert();
    const was = hide.map(o => o.visible); hide.forEach(o => o.visible = false); const target = renderer.getRenderTarget(), auto = renderer.autoClear, sh = renderer.shadowMap.autoUpdate, alpha = renderer.getClearAlpha(), bg = scene.background; scene.background = null; renderer.setClearAlpha(0); renderer.autoClear = true; renderer.shadowMap.autoUpdate = false; renderer.setRenderTarget(this.rt); renderer.render(scene, c); renderer.setRenderTarget(target); renderer.autoClear = auto; renderer.shadowMap.autoUpdate = sh; renderer.setClearAlpha(alpha); scene.background = bg; hide.forEach((o, i) => o.visible = was[i]);
  }
}
