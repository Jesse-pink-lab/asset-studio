"""Picture to solid: one photograph on a plain background becomes a closed mesh.

third_party/shape3d/.venv/Scripts/python.exe factory/shape.py PICTURE.png=OUT.npz[=ATTEMPTS] ... [--steps 50] [--depth 9]

Uses TripoSG (MIT) with its Apache-licensed image reader. Its optional parts with other terms (background removal, fast decoder) are not used:
the background is cut out here, and the surface is read off with scikit-image. Needs about 6 GB of graphics memory.
Several seeds give several proposals; the one whose outline fits the picture best wins, and that fit is stored as `fit`.
"""
import argparse, os, sys, time
os.environ.setdefault("TQDM_DISABLE", "1")
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image
from scipy import ndimage
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "third_party/triposg/src"), str(root / "art"), str(root / "factory")]
WEIGHTS = root / "third_party/weights/triposg"
from studio import cutout, framed, fit

def load(dev="cuda"):
    """The network, read piece by piece in half precision so that it needs little main memory."""
    import json, diffusers
    from safetensors import safe_open
    from accelerate import init_empty_weights
    from transformers import Dinov2Model, BitImageProcessor
    import diffusers.models.normalization as norm
    if not hasattr(norm, "LayerNorm"): norm.LayerNorm = torch.nn.LayerNorm      # the name was dropped from newer versions
    from triposg.models.autoencoders import TripoSGVAEModel
    from triposg.models.transformers import TripoSGDiTModel
    from triposg.schedulers import RectifiedFlowScheduler
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    def fill(make, folder, name):
        with init_empty_weights(): m = make()
        have = set()
        with safe_open(str(WEIGHTS / folder / name), "pt", device=dev) as f:
            for k in f.keys():
                t = f.get_tensor(k); t = t.half() if t.is_floating_point() else t; *path, leaf = k.split("."); o = m
                for q in path: o = getattr(o, q)
                if leaf in o._parameters: o._parameters[leaf] = torch.nn.Parameter(t, requires_grad=False)
                elif leaf in o._buffers: o._buffers[leaf] = t
                have.add(k)
        for mod in m.modules():      # small tables that are worked out, not stored
            for n, b in mod._buffers.items():
                if b is not None: mod._buffers[n] = b.to(dev).half() if b.is_floating_point() else b.to(dev)
        left = [k for k, p in m.named_parameters() if p.is_meta]
        if left: print("not in the file:", left[:6], len(left))
        return m.eval()
    cfg = lambda f: {k: v for k, v in json.loads((WEIGHTS / f / "config.json").read_text()).items() if not k.startswith("_")}
    dit = fill(lambda: TripoSGDiTModel(**cfg("transformer")), "transformer", "diffusion_pytorch_model.safetensors"); vae = fill(lambda: TripoSGVAEModel(**cfg("vae")), "vae", "diffusion_pytorch_model.safetensors"); eye = Dinov2Model.from_pretrained(str(WEIGHTS / "image_encoder_dinov2"), dtype=torch.float16).eval().to(dev)
    sch = RectifiedFlowScheduler.from_pretrained(str(WEIGHTS), subfolder="scheduler"); fe = BitImageProcessor.from_pretrained(str(WEIGHTS / "feature_extractor_dinov2")); return TripoSGPipeline(vae=vae, transformer=dit, scheduler=sch, image_encoder_dinov2=eye, feature_extractor_dinov2=fe)

def volume(V, F): return float(np.einsum("nc,nc->n", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6)
def make(pipe, picture, out, seeds=2, steps=50, depth=9, first=1):
    """Several attempts at one picture; the best outline is kept as `out`."""
    t = time.time(); out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); im, k = cutout(picture); pic, mask = framed(im, k); pic.save(out.with_suffix(".cut.png")); best = None
    for s in range(first, first + seeds):
        t1 = time.time()
        with torch.no_grad(): o = pipe(image=pic, generator=torch.Generator("cuda").manual_seed(s), num_inference_steps=steps, guidance_scale=7.0, hierarchical_octree_depth=depth).samples[0]
        torch.cuda.empty_cache()
        if o[0] is None: print("seed", s, "gave nothing"); continue
        V, F = o[0].astype(np.float64), o[1].astype(np.int64); F = F if volume(V, F) > 0 else F[:, ::-1]; f = fit(V, F, mask); print(f"{out.parent.name} seed {s}: {len(F)} triangles, outline fit {f[0]:.3f} seen from {f[1]} degrees round, {f[2]} up, {time.time() - t1:.0f}s", flush=True)
        if best is None or f[0] > best[0][0]: best = (f, s, V, F)
        if f[0] > 0.965: break      # good enough, no second attempt needed
    f, s, V, F = best; np.savez_compressed(out, V=V.astype(np.float32), F=F.astype(np.int32), fit=f[0], az=f[1], el=f[2], seed=s); print(f"{out.parent.name}: kept seed {s} with fit {f[0]:.3f}, {time.time() - t:.0f}s", flush=True)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("jobs", nargs="+", help="PICTURE.png=OUT.npz, or with the number of attempts PICTURE.png=OUT.npz=3"); a.add_argument("--steps", type=int, default=50); a.add_argument("--depth", type=int, default=9); a.add_argument("--first", type=int, default=1); q = a.parse_args(); t = time.time(); pipe = load(); print(f"network ready {time.time() - t:.0f}s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the card", flush=True)
    for j in q.jobs: p = j.split("="); make(pipe, p[0], p[1], int(p[2]) if len(p) > 2 else 2, q.steps, q.depth, q.first)
