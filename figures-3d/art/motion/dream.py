"""Asks NVIDIA's Kimodo for a movement in words (runs on this PC, with the open Qwen text encoder instead of the locked Llama one).

third_party/kimodo/.venv/Scripts/python.exe art/motion/dream.py OUTFOLDER prompts.json [--samples 4] [--steps 100]
prompts.json: {"name": ["what the person does", seconds], ...}. Writes OUTFOLDER/name_0.npz ...: R [T, J, 3, 3] turned from a standing T-pose,
P [T, J, 3] metres, Y up, names, fps. bvh.Dream reads them like a recording.
"""
import argparse, json, os, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[2]; K = root / "third_party/kimodo"; Q = root / "third_party/kimodo_qwen"; sys.path[:0] = [str(K), str(Q)]
os.environ.update(HF_HUB_OFFLINE="1", CHECKPOINT_DIR=str(K / "weights"), TEXT_ENCODER_MODE="local")
import numpy as np, torch
def encoder():
    cfg = json.loads((Q / "config.json").read_text())
    if cfg["base_model_name_or_path"].startswith("Qwen/"): cfg["base_model_name_or_path"] = str(Q / "Qwen3-Embedding-0.6B"); (Q / "config.json").write_text(json.dumps(cfg, indent=1))
    from kimodo_qwen_encoder import QwenKimodoEncoder
    return QwenKimodoEncoder.from_pretrained(str(Q), device="cuda")
def main():
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("prompts"); a.add_argument("--samples", type=int, default=4); a.add_argument("--steps", type=int, default=100); a.add_argument("--seed", type=int, default=7); q = a.parse_args(); out = Path(q.out); out.mkdir(parents=True, exist_ok=True); t = time.time()
    from kimodo.model.load_model import load_model
    from kimodo.tools import seed_everything
    from kimodo.skeleton import SOMASkeleton30
    link = K / "weights/Kimodo-SOMA-RP-v1.2"
    if not link.exists(): (K / "weights/soma-rp-v1.2").rename(link)
    m = load_model("Kimodo-SOMA-RP-v1.2", device="cuda", text_encoder=encoder()); print(f"loaded in {time.time() - t:.0f}s, {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    for name, (text, secs) in json.loads(Path(q.prompts).read_text()).items():
        t = time.time(); seed_everything(q.seed); n = int(round(secs * m.fps)); o = m([text] * q.samples, [n] * q.samples, num_denoising_steps=q.steps, post_processing=False, return_numpy=True, progress_bar=lambda x, **k: x); s = m.skeleton; s = s.somaskel77.to("cuda") if isinstance(s, SOMASkeleton30) else s
        for i in range(q.samples):
            np.savez_compressed(out / f"{name}_{i}.npz", tpose=1, R=o["global_rot_mats"][i].astype(np.float32), P=o["posed_joints"][i].astype(np.float32), names=np.array([x[0] for x in s.bone_order_names_with_parents]), fps=float(m.fps), text=text)
        print(f"{name}: {q.samples} x {secs}s in {time.time() - t:.0f}s", flush=True)
if __name__ == "__main__": main()
