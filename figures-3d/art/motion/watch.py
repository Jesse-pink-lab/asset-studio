"""Reads a person's movement out of a film, with NVIDIA's GEM-X, on this PC.

third_party/gemx/.venv/Scripts/python.exe art/motion/watch.py NAME FILM START SECONDS [--crop w:h:x:y] [--camera static|background] [--again]

  NAME      what to call it; jobs then use take("dream:film_NAME")
  FILM      a file in third_party/footage
  --crop    only look at this part of the picture (when several people are in it)
  --camera  static for a tripod, background when the camera moves

Writes  art/build/dreams/film_NAME.npz   R [T, 77, 3, 3] turned from the T-pose, P [T, 77, 3] metres, Y up, names, fps, how surely each foot stands,
                                         how the camera was turned (cam) and where the person was in the picture (box)
        third_party/gemx/out/NAME.jpg    the film with the found skeleton drawn over it, to see whether it follows the person
"""
import argparse, subprocess, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[2]; G = root / "third_party/gemx"; SRC = G / "src"; sys.path.insert(0, str(SRC))
import numpy as np, torch, cv2
BONES = [("Hips", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Chest"), ("Chest", "Neck1"), ("Neck1", "Neck2"), ("Neck2", "Head")] + [(s + a, s + b) for s in ("Left", "Right") for a, b in (("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"), ("Hand", "HandMiddle1"), ("Leg", "Shin"), ("Shin", "Foot"), ("Foot", "ToeBase"))] + [("Hips", "LeftLeg"), ("Hips", "RightLeg")]
def body():
    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    return SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root=str(SRC / "assets/soma"), device="cuda", lod="xlo", mode="warp", apply_correctives=False, enable_procedural_transforms=True, procedural_reference="runtime"))
def joints(model, p):
    """World turns and places of all joints; the first frame returned is the T-pose."""
    q = {k: v.to("cuda").float() for k, v in p.items()}; zero = {k: v * 0 if k in ("global_orient", "body_pose", "transl") else v for k, v in q.items()}
    with torch.inference_mode():
        a, z = model(**q, return_joints_only=True), model(**zero, return_joints_only=True)
    f = lambda o, k: o[k][0].cpu().numpy().astype(np.float64)
    return f(a, "transforms"), f(a, "joints"), f(z, "transforms"), f(z, "joints")
def main():
    a = argparse.ArgumentParser(); a.add_argument("name"); a.add_argument("film"); a.add_argument("start", type=float); a.add_argument("secs", type=float); a.add_argument("--crop"); a.add_argument("--camera", default="static"); a.add_argument("--again", action="store_true"); a.add_argument("--raw", action="store_true"); q = a.parse_args(); t0 = time.time()
    cut, out = G / f"cuts/{q.name}.mp4", G / f"out/{q.name}.pt"; cut.parent.mkdir(exist_ok=True); out.parent.mkdir(exist_ok=True)
    if q.again or not out.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(q.start), "-t", str(q.secs), "-i", str(root / "third_party/footage" / q.film), "-an", *(["-vf", f"crop={q.crop}"] if q.crop else []), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(cut)], check=True)
        r = subprocess.run([str(G / ".venv/Scripts/gem-infer.exe"), "motion-video", "--task", "body", "--input", str(cut), "--config", "docs/configs/body_video_native77.yaml", "--device", "cuda", "--camera-mode", q.camera, "--postprocess", "--soma-assets", "assets/soma", "--output", str(out)], cwd=SRC, capture_output=True, text=True); (G / f"out/{q.name}.log").write_text(r.stdout + r.stderr, encoding="utf8")
        if r.returncode: raise SystemExit("the reader failed:\n" + r.stderr[-1500:])
        print(f"read in {time.time() - t0:.0f}s", flush=True)
    d = torch.load(out, map_location="cpu", weights_only=False); from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES as NAMES; NAMES = [str(n) for n in NAMES]; ix = {n: i for i, n in enumerate(NAMES)}
    src = d.get("raw_predictions", d) if q.raw else d; model = body(); X, J, X0, J0 = joints(model, src["pred_soma_params_global"])
    k = X.shape[1] - 77; R = X[:, k:, :3, :3]; R0 = X0[0, k:, :3, :3]; R = R / np.linalg.norm(R, axis=-2, keepdims=True); R0 = R0 / np.linalg.norm(R0, axis=-2, keepdims=True); R = np.einsum("tjab,jcb->tjac", R, R0); P = J.copy(); P[..., 1] -= np.percentile(P[:, [ix["LeftToeBase"], ix["RightToeBase"]], 1].min(1), 5)
    turn = lambda p: torch.from_numpy(np.stack([cv2.Rodrigues(v.numpy().astype(np.float64))[0] for v in p])); cam = (turn(src["pred_soma_params_global"]["global_orient"][0].float()) @ turn(src["pred_soma_params_incam"]["global_orient"][0].float()).transpose(1, 2)).numpy(); box = np.asarray(d["tracking"]["boxes_xyxy"], float)
    stand = torch.sigmoid(d["static_conf_logits"][0].float()).numpy() if "static_conf_logits" in d else np.zeros((len(R), 6)); (root / "art/build/dreams").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / f"art/build/dreams/film_{q.name}.npz", tpose=1, R=R.astype(np.float32), P=P.astype(np.float32), names=np.array(NAMES), fps=30.0, text=f"{q.film} {q.start}s", stand=stand.astype(np.float32), cam=cam.astype(np.float32), box=box.astype(np.float32), rest=J0[0].astype(np.float32))
    tall = J0[0, ix["Head"], 1] - J0[0, ix["LeftToeBase"], 1]; arms = J0[0, ix["LeftHand"]] - J0[0, ix["LeftArm"]]; print(f"{len(R)} frames, joints {X.shape[1]}, head {tall:.2f} m above the toes, arm in the rest pose points {np.round(arms / np.linalg.norm(arms), 2)}")
    # The skeleton over the film.
    _, C, _, _ = joints(model, src["pred_soma_params_incam"]); K = np.asarray(d["conditions"]["K_fullimg"]).reshape(-1, 3, 3) if "conditions" in d and "K_fullimg" in d["conditions"] else None; cap = cv2.VideoCapture(str(cut)); fps = cap.get(cv2.CAP_PROP_FPS); n = len(R); pick = np.linspace(0, n - 1, 15).astype(int); tiles = []
    for f in pick:
        cap.set(cv2.CAP_PROP_POS_MSEC, f / 30 * 1000); ok, im = cap.read()
        if not ok: continue
        if K is not None:
            u = C[f] @ K[min(f, len(K) - 1)].T; u = u[:, :2] / u[:, 2:]; wide = max(2, im.shape[1] // 300)
            for a_, b_ in BONES: c = (90, 120, 255) if a_.startswith("Right") or b_.startswith("Right") else (255, 190, 90) if a_.startswith("Left") or b_.startswith("Left") else (240, 240, 240); cv2.line(im, tuple(int(v) for v in u[ix[a_]]), tuple(int(v) for v in u[ix[b_]]), c, wide, cv2.LINE_AA)
        h = 360; im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)); cv2.putText(im, f"{f / 30:.1f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2); tiles.append(im)
    rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles) - len(tiles) % 5, 5)]; cv2.imwrite(str(G / f"out/{q.name}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(f"done in {time.time() - t0:.0f}s, film {fps:.1f} pictures/s", flush=True)
if __name__ == "__main__": main()
