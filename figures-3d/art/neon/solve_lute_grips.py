"""Solve high-precision SDF-contact left fretting and right plucking hand grips for boy@lute.

Uses art/motion/grasp.py (Grasp.fit over real boy hand skin vertices against exact lute neck/bowl SDF)
and caches results strictly inside art/neon/cache/.
"""
from __future__ import annotations
import hashlib
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "art" / "motion"))
from rig import Rig
import grasp
import grips

CACHE_DIR = ROOT / "art" / "neon" / "cache"


def _solve_all_grips(rig: Rig, say: bool = True) -> dict[str, grasp.Grasp]:
    neck, body = grips.lute_shape()
    whole = grasp.union(neck, body)

    out: dict[str, grasp.Grasp] = {}

    # =========================================================================
    # LEFT HAND: 4 clearly distinct chords with thumb FIRMLY BEHIND THE NECK,
    # palm snug under neck, fingertips pressing strings, natural knuckle arch!
    # String X positions: s0=-0.011 (bass/top), s1=-0.0037, s2=+0.0037, s3=+0.011 (treble/bottom)
    # =========================================================================
    left_specs = {
        # Chord 1 (bar 1, 0-2s): High diagonal chord near nut (y=0.27..0.325)
        # index s2 (0.322), middle s1 (0.296), ring s3 (0.270), pinky curled/relaxed clear
        "L_c1": dict(
            y_base=0.300,
            thumb=(0.001, 0.304, -0.0215),
            at=dict(index=(0.004, 0.322, 0.0085), middle=(-0.004, 0.296, 0.0085), ring=(0.011, 0.272, 0.0085)),
            tips=("index", "middle", "ring"),
            like=([(38, 56, 36), (34, 54, 36), (36, 58, 36), (16, 26, 16)], (24, -30, 10, 14, 4, 0.7)),
        ),
        # Chord 2 (bar 2, 2-4s): Wide split shape (y=0.26..0.325) — index high on bass s0,
        # middle lifted clearly off fingerboard, ring + pinky pressing treble s3/s2!
        "L_c2": dict(
            y_base=0.295,
            thumb=(0.000, 0.298, -0.0215),
            at=dict(index=(-0.010, 0.324, 0.0085), middle=(0.008, 0.300, 0.024), ring=(0.011, 0.284, 0.0085), pinky=(0.004, 0.258, 0.0085)),
            tips=("index", "ring", "pinky"),
            like=([(42, 60, 38), (12, 22, 14), (38, 58, 38), (44, 60, 38)], (24, -30, 10, 14, 4, 0.7)),
        ),
        # Chord 3 (bar 3, 4-6s): Shifted ~6 cm down neck toward body (y=0.22..0.27)
        # index s3 (0.268), middle s2 (0.244), ring s1 (0.222), pinky relaxed!
        "L_c3": dict(
            y_base=0.246,
            thumb=(0.002, 0.250, -0.0215),
            at=dict(index=(0.011, 0.268, 0.0085), middle=(0.004, 0.244, 0.0085), ring=(-0.004, 0.222, 0.0085)),
            tips=("index", "middle", "ring"),
            like=([(36, 58, 36), (34, 56, 36), (36, 60, 36), (18, 28, 18)], (24, -30, 10, 14, 4, 0.7)),
        ),
        # Chord 4 (bar 4, 6-8s): High paired-finger chord (y=0.28..0.325)
        # index s1 (0.322), middle s3 (0.296), ring s2 (0.294), pinky lifted open!
        "L_c4": dict(
            y_base=0.302,
            thumb=(0.002, 0.306, -0.0215),
            at=dict(index=(-0.004, 0.322, 0.0085), middle=(0.011, 0.296, 0.0085), ring=(0.004, 0.294, 0.0085), pinky=(0.012, 0.268, 0.024)),
            tips=("index", "middle", "ring"),
            like=([(38, 56, 36), (34, 56, 36), (36, 58, 36), (10, 20, 14)], (24, -30, 10, 14, 4, 0.7)),
        ),
    }

    # Solve L_c1 first with exact grips.py-proven starting guess (no artificial palm over-pull so knuckles arch naturally!)
    R_ref, t_ref, y_ref = None, None, None
    for name in ("L_c1", "L_c2", "L_c3", "L_c4"):
        sp = left_specs[name]
        g = grasp.Grasp(rig, "L")
        if R_ref is None:
            c = (g.pad[0] + g.pad[1] + g.pad[2]) / 3.0 * g.S
            R0, t0 = grasp.guess(g, c, g.palm, (-0.80, 0.12, 0.52), (-0.45, 0.0, -0.89), (0.0, sp["y_base"], 0.002))
        else:
            # Start from L_c1's verified thumb-behind-neck wrist pose shifted along Y!
            R0 = R_ref.copy()
            t0 = t_ref + np.array([0.0, sp["y_base"] - y_ref, 0.0])
        at = dict(sp["at"])
        at["thumb"] = sp["thumb"]
        g.fit(
            whole,
            touch=("thumb",),
            at=at,
            tips=sp["tips"],
            start=(R0, t0),
            like=sp["like"],
            keep=(0.05, 0.40),
            spread=1.6,
            name=name,
            relax=0.50,
            near=0.0016,
            say=say,
        )
        if R_ref is None:
            R_ref, t_ref, y_ref = g.R.copy(), g.t.copy(), sp["y_base"]
        out[name] = g

    # =========================================================================
    # RIGHT HAND: Narrow, relaxed classical lute hand close over strings
    # between bridge (-0.072) and rose (+0.03), thumb LOW and CLOSE!
    # =========================================================================
    right_specs = {
        "R_ready": dict(
            at=dict(
                thumb=(-0.012, 0.002, 0.0105),
                index=(-0.003, -0.016, 0.0105),
                middle=(0.005, -0.020, 0.0105),
                ring=(0.013, -0.024, 0.0110),
            ),
            like=([(36, 42, 24), (38, 44, 24), (40, 44, 24), (44, 46, 24)], (14, -22, 12, 16, 8, 0.45)),
        ),
        "R_thumb": dict(
            at=dict(
                thumb=(-0.001, -0.003, 0.0145),
                index=(-0.004, -0.018, 0.0125),
                middle=(0.005, -0.021, 0.0120),
                ring=(0.013, -0.024, 0.0115),
            ),
            like=([(34, 40, 22), (38, 44, 24), (40, 44, 24), (44, 46, 24)], (26, -30, 24, 28, 6, 0.38)),
        ),
        "R_index": dict(
            at=dict(
                thumb=(-0.012, 0.003, 0.0125),
                index=(-0.010, -0.010, 0.0220),
                middle=(0.005, -0.020, 0.0115),
                ring=(0.013, -0.024, 0.0115),
            ),
            like=([(56, 68, 40), (36, 42, 24), (40, 44, 24), (44, 46, 24)], (14, -22, 12, 16, 8, 0.45)),
        ),
        "R_middle": dict(
            at=dict(
                thumb=(-0.012, 0.003, 0.0120),
                index=(-0.003, -0.016, 0.0115),
                middle=(-0.004, -0.014, 0.0230),
                ring=(0.013, -0.024, 0.0115),
            ),
            like=([(36, 42, 24), (58, 70, 42), (40, 44, 24), (44, 46, 24)], (14, -22, 12, 16, 8, 0.45)),
        ),
        "R_pinch": dict(
            at=dict(
                thumb=(-0.002, -0.004, 0.0155),
                index=(-0.011, -0.009, 0.0245),
                middle=(-0.005, -0.013, 0.0255),
                ring=(0.012, -0.023, 0.0120),
            ),
            like=([(58, 72, 42), (56, 68, 40), (42, 46, 26), (44, 46, 24)], (28, -32, 26, 30, 6, 0.35)),
        ),
    }

    g_base = grasp.Grasp(rig, "R")
    cR = (g_base.pad[0] + g_base.pad[1] + g_base.pad[2]) / 3.0 * g_base.S
    R0_r, t0_r = grasp.guess(g_base, cR, g_base.palm, (0.58, 0.72, -0.36), (0.18, 0.08, -0.98), (0.0, -0.012, 0.012))
    g_base.fit(
        whole,
        touch=(),
        at=right_specs["R_ready"]["at"],
        tips=("thumb", "index", "middle", "ring"),
        start=(R0_r, t0_r),
        like=right_specs["R_ready"]["like"],
        keep=(0.04, 0.40),
        spread=0.55,
        name="R_ready",
        relax=0.55,
        near=0.0018,
        say=say,
    )
    out["R_ready"] = g_base

    for name in ("R_thumb", "R_index", "R_middle", "R_pinch"):
        sp = right_specs[name]
        g = grasp.Grasp(rig, "R")
        g.fit(
            whole,
            touch=(),
            at=sp["at"],
            tips=("thumb", "index", "middle", "ring"),
            start=(g_base.R, g_base.t),
            like=sp["like"],
            keep=(0.004, 0.04),
            spread=0.60,
            name=name,
            relax=0.50,
            near=0.0022,
            say=say,
        )
        out[name] = g

    return out


def get_lute_grips(rig: Rig, say: bool = False) -> dict[str, grasp.Grasp]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).read_text(encoding="utf-8")
    h = hashlib.md5(src.encode("utf-8")).hexdigest()[:8]
    cf = CACHE_DIR / f"{rig.name}_lute_grips.{h}.pkl"
    if cf.exists():
        data = pickle.loads(cf.read_bytes())
        for g in data.values():
            g.rig = rig
        return data
    data = _solve_all_grips(rig, say=say)
    for g in data.values():
        g.shape = None
        g.x = {xk: np.asarray(xv) for xk, xv in g.x.items()}
        g.rig = None
    cf.write_bytes(pickle.dumps(data))
    for g in data.values():
        g.rig = rig
    return data


if __name__ == "__main__":
    rig = Rig("boy")
    gs = get_lute_grips(rig, say=True)
    lute_m = grasp.tool_mesh("lute")
    cells_L = []
    for nm in ("L_c1", "L_c2", "L_c3", "L_c4"):
        g = gs[nm]
        y_c = 0.25 if nm == "L_c3" else 0.30
        cells_L.append(([g], lute_m, (20, 10, 0.42, 0.0, y_c, 0.0, 26)))
        cells_L.append(([g], lute_m, (165, 10, 0.42, 0.0, y_c, 0.0, 26)))
    grasp.show(cells_L, str(ROOT / "art" / "neon" / "lute_grips_L"), (300, 300))
    print("Updated lute_grips_L.png")
