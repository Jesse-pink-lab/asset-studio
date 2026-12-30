"""Solve SDF-contact hand grips for maid@browse v3 using art/motion/grasp.py.

Solves four continuous, zero-clipping grips:
- bail_L: left hand curled naturally around the bound willow basket handle (+X_basket bar)
- apple_pinch: right hand pinching the 6.6 cm apple cleanly from ABOVE (pick & gentle drop onto basket pile)
- apple_roll_a / apple_roll_b: continuous inspection cousins of apple_pinch with thumb firmly on the SIDE
  of the apple in light contact, rolling the apple ~42 deg in-hand between thumb & fingertips (combined
  with ~45 deg wrist supination/pronation = ~85 deg total roll during 3.2-4.4 s inspection!)

Caches strictly inside art/neon/cache/ and renders macro verification sheet art/neon/maid_grips_macro.png.
"""
from __future__ import annotations
import hashlib
import pickle
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "art" / "motion"))
from rig import Rig
import grasp

CACHE_DIR = ROOT / "art" / "neon" / "cache"


def _solve_all(rig: Rig, say: bool = True) -> dict[str, grasp.Grasp]:
    out: dict[str, grasp.Grasp] = {}
    r_app = 0.0328
    app_sdf = grasp.sphere(r_app)
    on = lambda x, y, z: tuple(np.array([x, y, z]) / np.linalg.norm([x, y, z]) * r_app)

    # 1. Left hand wrapped DEEPLY and naturally RIGHT-SIDE-UP round the bound willow basket handle
    #    (+X_basket bar at y=-0.009, z=0; +Y_basket=UP toward wrist; +Z_basket=INWARD toward hip).
    #    The bar sits snugly inside the curled fingers (middle phalanges beneath, tips curling UP on the
    #    inner +Z_basket side, thumb wrapping over the top/front +X_basket side) for a real 3 kg carry!
    g_bas = grasp.Grasp(rig, "L")
    c_bar = ((g_bas.J[7] + g_bas.J[10]) * 0.5 + g_bas.fwd * 0.028 + g_bas.palm * 0.022) * g_bas.S
    R0_b, t0_b = grasp.guess(
        g_bas, c_bar, g_bas.palm,
        along=(0.0, -0.96, -0.28),  # hand descends slightly from outer-top so knuckles sit just outside bar
        over=(0.0, -0.28, 0.96),    # palm faces inward (+Z_basket) and slightly down over bar
        onto=(0.0, -0.009, 0.0),
    )
    bar_sdf = grasp.rod(0.0132, (-0.06, -0.009, 0.0), (0.06, -0.009, 0.0))
    g_bas.fit(
        bar_sdf,
        touch=("thumb", "index", "middle", "ring", "pinky"),
        at=dict(
            thumb=(0.034, 0.004, 0.000),
            index=(0.028, -0.014, 0.012),
            middle=(0.008, -0.014, 0.012),
            ring=(-0.012, -0.014, 0.012),
            pinky=(-0.030, -0.014, 0.012),
        ),
        near=0.005,
        start=(R0_b, t0_b),
        like=([(62, 88, 52), (66, 92, 54), (68, 90, 52), (66, 84, 48)], (10, -18, 12, 16, 8, 0.45)),
        keep=(0.035, 0.35),
        palm=0.006,
        name="bail_L",
        facing=0.55,
        relax=0.35,
        say=say,
    )
    out["bail_L"] = g_bas

    # 2. Right hand pinching apple cleanly from ABOVE (pick from tub AND lay gently onto top of basket pile!)
    #    Fingertips grip upper hemisphere (+y > +0.24) so they stop cleanly ABOVE the basket fruit pile!
    g_pinch = grasp.Grasp(rig, "R")
    c_p = (g_pinch.pad[0] * 0.5 + (g_pinch.pad[1] + g_pinch.pad[2]) * 0.25) * g_pinch.S
    R0_p, t0_p = grasp.guess(g_pinch, c_p, g_pinch.palm, (0.0, -0.52, 0.85), (0.0, -0.85, -0.52), onto=(0.0, 0.012, 0.0))
    g_pinch.fit(
        app_sdf,
        touch=("thumb", "index", "middle", "ring"),
        at=dict(
            thumb=on(0.56, 0.30, -0.74),
            index=on(0.42, 0.32, 0.85),
            middle=on(-0.16, 0.28, 0.94),
            ring=on(-0.66, 0.30, 0.68),
        ),
        near=0.004,
        start=(R0_p, t0_p),
        like=([(38, 44, 24), (36, 46, 26), (40, 50, 28), (44, 52, 28)], (20, -28, 18, 24, 14, 0.55)),
        keep=(0.035, 0.45),
        name="apple_pinch",
        facing=0.65,
        relax=0.45,
        say=say,
    )
    out["apple_pinch"] = g_pinch

    # 3. Continuous in-hand inspection grips:
    #    Start directly from g_pinch's wrist pose (zero hand-flip through the apple!),
    #    place thumb lightly on the SIDE of the apple (near equator) and roll the apple smoothly
    #    between thumb and index/middle/ring across -22 deg -> +22 deg (44 deg in-hand roll!
    #    Combined with ~45 deg wrist rotation -> ~85 deg total apple turn during 3.2-4.4 s!).
    R_ra = Rr.from_euler("zx", [np.deg2rad(-18.0), np.deg2rad(-12.0)]).as_matrix()
    g_ra = grasp.Grasp(rig, "R")
    g_ra.fit(
        app_sdf,
        touch=("thumb", "index", "middle", "ring"),
        at=dict(
            thumb=on(0.74, 0.04, -0.66),    # thumb right on the SIDE in light contact!
            index=on(0.32, 0.22, 0.90),
            middle=on(-0.24, 0.12, 0.96),
            ring=on(-0.74, 0.06, 0.66),
        ),
        near=0.0035,
        start=(R_ra @ g_pinch.R, R_ra @ g_pinch.t),
        like=([(36, 40, 22), (38, 44, 24), (44, 48, 26), (48, 50, 28)], (24, -32, 22, 26, 12, 0.55)),
        keep=(0.03, 0.35),
        name="apple_roll_a",
        facing=0.65,
        relax=0.45,
        say=say,
    )
    out["apple_roll_a"] = g_ra

    R_rb = Rr.from_euler("zy", [np.deg2rad(+26.0), np.deg2rad(+32.0)]).as_matrix()
    g_rb = grasp.Grasp(rig, "R")
    g_rb.fit(
        app_sdf,
        touch=("thumb", "index", "middle", "ring"),
        at=dict(
            thumb=tuple(R_rb @ np.array(on(0.68, -0.02, -0.72))),
            index=tuple(R_rb @ np.array(on(0.46, 0.08, 0.88))),
            middle=tuple(R_rb @ np.array(on(-0.10, 0.04, 0.98))),
            ring=tuple(R_rb @ np.array(on(-0.62, 0.10, 0.76))),
        ),
        near=0.0035,
        start=(R_rb @ g_pinch.R, R_rb @ g_pinch.t),
        like=([(46, 52, 28), (44, 52, 28), (38, 46, 26), (42, 48, 26)], (28, -36, 26, 30, 10, 0.52)),
        keep=(0.03, 0.35),
        name="apple_roll_b",
        facing=0.65,
        relax=0.45,
        say=say,
    )
    out["apple_roll_b"] = g_rb

    return out


def get_maid_grips(rig: Rig, say: bool = False) -> dict[str, grasp.Grasp]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).read_text(encoding="utf-8")
    h = hashlib.md5(src.encode("utf-8")).hexdigest()[:8]
    cf = CACHE_DIR / f"{rig.name}_browse_grips.{h}.pkl"
    if cf.exists():
        data = pickle.loads(cf.read_bytes())
        for g in data.values():
            g.rig = rig
        return data
    data = _solve_all(rig, say=say)
    for g in data.values():
        g.shape = None
        g.x = {xk: np.asarray(xv) for xk, xv in g.x.items()}
        g.rig = None
    cf.write_bytes(pickle.dumps(data))
    for g in data.values():
        g.rig = rig
    return data


if __name__ == "__main__":
    rig = Rig("maid")
    gs = get_maid_grips(rig, say=True)
    bas_m = grasp.tool_mesh("basket")
    app_m = grasp.tool_mesh("apple")
    cells = [
        ([gs["bail_L"]], bas_m, (35, 18, 0.60, 0.0, -0.05, 0.0, 26)),
        ([gs["apple_pinch"]], app_m, (35, 20, 0.34, 0.0, 0.0, 0.0, 26)),
        ([gs["apple_roll_a"]], app_m, (35, 15, 0.34, 0.0, 0.0, 0.0, 26)),
        ([gs["apple_roll_b"]], app_m, (35, 15, 0.34, 0.0, 0.0, 0.0, 26)),
    ]
    grasp.show(cells, str(ROOT / "art" / "neon" / "maid_grips_macro"), (320, 320))
    print("Updated art/neon/maid_grips_macro.png")
