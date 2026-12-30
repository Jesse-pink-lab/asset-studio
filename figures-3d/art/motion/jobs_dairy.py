"""Work of the dairy. Things used here were made by the factory (factory/orders): the churn stands in front, its dash is moved by two hands."""
from jobs import *
CHURN = (0.0, 0.75, 0.40)      # middle of the hole in the lid: across, up, in front (m); dev/sets.json and src/life/folk.ts put the churn there

def churn(rig, job):
    """Butter: 8 strokes in 8.8 s, about 55 a minute, 26 cm each. The dash runs through the hole in the lid; the push down comes from the trunk and
    soft knees, the lift from shoulders and back. In the middle of the loop she looks up for a moment without losing the beat."""
    S, fps, T = rig.scale, 60, 528; t = np.arange(T); n = 8; x0, y0, z0 = CHURN
    L, hip = base(rig, "18_08", 3.2, T / fps, fps, .5, 0.0, .6, cut=2.0); L = set_arm(rig, L, "L", 14, 22, 84, 30); L = set_arm(rig, L, "R", 14, 22, 84, 30); L = breathe(L, fps, 3, .8)
    p = Problem(rig, L, hip, fps, True, mass(rig)); p.pace(1.8, 1.2, 5.0, dash=4.5, head=1.6, neck=1.6)
    # The beat: down a little quicker than up, no two strokes quite the same height, a stroke slows down where the disc meets the thick cream.
    drift = .16 * np.sin(2 * np.pi * t / T) + .10 * np.sin(4 * np.pi * t / T + 1.1); ph = 2 * np.pi * n * t / T + drift; big = 1 + .09 * np.sin(2 * np.pi * t / T * 3 + .6); w = (.5 + .5 * np.cos(ph + .22 * np.sin(ph))); low, reach = .12, .26; y = low + reach * w * big; down = np.clip(-np.gradient(w) * fps / 3.2, 0, 1); down = soften(down, .05)
    sway = .012 * np.sin(2 * np.pi * t / T * 2 + .4); R0 = np.stack([frame((0.0, 1.0, -.02), (0, 0, 1.0))] * T); t0 = np.stack([np.full(T, x0) + sway * .2, y, np.full(T, z0)], 1); p.free("dash", R0, t0 / S, loose=(.05, .012), calm=1.0)
    hole = np.array([x0, y0, z0]) / S
    def through(s):      # the pole's middle passes the middle of the hole
        d = s.odir("dash", (0, 1.0, 0)); q = J(hole) - s.obj("dash", (0, 0, 0)); return q - d * jnp.sum(q * d, -1, keepdims=True)
    p.add(1 / (.003 / S) ** 2, through); p.add(1 / (.006 / S) ** 2, lambda s: s.obj("dash", (0, 0, 0))[:, 1] - J(y / S)); p.add(1 / .3 ** 2, lambda s: s.odir("dash", (0, 0, 1.0))[:, 0])
    gR, gL = grips.get(rig, "broom_R"), grips.get(rig, "broom_L"); p.grip("dash", "L", gL.R, gL.t / S + [0, .815 / S, 0], roll=True); p.grip("dash", "R", gR.R, gR.t / S + [0, .955 / S, 0], roll=True); p.load("handR", gR.tool()[1], .7); p.load("handL", gL.tool()[1], .7)
    # Trunk: leans in with the push, straightens with the lift; the hips sink a finger's breadth with every push.
    lean = 7 + 6.5 * (1 - w) + 2.0 * down; p.add(1 / .045 ** 2, lambda s: s.dir("chest2", (0, 1.0, 0))[:, 2] - J(np.sin(np.radians(lean)))); p.add(1 / .06 ** 2, lambda s: s.dir("spine", (0, 1.0, 0))[:, 2] - J(np.sin(np.radians(lean * .7)))); p.add(1 / .08 ** 2, lambda s: s.dir("chest2", (0, 0, 1.0))[:, 0] - J(.05 * np.sin(2 * np.pi * t / T)))
    p.add(1 / (.010 / S) ** 2, lambda s: s.P[:, 0, 1] - J(rig.J[0, 1] - (.014 + .012 * (1 - w)) / S)); p.add(1 / (.012 / S) ** 2, lambda s: s.P[:, 0, 0] - J(.018 * np.sin(2 * np.pi * t / T) / S))
    for k in "LR": p.add(1 / (.05 / S) ** 2, (lambda q: lambda s: hinge(s.P[:, IX["fore" + q], 1], s.P[:, IX["arm" + q], 1] - .06 / S))(k))      # elbows below the shoulders
    area = plant(p, L, hip, dict(L=(.150 / S, .045 / S, 14), R=(-.150 / S, -.055 / S, -18)))
    up = ease(t, 210, 262) * (1 - ease(t, 342, 398)); spot = np.stack([np.full(T, x0), np.full(T, y0 + .02), np.full(T, z0)], 1) * (1 - up[:, None]) + np.array([1.1, 1.45, 3.2]) * up[:, None]; gaze(p, J(spot / S), 16); wrist(p, 40)
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), .025); p.clear(skinpts(rig, ["head", "neck"], 24, .05), grasp.rod(.02, (0, .9, 0), (0, 1.22, 0)), "dash"); p.clear(skinpts(rig, ["thighL", "thighR", "shinL", "shinR"], 40, .02), grasp.rod(.15, (0, 0, z0), (0, .72, z0)))
    p.follow(arm=.10, fore=.06, hand=.04, clav=.35, head=.3, neck=.3, spine=.3, chest=.3, chest2=.3, hips=.4, thigh=.45, shin=.45, foot=.5); p.build(support=area); L, hip = p.solve(2400, .02, say=True); blend_fingers(L, [gL], np.ones((T, 1))); blend_fingers(L, [gR], np.ones((T, 1)))
    beats = [round(float(k) / fps, 3) for k in range(T) if w[k] <= w[k - 1] and w[k] < w[(k + 1) % T]]; Rd, td = thing(p, "dash"); off = np.abs((td + Rd[:, :, 1] * ((hole[1] - td[:, 1:2]) / Rd[:, 1:2, 1]))[:, [0, 2]] - hole[[0, 2]]).max() * S; print(f"   dash passes the hole within {off * 1000:.1f} mm, disc {td[:, 1].min() * S:.2f} to {td[:, 1].max() * S:.2f} m, {len(beats)} strokes"); file(rig, job, L, hip, fps, dict(propA=(Rd, td)), dict(taps=beats))
