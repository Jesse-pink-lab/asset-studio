# Four movements, two authors

Two authors animate the same four villagers doing the same four jobs, separately, and a third person who does not know who
made what compares the films. The aim is movement that a careful viewer believes: hands really hold things, weight is felt,
feet stay put, nothing passes through anything, nobody looks like a puppet.

Complaints about the earlier version, in the client's words: "holding things and motion and how natural everything seems so
bad", "not holding the instrument right", "holding the basket in a way that everything would have fallen", "not holding the
hammer right or not a right way of motion".

## What you deliver

One file per job: `art/build/<your clips folder>/NAME@JOB.npz` with

| key | shape | meaning |
|---|---|---|
| `R` | [T, 66, 3, 3] | world rotation of every bone away from the rest pose (bone order: `NAMES` in `art/motion/rig.py`) |
| `P` | [T, 66, 3] | world place of every bone's joint |
| `fps` | number | 60 |
| `propA_R`, `propA_t` | [T, 3, 3], [T, 3] | the first tool's rotation and origin |
| `propB_R`, `propB_t` | same | the second tool, when there is one |
| `events` | JSON text | moments the game needs, e.g. `{"hits": [0.67, 1.62]}` in seconds |

Everything is in the figure's **rest units**: feet at the origin, facing +Z, its own left is +X, Y up. Real metres = rest units
x `Rig(name).scale`. All lengths below are real metres, so divide them by the scale.

`art/motion/rig.py`: `Rig(name)` has `J` (rest joints), `fk(L, hip)` (local rotations [T, 52, 3, 3] and hip places [T, 3] to world),
`deform(R, P)` (adds the twist bones, giving the 66 needed for the file). `art/motion/perform.py: file(rig, job, L, hip, fps, props, events, out=Path(...))`
writes the file for you. `art/motion/fingers.py: put(rig, L, "L" or "R", pose, when)` closes or opens a hand; you may add poses.
`art/motion/grip.py: fist(rig, side, slide, roll, tilt)` gives the place of a handle inside the closed hand on the hand bone.
Tool frame used everywhere: origin where the hand grips, **+Y along the handle out of the thumb side, +Z the way a blow goes**.

Raw material you may use: 56 real recordings in `third_party/cmu` (`SOURCE.txt` says what each one is; `art/motion/bvh.py` reads them and
draws contact sheets; `rig.carry` puts one on our skeleton), MuJoCo and mink in `third_party/venv`, and NVIDIA Kimodo in
`third_party/kimodo` (own `.venv`, weights in `weights/`; its text encoder is not available, so use it only with keyframes).
Anything you write yourself is welcome.

## How to see it

```
third_party/venv/Scripts/python.exe art/dress.py boy --clips art/build/YOURCLIPS --out assets/dev/YOU
third_party/venv/Scripts/python.exe dev/film_job.py boy lute captures/YOU/boy_lute.mp4 --model assets/dev/YOU/boy.glb --sheet captures/YOU/boy_lute.png
```

The film shows the real character in the game's renderer from two sides, one loop each. The sets are in `dev/sets.json`; do not change them.
Watch your films, correct what you see and film again.

## The jobs

All loops close without a visible jump, 60 frames a second.

**1. `smith@hammer`, about 6.4 s.** Drawing out a glowing bar on the anvil. Anvil face 0.84 m above the feet, the work spot at x -0.03, z 0.50,
the bar 18.5 mm thick lies on the face. Right hand: hammer (`propA`), 1.2 kg head with its middle at y 0.27, striking face at z +0.055.
Left hand: tongs with the bar (`propB`), 1.1 kg, jaws near y 0.41, the bar from y 0.365 to 0.67, its hot end (y 0.60) under the hammer.
At least four full blows, 55 to 70 a minute, each lands flat on the bar at 4 to 6 m/s and rebounds; the bar is turned a quarter at least once
between blows and stays on the anvil. Events: `hits`.

**2. `boy@lute`, 8 s.** Sits on a stool (round, top 0.34 m high, 0.34 across at the front, centre x 0, z -0.02), both feet on the ground, and plays a small lute
(`propA`). Lute frame: origin on the soundboard, +Y towards the pegs, +Z out of the soundboard, away from the player. Pear-shaped bowl from y -0.13 to
0.155, 0.104 to each side, 0.10 deep behind the soundboard; neck y 0.145 to 0.375, about 0.036 wide and 0.021 deep behind z 0.003; strings at z 0.008;
bridge at y -0.072. It weighs 0.7 kg. The bowl rests on the thigh and against the body, the right forearm lies over its edge and the
fingers pluck the strings between the bridge and the rose (y -0.05 to 0.05); the left thumb is behind the neck and the fingertips press strings
(y 0.2 to 0.35) and change chord at least three times in the loop. Two plucks a second. Events: `plucks`.

**3. `maid@browse`, 8 s.** At the fruit stall. The counter's front edge is at z 0.32, its top 0.885 m high. A tub of apples stands on it with its middle at
(-0.30, 0.72), 0.5 across, rim at 1.125 m, the apples a little higher; a tub of pears at (0.30, 0.77). The basket (`propA`) hangs from its handle, origin
at the top of the handle, basket below it down to y -0.40, 0.35 across the rim at y -0.207. It weighs 3 kg and is held on the left: it must hang upright (its +Y within
8 degrees of straight up) and clear of legs and counter. With the right hand they take one apple (`propB`, origin in its middle, 6.6 cm across, +Y the stalk) from the tub, look it
over, and lay it in the basket. Before it is taken the apple lies in the tub, afterwards in the basket; the jump back at the end of the loop must
be hidden (for example by letting it settle under the other apples). Events: `pick`, `drop`.

**4. `farmer@fish`, 10 s.** Sits on the edge of a jetty. Deck top at y 0, its front edge at z +0.08, water at y -0.62; two posts stand at x -0.62 and 0.62, z 0.
Legs hang over the edge, feet clear of the water. Rod (`propA`): grip at the origin, butt at y -0.25, tip at y 2.51, z 0.144, 0.9 kg with its weight 0.55 m up from the grip. The line
runs from the tip to a float at (0.25, -0.60, 2.9), so keep the tip about 1.0 to 1.6 m above the deck and near x 0.1 to 0.35, z 2.3 to 2.75. Quiet
but alive: breathing, looking at the float, one small lift of the rod to feel the line, a shift of weight.

## What will be judged, 1 to 10 each

Grip (do hands and fingers really hold it), contact (feet, seat, tools, nothing passing through), weight (does it look as heavy as it is),
balance and posture, naturalness of timing, and whether the job itself is done right.
