# Bringing controller A into this village: what it would take

Notes only. Nothing of A is in the village yet, and nothing in its folder was changed. It waits for the owner's word (its hands and shoulders are being
repaired by its maker). A = `output/swarm-results/play-a/play-a`, read completely on 28 December 2026.

## What it is, and what I measured myself

Motion matching: 15,797 recorded frames (4.4 minutes) and their mirror image; ten times a second, and at once when the wish changes, it looks for the
recorded moment that fits the present feet, hips and the path ahead best. The old movement dies out as an offset within about a tenth of a second. A foot
that touches down is held where it is until the recording lifts it; both legs are then solved for the real ground.

`node .agents/porting/bench_a.mjs 11.2 3.25 1.62` runs its unchanged code, without a picture, along my bridge route (16 corners, 2 stops, my bridge's
curve):

| | Measured here |
|---|---|
| One person, one step | 0.1 ms (of 16.7 ms a frame) |
| Eleven people, one step | 0.9 ms, slowest 1 in 100: 2.4 ms |
| Library | 2.4 MB file, 3.4 MB more in memory, ready in 0.1 s; one for everybody |
| Beside the straight line between two stops | 4 cm typically, 95 % of the time under 16 cm |
| At a stop | 25 to 30 cm from the place, 9 degrees from the wished direction |
| Walking speed | 1.2 m/s (my walkers: 0.8 to 1.3) |

So legs and routes are no obstacle, neither in time nor in memory. The stops are: a worker's recording begins at an exact place in front of an exact thing.
Its cloth was not measured here. Its own figure for one villager, cloth and drawing together, is 2 ms a frame; eleven coats at that price do not fit into
a frame that also draws the village.

## Who would get it

Ten people walk routes: miller (sack), shopper (basket), baker (tray), monk (praying), carter2, dairywoman, farmer2, farmer3, and the two mowers on their
way home (scythe on the shoulder). The carter leads a horse and must stay with it. Children, the sweeper and everybody at a workplace keep their
recordings, as asked.

## The work, in order

1. **Copy eight files and turn them into TypeScript** (`math, skeleton, blend, library, feet, hands, controller`, later the new shoulder layer): about 45 KB
   of plain code without graphics. My rig has the same 22 joints with the same names and the same rest pose (its test villager is my farmer3), so there is
   no name table to write. It makes many small arrays every step; with ten people that should become reused memory, or the collector will be felt.
2. **Bone lengths and soles** of each person, read once from the model (`Body`). It already scales the library by leg length.
3. **Ground**: `walkHeight` for the height; the slope from two more heights beside it; the bridge and the jetty are already in `walkHeight`. A `collide` that
   gives people and the cart room by turning their path aside, in place of my `giveWay`, which pushes them sideways without a step.
4. **Routes**: `Route.move` gives a direction instead of moving the body itself. For a stop with a direction use its `goTo`, with a tighter end: closer than
   5 cm and 3 degrees before a work movement starts. Two people side by side (the pair on the bridge) need one path and a shared pace.
5. **An actor with two hands on the wheel**: while somebody walks the controller writes the bones, while they work the mixer does. Both ways need a blend: from
   the controller's pose into the first frame of the work recording, and from its last pose back (the controller can start from any shown pose).
6. **Loads**: A knows a barrel and an axe. Mine are a sack on the shoulder, a tray, a basket on the arm, folded hands, a scythe on the shoulder. The upper
   body of my present recordings would lie over the walking legs (chest upwards, small part of the chest's own swing kept), then the hands are solved to the
   thing again. Weight has to reach the legs: slower and shorter steps with the sack, which A does for its barrel only.
7. **Clothes**, the largest part. My coats have folds simulated for one recording each; with free movement that no longer fits. A hangs one cloth (36 x 10
   points, as extra bones) below the belt of farmer3's knee-long tunic. Not covered: gowns and the monk's habit to the ankle, aprons, veils, hoods, purses, wide
   sleeves. Realistic order: the men in tunics first (farmer2, farmer3, carter2, miller), the long gowns with a second set of values, sleeves and veils stay
   on the bones. Only the two or three people nearest to the camera get the moving cloth; those further away a stiff skirt on the leg bones.
8. **Everybody's own way of walking.** One library means one manner for all. Its builder can take more recordings, so each of my walkers' own takes can be added
   and preferred for that person. Loads and slow walkers need this most: the library's walkers do about 1.2 m/s, the monk and the dairywoman 0.8 to 0.9.
9. **Checks**: `dev/live.ts` and `dev/live.py` already measure the running village (feet, turning, balance, joints) and take the controller's people without a
   change. Before and after from the same camera.

What it would give back: the walking recordings and their coats, 80 MB of decoded models, are no longer needed.

One villager on one route (the owner's first step: stops, corners, bridge, slope, before and after) needs points 1 to 5 and the tunic of point 7. That is
farmer2 on the bridge route; he wears a tunic close to the one A was made for.

## What stays open

- Steps downwards have no recording of their own; the village has none on its routes, only the bridge and slopes.
- A child, or somebody with very different proportions, is untested.
- Several people at once: the legs are fine (above), the cloth is unknown.
- Licence: A's own code is free to use here. The recordings are from CMU: they may be part of a game that is sold, but the library file may not be sold as a
  product of its own. CMU asks for this line in the credits: "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with
  funding from NSF EIA-0196217."
