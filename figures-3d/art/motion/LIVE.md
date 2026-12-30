# How people get about in the running village: measured, not from clips

28 December 2026. 240 seconds of the real village at 60 pictures a second, 43 people looked at 30 times a second, 11 of whom get about.
Film of the worst moments at normal speed, each with its number: `captures/live_worst.mp4`.
Do it again: `dev/live.ts` records, `dev/live.py --cuts 10` measures (half a minute), `dev/live_film.py` cuts the film.

## Result

| | seconds | standing foot slides | body turns, worst 5 % / most | push needed outside the soles, usually / worst 5 % |
|---|---|---|---|---|
| Steady walking | 2453 | 0.3 cm/s (nearly nothing) | 3 / 36 degrees a second | 0 / 14 cm |
| Standing | 201 | 0.3 cm/s | 1 / 14 | 0 / 5 cm |
| Setting off | 35 | **38 cm each time** (usual) | **430 / 791** | 2 / **187 cm** |
| Stopping | 31 | **28 cm each time** | 193 / 644 | 1 / 80 cm |
| Corners | 122 | 13 cm each time | 193 / 546 | 5 / 39 cm |
| Turning on the spot | 6 | 26 cm each time | 120 / 214 | 0 / 53 cm |
| Pushed aside by others | 27 | 18 cm each time | 22 / 38 | 5 / 39 cm |

"Push outside the soles" is where the ground would have to push so that a body can move like this at all. A real person keeps that point inside the shoes; 20 cm outside
means falling over, a metre and more means impossible.

**Walking itself is good. Everything between two walks is not.** The worst:

| Who, when | What |
|---|---|
| Man on the meadow road, 35, 97, 162 and 223 s | turns round by 172 degrees on **one step**, at up to 791 degrees a second. People reach 110 to 170 at their fastest ([Sensors 2014](https://mdpi.com/1424-8220/14/1/356/htm), [Sensors 2022](https://doi.org/10.3390/s22239322)) and take about four steps ([Sensors 2020](https://doi.org/10.3390/s20092518)) |
| Baker, 51, 120 and 190 s | sets off backwards: 176 degrees with two steps, feet slide 80 cm |
| Shopper, 13, 98 and 184 s | turns 120 degrees on the spot; her standing feet turn 80 degrees with her like on a turntable |
| Man over the bridge, 28 s | pushed aside by the group coming towards him, feet slide 83 cm |
| Man in front of the bridge, 197 to 199 s | changes between walking and standing seven times in two seconds: a fault in the rule who waits for the cart. **Repaired** |
| Monk, 79 and 228 s | on the chapel hill, which falls 94 cm on every metre, a standing foot is 32 cm under the ground, the other one above it. **Repaired:** he now prays at the foot of the hill |

## Measured again after the village's own faults were repaired (18:06 the same day, another 240 seconds)

| | before | now |
|---|---|---|
| Side sway of the monk | 12.1 cm | 8.4 cm |
| Side sway of the baker | 9.6 cm | 7.9 cm |
| Everybody else who walks | up to 6.9 cm | up to 7.1 cm |
| Most changes between walking and standing within two seconds | 7 (in front of the bridge) | 3 |
| Setting off, stopping, corners | 38, 28, 13 cm | 36, 25, 14 cm: unchanged, they wait for the controller |

## Checked against the report that came to me

| Said | Found in the running village |
|---|---|
| Up to 432 degrees a second at a 90 degree corner | right, and more: 791 at a reversal |
| 14 cm slide when stopping from 0.9 m/s | right for the last glide alone; with the legs fading into standing it is 28 cm |
| Feet do not adapt to slopes | right: up to 32 cm at one place, usually under 3 cm |
| One in 82 clips starts, stops or turns: none | right |
| Side sway large in farmer3, maid and monk | right for monk (12.1 cm) and baker, who is the maid (9.6 cm); farmer3 6.9 cm. Measured people: 7.0 cm at 0.7 m/s and 4.1 cm at 1.2 m/s ([Orendurff and others 2004](https://www.rehab.research.va.gov/jour/04/41/6/orendurff.html)). I had thought the monk sways because he walks slowly; that explains half of it |
| Potter and miller share one stride | right, but never seen: the potter only stands |

**Joints** stay inside what people can do everywhere. Neck turned 82 degrees once (monk, 97 s) is the only place at the limit.

## Frozen parts (the two new checks in `alive.py`)

61 movements: collarbones share less than 15 % of raising the arm in 44, wrists that hardly move in 9, fingers that hardly move in 29. The recordings themselves have no
collarbone movement at all. This waits for the shared shoulder layer.

## What cures it

Not more polishing of clips. A controller that chooses recorded starts, stops and turns and plants the feet on the real ground, which is what entry A does. What it takes to
bring it here: `CONTROLLER_A.md`. The rule at the bridge and the monk's way over the hill were the village's own faults and are repaired.
