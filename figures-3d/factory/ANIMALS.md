# Brief: the animal station

Goal: `factory/make.py goat` turns a line of text into a living goat, and the same for every other animal. The first four steps exist and
work (picture, solid, settle, clay, photo). Missing is everything that makes it move: skeleton, skin, gaits, checks. That is this job.

## What exists

| File | What it gives you |
|---|---|
| `factory/make.py` | The front door. `KINDS["animal"]` appears as soon as `factory/animals.py` can be imported: it calls `animals.STEPS(Step)` and expects a list of steps |
| `factory/shape.py`, `studio.py`, `skin.py` | Photograph to solid; clay pictures; paint. `skin.settle` puts the solid upright in metres, `skin.bake(V, F, N, ao, order, folder, matter)` returns the light mesh (V, N, uv, F, c) and its three pictures |
| `factory/orders/goat.json` | The first order. `art/refs/obj_goat.png` is a finished reference photograph (set `"picture"` to it to save a call) |
| `art/glb.py` | `Glb.save(path, bones, parents, joints, meshes, materials, scale, animations)` writes a skinned file; `embed` adds pictures |
| `art/beasts.py` | The OLD animals, from outlines. Do not extend it. Its movement functions show which clips the game wants |
| `src/life/beasts.ts` | How the game uses them: clips `walk graze idle trot` for four-legged animals, `walk peck idle` for poultry, `swim dabble` for the duck, and a table `pace` with the ground speed of each walk |
| `factory/film.py` | Films a model from the side and the front; under a walking animal planks run past at its speed, so a sliding foot shows |

## What to build: `factory/animals.py`

1. **`bones`** (after `photo`). Find the skeleton in the solid; no hand-typed joint positions per animal.
   - Turn the animal so that it looks along +Z. The spine is the long horizontal axis; the head end is where the legs' knees bend the right way,
     where the ears or beak are, or simply the end the photograph shows on the left. Write what you decided into the ledger and let the order
     override it (`"head": "+x"`).
   - Make it straight: if the neck or head still points aside by up to 25 degrees, bend it back smoothly (solid and normals) before anything else.
   - Legs: cut the solid at a few heights below the belly, follow the four islands (two for birds) from hoof to body. Joints sit where the leg bends
     and at anatomical shares of its length. Front: shoulder, elbow, knee (carpus), fetlock, toe. Back: hip, stifle, hock, fetlock, toe.
   - Spine of at least 4 bones (rump, loin, chest, withers), neck 2 to 3, head, jaw if the mouth can be told apart, ears 1 each, tail 3.
   - Weights: heat or geodesic distance through the solid, not plain distance, so that the left leg never pulls the right one or the belly; smooth
     them; at most 4 per point.
2. **`bake`**: `skin.bake` in the rest pose, then weights for the light mesh from the nearest points of the solid.
3. **`gait`**: writes `assets/models/beasts/NAME.glb`.
   - Feet lead, body follows: plan where each hoof stands and when, then solve the legs to it (two-bone solution plus hock and fetlock rules).
     A standing hoof does not move by more than 3 mm. Hooves tilt over the toe when they leave the ground.
   - Real footfalls. Walk: left hind, left fore, right hind, right fore, a quarter of the cycle apart, each foot on the ground 60 to 65% of the
     time. Trot: diagonal pairs, about 45%, with a short flight. Stride length and pace from leg length (walk near a Froude number of 0.15 to 0.25).
   - Body: shoulders and hips rise and sink as the legs under them carry; the back bends a little; the head nods twice per stride in horse, cow and goat,
     and stays level in dog and sheep; tail and ears lag behind.
   - Standing is never still: breathing, weight moved from one hind leg to the other, an ear that turns, a tail that flicks at a fly at uneven intervals.
     Grazing: muzzle really at the ground, small bites with a tug, chewing, one step now and then. Birds: head held still in the air and thrown
     forward with every step (that is what makes a hen a hen); pecking is fast, looking up is slow.
   - Every clip loops without a jump. Heavy animals move slowly: a cow takes about 1.2 s per step cycle at a stroll, a hen about 0.5 s.
4. **`checks(job, rule)`** for `factory/checks.py`: slip of standing feet, feet below the ground, loop jump, legs that pull the belly (largest stretch of a
   triangle over all clips), size, weights that add up, muzzle height while grazing, and whatever else you find.
5. **`STEPS(Step)`** returning `[Step("bones", ...), Step("bake", ...), Step("gait", ...)]`. The gait step's facts need `model` (path from the project root) and
   `clips`: a list of `[clip, seconds to film, ground speed in m/s]`. The bake step's facts need the keys that `checks.looks` reads
   (`triangles, texture, seen, match, bright, megabytes`).
6. **`src/life/gaits.ts`**, written by the gait step: ground speed of each walk and trot, and the height, reach and view distance the game needs.
   Then make `src/life/beasts.ts` read it instead of its own table. Keep names of files and clips, so that the village keeps working.

## Order of work

First the goat until it is right, then the other four-legged animals (sheep, cow, pig, horse, dog, cat), then hen, cock, goose, duck. Write an order
file for each; describe the animal as a photographer would, an old small European landrace, not a modern show breed. Shoulder heights: sheep 0.60,
goat 0.68, pig 0.65, cow 1.15, horse 1.40, dog 0.55, cat 0.25; hen 0.35, cock 0.45, goose 0.75, duck 0.30 to the top of the head. The order field `height` is the
full height with head, as it stands in the photograph.

Film every animal, watch the film at 8 pictures a second or more, side view for the feet and front view for the legs' lines, correct, film again.
Compare with what you know from real footage. Stop when you would give 7 or more.

## Rules

- Work only inside this project folder. No commits, nothing published, no paid services, nothing installed outside `third_party`.
- Pictures: at most three Astra calls at once, and no personal names, project names or paths in any request.
- The PC is shared and short of memory (about 3 to 5 GB free): one heavy job at a time, close what you start, never stop processes you did not start.
- Do not change files of other stations without need; if a station has a fault that touches every asset (for example in `skin.py`), fix it there, say so,
  and keep the other kinds working. `art/motion/*` and `src/life/folk.ts` belong to other people.
- If an antivirus alert appears or a tool is stopped by it, stop, keep the evidence and report it. Never work around it.
- Real reference numbers and rules go into comments, one line each, so that the next animal profits.
