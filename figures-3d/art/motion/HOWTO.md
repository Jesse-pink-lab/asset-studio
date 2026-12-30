# How to give a villager a job

**The real person leads.** The first villagers were computed: tool here, feet there, as little effort as possible. By every measure they were right, and they looked
dead. Now a movement is read out of a film of somebody who really does the work, or taken from a motion-capture recording, and stays as it is: steps, hips,
turning trunk, head, hesitations. Only three things are corrected, smoothly and as little as possible: the hands really hold our tool, a standing foot does not
slide, and nothing goes through the body or the ground.

## From a film to the village

```
P=third_party/venv/Scripts/python.exe; G=third_party/gemx/.venv/Scripts/python.exe

# 1. A film: one person, whole body, no cut, best with a camera that stands still. Put it into third_party/footage with its page, licence and author in SOURCES.json.
$G art/motion/watch.py scythe_b scythe_old.webm 13.4 8.4 --crop "1100:760:560:320,scale=660:-2"        # name, film, from second, how long. NVIDIA GEM-X reads the movement, 3 to 12 minutes
#    look at third_party/gemx/out/scythe_b.jpg: the skeleton must lie on the person in every picture
$P art/motion/bvh.py OUT.png dream:film_scythe_b                    # the movement as stick figures

# 2. The job: a function in art/motion/jobs_real.py and an entry in FILMS (film, from, to)
$P art/motion/perform.py farmer2@scythe                             # 10 s to 2 minutes
$P art/motion/alive.py farmer2@scythe                               # is it still the real person's movement?

# 3. Next to the real person, same moment, same side
$P dev/beside.py farmer2@scythe captures/beside/scythe.mp4          # --rough leaves out the clothes for a quick look
$P dev/film_job.py farmer2 scythe OUT.jpg --set scythe --times 0.1,0.5,0.9 "--views=10,3.6,0,.9,.2,.4;90,3.6,0,.9,.2,.4"      # only certain moments, from any side, in 5 seconds
$P dev/people_video.py mower                                        # front and side, without cuts, normal and quarter speed, with a strip of key moments: captures/people

# 4. Into the village: name it in art/motion/village.json
$P dev/dress_all.py farmer2                                         # clothes and model
$P dev/moves.py                                                     # tells the game about length, speed, blows
```

## Writing the job (copy from `scythe`, `hammer`, `chop`, `sweep`, `tell`)

- `f = Film(rig, "film_scythe_b")` or a recording, `Film(rig, "18_08")` (list in `third_party/cmu/SOURCE.txt`). It takes out the camera's trembling and levels the soles.
  `f.facing(t0, t1)`, `f.turned(angle)`, `f.floor()` (people rise and sink a little when the reader follows them about), `f.soothe(bones, t0, t1)` (where an arm was hidden).
- `f.loops(4, 9)` prints the stretches that close by themselves; `f.strides()` finds the best stretch of a walk. `L, h, go = f.stretch(t0, t1)` cuts one out and closes it.
  Long is good: the smith's round lasts 33 seconds, the storyteller speaks for 18.
- `p = Lead(rig, L, h, go)`: `trunk`, `legs`, `arms`, `clav` say how firmly each part keeps to the recording. Trunk 30 to 80, legs 5, arms 0.5 with a tool, 3 without.
  `treadmill=True` for a walk on the spot. `p.stand(f.surely())` finds out when heel and ball rest on the ground and keeps them there, no longer.
- The tool: `p.free("scythe", R0, t0, loose=(radians, rest units))` starts where the person's hands had it. `p.grip(...)` or `follow_grip(...)` for hands that slide or hold it the
  other way round. Then what the tool must do: `p.add(1 / .006 ** 2, lambda s: s.obj("scythe", tip)[:, 1] - J(height))`. Blows: `p.hit(frame, limb)`.
- `p.apart(...)` arms against the body, `p.clear(points, shape, "tool")` body against a thing, `wrist(p, 60)`.
- `L, H = p.settle(1500)`, `tell(rig, likeness(...))`, `f.fingers(L, "R")` for the fingers of the film or `hands_at_ease(...)`, then `file(rig, job, L, H, fps, props, events)`.

**A quick look without the engine:** `$P art/motion/preview.py OUT.png woman@sweep:besom --times 0,1.5,3 --views=45,-75`, a few seconds; `--near handR 0.24` goes close to a joint.

**If the tool will not go where it should, first doubt the tool.** Our scythe was 24 cm too short and the hoe was held the wrong way round; the film showed both.

## Recordings from a suit with sensors

`Film(rig, "craft:MCSWS01G01R04")` (crafts set, `third_party/crafts`) and `Film(rig, "hold:NAME")` (HOLD, `third_party/hold`) have what films and CMU lack: collarbones, wrists, in the
crafts set every finger. How somebody moves is right in them. **How somebody rests is not:** a suit does not know when a wrist is straight, how deep a back is bent or what an arm leans on.
What the sweeper taught:

- **Look for a photograph of the same person at the same work** (the makers' paper has some) and put the figure next to it from the same side. It settled in a minute what no number had.
- **Compare all takes before choosing one** (`.agents/sweep/compare_takes.py`: speed of hips, trunk, head and hands, steps, strokes). The first take used for the sweeper was the calmest of nine,
  every number of it was right, and a judge who did not know which was which liked the old sweeper better: nothing showed what held her up, and the body hardly worked.
- **Whoever works looks at the work.** `heed(rig, L, h, aim)` turns the face to where the tool is and rolls the head back towards level. In a deep stoop a glance to the side tips the eyes by 60 degrees
  and more; that is how a neck works, and on a figure it looks broken.
- `f.slower(1.1)`: when our tool is longer than the recorded person's, its end flies faster and the arm seems to outrun the body. Slower is allowed, faster never.
- **A recording may be cut.** `f.leave_out(4.5, 4.8, 8.45, 8.75)` takes out what does not suit (he swept far behind himself, palm up, neck askew) and finds the two moments that fit best;
  5 to 8 degrees a joint flow into one another unseen.
- **What carries the weight must be seen.** A forearm on the knee under a dark gown is correct and invisible. A palm on the knee with the elbow out is read at once. `propped(...)` lays a hand on a
  bent knee and keeps it there; the elbow gives and stretches by itself.
- **A joint that does not move for twelve seconds is resting on something.** The farmer's elbow stayed at 102 degrees, give or take 2.5: braced on the knee. The suit had it ten centimetres beside it.
- **An idle hand shows the suit's error.** It was on record as bent back by 33 degrees and sideways by 54, which no wrist can do. `straighten(...)` puts the middle right and leaves the movement.
- `deeper(rig, L, h, pelvis, upper)`: our spine stands further back than the suit's stick figure; in a stoop the shoulders were nine centimetres too high. `stoop(P)` measures it.
- `suit_zero(...)` for a hand with a shaft in it: one constant turn that lets the shaft reach the ground and keeps the wrist near its comfortable middle. A limit alone is not enough; the
  first try stayed inside it and held the wrist bent back by 47 degrees all day.
- **Close the round where hand and body fit themselves** (`.agents/sweep/ends.py` lists the best starts and ends). `stretch` blends the end into what came before the beginning, however far apart
  the two are; from 30 cm apart it made the fastest movement of the whole round, right at the seam, and a judge called it a snap.
- **A fist needs its fingers side by side:** `g.fit(..., together=.019)`. Every pad lay on the wood within half a millimetre, and the hand still looked open, because there was a finger's breadth of
  air between them. Two judges said so before it was looked at.
- Measure the tool before closing a fist round it. The bundle of twigs was 37 mm thick, the grip had been made for 30, and the fingers sat 5 mm deep in the wood.
- `python output/movement-check/arms.py PROJECT` (in the main repository) tells whether the collarbones live. A share of a raise says nothing for somebody who works with hanging arms.

**An arm that folds up** for a few pictures although every joint is right: the twist bones. `rig.deform` spreads an arm's turning over its skin, and the angle must be taken the short way
round and followed through time (`rig.turning`). It was not, in six movements, and only a judge saw it. `alive.py` now fails when a twist bone jumps.

## What is checked

`alive.py` compares every clip with its recording: hips, trunk, head and feet must move about as much (0.7 to 1.5 times), and the trunk may not be bent more than
26 degrees away. It also lists what recordings leave frozen: a collarbone that takes less than 15 percent of an arm raise (with people it is about a third;
the CMU conversion never turns it at all), wrists under 3 degrees and free fingers under 5. `dev/live.ts` and `dev/live.py` watch people in the running village: setting off, stopping, corners, slopes. `dev/feet.py` looks for feet that stand on their edge, ankles bent further than an ankle can, and loops that jump at their seam. `check.py` looks for sliding feet, trembling and flicks. Then a reviewer who did not make it watches the villager next to the real person.

**Look from behind too.** One camera cannot tell how far away a hand is. The sweeper's free hand hung in the air above her back; from the side of the film nobody
could see it. What obviously rests on something is laid there with `p.add(...)`.

**What the film cuts off or hides, somebody has to decide.** The reader guesses hands that leave the picture and feet behind a block. Then the frame itself says
more than the guess: how steep the axe stands, how high the blade is, that a foot is planted. `table(...)` writes such things down against the time from the blow,
`rooted(...)` plants a foot, `bow(...)` bends somebody deeper who disappears below the edge. Look at the film frame by frame before believing a number.

**What one camera gets wrong again and again:** necks. The reader pushes them 15 to 35 degrees too far forward while the face looks the right way. `Film.nape` gives the neck
half of the bend between chest and head, as real necks have it, for every film.

**Loads.** Choose the recording for the load: a sack wants somebody who sways, not somebody who strolls (`.agents/walks29.py` prints chest sway, bounce and arm swing of every
recorded walk). A load answers each step a little later and further than the body (`lagging` in `jobs_walk.py`). The hand carries from below or closes round the thing.

**Hands without recorded fingers** are half closed at rest and open loosely when they come up to say something, each finger a little differently (`hands_at_ease`). A flat hand with
spread fingers looks like a paddle. Fingers lie side by side with `together(...)`.

**Two people:** look at what really touches in the recording. The dancing children linked elbows; made to hold hands they looked like puppets. `dev/pair.ts` films two together.

**Everybody borrows from somebody else.** Three villagers once argued with the very same gestures, two of them at the same market, and every reviewer had missed it. `STANDING` and `WALKERS` in
`jobs_real.py` say who has whose movement; give nobody a stretch that is already taken. `.agents/speakers.py` finds people who talk with their hands, `.agents/calm_stand.py` people who stand
quietly, `.agents/stretches.py` even stretches of a walk. The "Alaskan vacation" takes (CMU subjects 26 to 32) are stories told with the hands.

**Eyes go where the hands work.** Head and neck keep to the recording as firmly as the trunk does. Where the recorded person had nothing to look at, say so:
`p.follow(neck=6, head=3)` and a strong `gaze(...)`; otherwise somebody picks apples and looks at the sky.

**What one camera in front cannot see is how far ahead a tool works.** Read from the hands alone, the hoe's blade slid away from the gardener. Its way over the ground is written down (`way_` in `hoe`):
it strikes ahead and is drawn towards the feet.

**Letting go.** A demand that is faded out in a straight line holds until its last hundredth and then everything jumps (the smith's hot iron flew up at 3.5 m/s). `letting_go(x, tight)` loosens it evenly.

**A blow is a fall.** Read from the fist alone, hammer and axe were fastest two or three pictures before they hit and then braked, and the axe reached the log from the side. Now the last tenth of a
second is written down: evenly faster until the blow, from above, over the middle (`fall_` in `hammer`, `drop` in `chop`). Afterwards the tool comes up slower than it went down.

**Watch somebody who really does it.** The first mower came from a teacher who showed the stroke without grass, and it looked like a dance: equally hard both ways, blade behind his heels. Somebody
who cuts real grass is quick one way, slow on the way back, and turns the hips. What the camera cannot tell (how far ahead the hands are) is taken from how the work is done: the trunk carries the
scythe, its blade starts beside the mower with the tip ahead and ends in front of him to the left.

**Knees.** The converted CMU recordings of several people never straighten a knee; everybody who waited stood with both bent by 25 degrees. `Film.unbend` measures the surplus where the leg ought to be
nearly straight and takes it off. `.agents/knees.py` lists all villagers; somebody at ease has 5 to 12.

**A foot stands when it lies on the ground.** Some recordings let it slide on for half a step after it has landed (104_19: 7 cm). `p.stand(..., low=.017)` holds whatever is that low.
`.agents/slip3.py` measures it for walkers; 2 cm and less is good.

**A handle that is not in the tool's axis** needs `p.grip(..., roll=True, about=place)`, or the hand circles round the wrong line and never touches the wood.

**Feet must be seen.** Gowns that reach the ground make a walker glide, however well the steps are recorded. `tucked_up` in `art/wardrobe.py` slides the skirt up to the hem that `WEAR` asks for.

**In the game nobody walks faster than recorded** (at most a tenth, `roam` in `src/life/folk.ts`). At 1.7 times the pace the legs whirl.

## Clothes

`cloth.py` simulates every garment on the moving body and keeps the result, so nothing is computed twice. Two checks:

```
$P art/motion/skirts.py                  # do both legs stand inside the skirt, in every movement?
$P art/motion/skirts.py --through        # does the dress show through veil, hood or apron?
```

Which cloth feels which arms and tools is in `FEEL`: when an arm gets a new job, look there first (the sweeper's hand went through her apron because the cloth only knew the other arm).
`TUCKED` gathers the apron up into the belt and ties the veil up short for work in a deep bend, as people do; hanging down, the veil hid face and shoulders. `LONG` gives a long movement two full rounds of warming up; with the usual 200 pictures the cloth can lie one way where the
loop begins and another way where it ends, and then it jumps at the seam. Laying an apron on the finished skirt was tried and is worse: it follows the skirt down into every fold.
`$P dev/sound.py` says in a second whether every figure is whole (skin and clothes there, no face without its points). `art/under.py` paints the dress in its own colour where another garment lay on it in the photographs.
Who bends deeply is dressed standing up first and then bends (`rising` in `cloth.py`), and veils are always laid on that way. If a check fails, `boil` does this by itself.
What still comes through a hood, wimple or veil in the deepest bend is measured over all movements when the villager is put together and moved inwards there; the neckline and neck under a wimple, which nobody can ever see, are left out (`sticks_out` and `veiled` in `art/dress.py`). To see layers in loud colours: `.agents/colour_layers.py NAME`.

Wide sleeves are bells that hang close beside the hips when the arms are down; what hung there was tied to the trunk and stayed behind at the belt like a torn rag when the monk folded his
hands. `sleeves` in `cloth.py` (list `WIDE`) gives everything that hangs together with the cuff to the arm and lets it fall freely.

One cloth in two hands is one thing, not two: the wet linen (`wetlinen` in `models/hand.ts`) is gathered in both fists, its frame runs from fist to fist and it is stretched to their distance.

Believe the film before your own eyes: when the smith's arm at the bellows looked wrong, a rule of mine had bent it away from what the film had read correctly. Compare hand and elbow heights with `Film` first, then change something.
How many shapes a movement may use is in `LIVELY`; `dev/budget.py` says how much room the game has left.

## No film to be had

`dream.py` asks NVIDIA Kimodo for a movement in words; `Film(rig, "dream:crank_2")` uses it like a recording. The maid at the well is made that way. Real people are better.

---

# The older way: solving a movement

Still used for what the hands do on strings, handles and loads, and where nothing real is at hand.

You describe what must be true: where the tool is when, what the hands hold, where the feet stand, what the eyes look at. The solver bends a real
recording until all of it holds at once, with every limb and tool at its real weight, the body in balance, joints inside human limits, and no more
effort than a person would spend. Then cloth is simulated on top. Every job is one function `def NAME(rig, job)` in `art/motion/jobs.py` or in your own `art/motion/jobs_YOURS.py` (start it
with `from jobs import *`); `perform.py` finds it by name. New grips go into `grips.MORE`.

## The loop

```
P=third_party/venv/Scripts/python.exe
$P art/motion/perform.py carter@chop              # solve, 20 to 110 s, writes art/build/clips/carter@chop.npz
$P art/motion/check.py carter@chop                # measure it
$P art/motion/cloth.py carter                     # clothes for all movements of this villager, about a minute per movement (do this last)
$P art/dress.py carter                            # puts model, movements and cloth together: assets/models/folk/carter.glb
$P dev/film_job.py carter chop captures/motion/carter_chop.mp4 --sheet captures/motion/carter_chop.png     # both views, one loop each
$P dev/review_cut.py captures/motion/carter_chop.mp4 captures/motion/carter_chop_r                          # with the time written in, and ten times slower
```

The sets (blocks, props, cameras) are in `dev/sets.json`. If a set has no tool, leave out propA. Real numbers for each job are in `FACTS.md`.

## The parts of a job (copy from `hammer`, `lute`, `browse`, `fish`)

- `L, hip = base(rig, "18_08", 3.2, secs, fps, spine, turn, tilt, cut=2)`: a stretch of a recording as a closed loop, facing +Z over the origin. `spine` scales
  the stoop, `turn` faces it another way (radians), `cut` smooths (Hz). `third_party/cmu/SOURCE.txt` lists the recordings; `18_08` and `19_08` are calm talking,
  `14_31` from 4.2 s is calm sitting. `bvh.py OUT.png 80_71:0:6` draws contact sheets. Movements made from words by NVIDIA Kimodo are in `art/build/dreams`
  (`NAME_0.npz` to `_3`, 30 frames a second): use `base(rig, "dream:sweep_1", 1.0, ...)`. Make new ones with `dream.py`.
- `set_arm(rig, L, "L", out, forward, bend, inward)` in degrees: a plain arm to start from. `breathe`, `bend`, `seat` (sits the body on a height) help too.
- `p = Problem(rig, L, hip, fps, True, mass(rig))`, then `p.pace(trunk, legs, arms, hand=10, basket=2)`: how fast each part may change, in Hz. Trunk 1.5 to 3, legs 1 to 2,
  arms 4 to 9. **If something twitches, lower its pace.**
- Holding: `g = grips.get(rig, "axe_R")` finds how this hand closes round this handle (list in `grips.py`; look at one with `python art/motion/grips.py OUT NAME@axe_R`).
  A tool fixed in one hand: `R, t = g.tool(); p.hold("axe", "handR", R, t, [((0, .7 / S, 0), 1.6)])` with its weights in kg. A thing with a place of its own (two hands on it,
  or it rests on something): `p.free("broom", R0, t0, loose=(radians, rest units))` and `p.grip("broom", "R", g.R, g.t / S, roll=True)`; add `[0, y / S, 0]` to the place to hold it
  further up, one place per frame [T, 3] to let the hand slide. `roll=True` leaves the hand free to turn round the handle. `p.load(bone, offset, kg)` is weight carried there.
- Wishes: `p.add(1 / .003 ** 2, lambda s: s.obj("broom", tip) - J(place), when)`: a residual, its weight one over the error you accept, squared (rest units), and a weight per frame. `s.at(bone,
  offset)`, `s.dir(bone, v)`, `s.tool`, `s.tdir`, `s.obj`, `s.odir`. Between moments leave things free: the physics fills in the timing.
- `p.hit(frame)` at every blow allows a sudden stop there. `plant(p, L, hip, dict(L=(x, z, turn), R=...))` keeps feet down. `gaze(p, place or function, cone)`. `upright(p, w, lean)`. `wrist(p, 40)`.
- Not through each other: `p.apart(skinpts(rig, ["foreR", "handR"], 24), gap)` arms against trunk; `p.clear(points, shape, "broom" or None, gap)` body against a thing or the set
  (shapes in `grasp.py`: rod, box, sphere, oval, union); `closest(p, points, shape, name)` makes them just touch.
- `p.build(support=area)`, `L, hip = p.solve(2400, .02, say=True)`: `say` prints the demands that are met worst with their line number. A cost that stays above about 15 means two
  demands contradict each other, most often a place out of reach. Work out the reach first: arm lengths and joint heights are printed by `Rig(name).J * scale`.
- Afterwards: `blend_fingers(L, [grip, looser], weights)`, then `file(rig, job, L, hip, fps, dict(propA=thing(p, "broom")), dict(hits=[seconds]))`. `carried(...)` is for tools held with `hold`.

All lengths in the solver are rest units: real metres divided by `S = rig.scale`. Feet at the origin, facing +Z, the figure's left is +X.

## Faces that live (one villager so far: the storyteller)

- `art/codes.py` makes sixteen movements of a face from GNM's own scanned expressions; `art/face.py` puts them, turning eyeballs, teeth, a wet film and the shade under the lids into the file: `art/dress.py farmer2 --alive`. `src/life/gaze.ts` moves the eyes, `src/life/mien.ts` the rest. Close-up on a plain stage: `dev/face.ts`; in the village: `dev/face_village.ts`.
- **The eyes hold on to a point in the world,** not to a direction in the head. Then every movement of the recorded body is taken back by the eyes without a rule for it, and that alone makes half of the life.
- The edge of the lids has to come from the model's own topology (where skin turns into the pocket behind it). Found by distance from the eyeball it covered only the middle of the eye, and the corners stayed behind.
- A lid that looks up has to go with the eye almost fully. At rest these faces had the upper lid over the middle of the pupil; nobody noticed while the eyes stared ahead.
- Paint no light into an eye that turns: the old picture had a highlight and the lid's shadow in it. Shade belongs to the lids, shine to a film over the ball.
- People who speak look at somebody when a sentence ends and away when one begins. The pauses of the real voice say when.
- What the eyes choose has to lie near where the recorded head already points, otherwise they look out of the corners all the time and the man seems shifty.
- Record to a new file name: `--capture-video` does not overwrite, and an old film was once taken for the new one.
- **The engine holds 2 GB of decoded files.** `dev/budget.py` says about 190 MB less than the engine counts. One more copy of a person was too much.

## Tools through people

`dev/through.py` says how deep a tool lies in a body and how far its shaft runs inside clothes. Test a check with a fault put in on purpose before believing it: `SHIFT=-0.38` moves every tool into the body. A judge once named an axe through a hood as the worst fault of all; it hung behind the man's far shoulder and touched nothing.

## Who reviews

**First look whether the film itself is sound:** `$P dev/stutter.py FILM.mp4`. For four rounds shadows were drawn for every other picture; people moved smoothly, their shadows jumped beside them, and
the judges called the people jerky. Measure the camera before you repair the actor.

Astra first, as the main reviewer; Neon second. Both blind, one after the other, never beside a heavy job, a new thread for every round. If they disagree, Astra's measurements count
more; what decides between them is the picture itself. So far, checked against the frames: Astra was wrong once in two rounds, Neon in more than half of what it called broken, but
Neon saw things in motion that Astra had missed (cloth through a tub, a mower's high kick).
