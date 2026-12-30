# The village: how it was made

A river village at work, made with Clay Engine 0.5.10. The mill turns, people do their jobs with real tools in their hands, animals graze, things can be picked up, thrown and broken, and the light runs from dawn to night. Everything runs locally.

Most of what you see was made by an **asset factory** that is part of this project: a few lines of text go in, a finished person, animal or object comes out. See [factory/README.md](factory/README.md).

## Open it

[README.md](README.md) says how to start the finished program and how to run the village from its source. The first picture takes roughly 15 seconds to appear while models and textures load.

## Controls

The filmed tour starts by itself. Nothing is shown on screen, so this is the full list.

| Key | What it does |
|---|---|
| `1` | Filmed tour |
| `2` | Free flight |
| `3` | Walk through the village at eye height |
| `W` `A` `S` `D` or arrows | Move. From the tour, this switches to free flight |
| `Q` / `E` | Down / up in free flight |
| `Shift` | Faster |
| Click, then mouse | Look around. `Esc` frees the mouse |
| Mouse wheel | Zoom |
| On foot: left click | Pick up what you look at, up to 2.7 m away; click again to put it down |
| On foot: right click | Throw it. Light things fly, a barrel barely moves |
| On foot: walk into things | Push them over |
| `Z` `X` `C` `V` `B` | Morning, noon, evening, dusk, night |
| `T` / `R` (hold) | Run time forward / back |
| `Space` | Let the day run by itself, or stop it |

## What moves

- **Mill:** the flume fills the buckets, the wheel turns, and the gears and millstone turn at the ratios their cogs give (40:12, then 48:10).
- **People:** villagers with 26 different looks. A smith who works bellows, fire and anvil by himself, a miller hauling sacks, market sellers and buyers, a potter, a dairywoman at her churn, a maid at the well, two mowers who really cut the corn, gardeners who hoe and pull weeds, a washerwoman at her tub, a woodcutter whose logs really split, an angler with an old fisherwoman who knows better, a lute player, a shepherd, drinkers and a storyteller at the inn, two children dancing. Most go home at night, and they come and go while you are not looking.
- **Animals:** goats, sheep and a sheepdog, a donkey, cows, pigs, hens and a cock, geese, ducks, a cat, and a horse that pulls the cart over the bridge. The cart and the walkers take turns on the bridge.
- **Loose things:** crates, barrels, sacks, baskets of fruit, pots, jugs, bread, cheese and more have weight and shape. Pots break, baskets spill, light things float down the river, split logs fall apart, and each material sounds different.
- **Air and water:** river reflections and a visible bed, chimney smoke, sparks on each hammer blow, spray, morning mist with shafts of sunlight, pollen, butterflies, falling leaves and birds.

## How people move

1. **A real person leads.** Smith, mowers, storyteller, woodcutter, washerwoman, gardener, dairywoman and lute player move like people in films who really do that work. NVIDIA GEM-X reads the movement out of the film on this PC. The sweeper follows a farmer who was recorded at work in a suit with sensors, so her shoulders, wrists and fingers live as well. Walkers, talkers, traders, drinkers and the dancing children come from motion-capture recordings.
2. **The recording stays as it is:** steps, hips, turning trunk, head, hesitations. Only the hands are guided so that they really hold the tool, and a standing foot does not slide. Nobody walks faster in the village than they were recorded.
3. **Every movement is compared with the real person.** If hips, trunk, head or feet move less or otherwise, it fails (`art/motion/alive.py`).
4. **Fingers close on the tool's real surface,** or move as in the film. Speaking mouths and brows follow the rhythm of a real storyteller's voice.
5. **One face lives, as a trial.** The storyteller at the inn has eyes that turn, lids that go with them and sixteen movements of the face taken from scanned people. He looks at whoever listens, away when he searches for words, and at you when you come close. Cost, figures and film: `art/EYES.md`. Everybody else still has a fixed gaze.
6. **Clothes are simulated for every movement** and stored as shapes, so they cost almost nothing while playing. Skirts feel legs, arms and tools; under an apron the dress has its own colour.
7. **Whoever makes a movement does not judge it.** Two other AIs get the same films and do not see each other's findings. ChatGPT 6.3 Astra is the main reviewer and goes first: it takes the films apart picture by picture and measures. Gemini 4 Neon, which watches them running, gives the second opinion. Each round starts with new reviewers who know nothing of the earlier ones. Every finding is checked against the pictures and the source film before anything is changed, and a badly moving smith is hidden among the others to see who notices.

`art/motion/HOWTO.md` explains how a film becomes a villager's job. `art/RESEARCH.md` lists what was found and tried, with links and verdicts.

## One villager made again

The farmer with the straw hat (`farmer3`) was made anew as the pattern for all others. He is **not in the village yet**: that waits for the owner.

- **Hat** sewn from one long plait of straw, like hats of the 15th and 16th century; **hair** in strands that thin out at the nape; **one skin** from forehead to fingertips; a calm face of his own.
- **Tunic** cut in four pieces, sewn, gathered under the belt and hung on him by a cloth simulation. Dirt, sweat and mud are painted once for the whole piece, the weave repeats at its real size, the stitches are really there. A linen shirt shows at neck and wrists.
- **Belt, buckle with pin, strap and pouch** are solid parts. Strap and pouch have bones of their own.

| Path | Contents |
|---|---|
| `art/hero` | The tools, one for each part; `build.py` puts him together, `LOG.md` says what each stage took |
| `assets/models/hero/farmer3.md` | One page on his form, for whoever puts cloth or movements on him |
| `assets/models/hero/farmer3.licences.md` | Where every part comes from and whether it may be sold |

```sh
third_party/venv/Scripts/python.exe art/hero/build.py farmer3                                      # the model without movements, about 15 seconds
third_party/venv/Scripts/python.exe art/hero/build.py farmer3 --out FILE.glb --moves walk rest     # with movements, the skirt simulated on each
third_party/venv/Scripts/python.exe art/hero/whole.py FILE.glb assets/models/folk/farmer3.glb      # is the file what the page on his form promises?
third_party/venv/Scripts/python.exe art/hero/belt_check.py FILE.glb                                # does the skirt stay under the belt in every movement?
third_party/venv/Scripts/python.exe dev/hero.py captures/farmer3/before_after.mp4                  # the film
```

## Files

| Path | Contents |
|---|---|
| `main.ts` | Entry point |
| `factory` | Orders, stations, checks, films and catalogue of the asset factory |
| `src/world` | Land, river, buildings, forest, meadow |
| `src/life` | People, animals, moving gear, loose things, smoke and sparks |
| `src/render` | Materials, lighting, water, mist and final picture |
| `src/camera.ts`, `src/day.ts`, `src/sound.ts` | Tour and controls, time of day, sound |
| `models`, `textures` | Clay bake scripts for buildings, trees, tools and textures |
| `art` | Python and Blender tools for people, movement, clothes, surfaces and sounds |
| `dev` | Test and picture tools |
| `assets` | Everything the game loads. Comes from `village-assets.zip` on the release page |
| `third_party` | Downloaded models, recordings, scans and Python environments. Needed to make new assets, not to play or edit the scene |

## Limits

- **Graphics card:** built for a strong desktop card. On a GeForce RTX 5070 Ti it draws about 71 pictures a second at 1920 x 1080 (65 to 79 during the first 40 seconds of the tour, with other programs running beside it; the slowest single picture took 72 ms). Shadows are drawn for every picture while somebody is near, and for every other picture when nobody is; for all pictures it would be 66, never 78. Weaker cards were not tested. It needs about 8 GB of free memory (measured while it starts) and 4 GB on the card; the first picture comes after about 15 seconds.
- **The village is full.** Clay holds at most 2,147 MB of unpacked models and pictures; the village uses 2,125. The new farmer needs about 200 MB as he is, so before he can move in he needs smaller pictures and a thinner net, or others have to give something up.
- **Clothes** are simulated beforehand for each movement. They do not react to you or to wind while playing. Hair does not move.
- **Between two walks people still move badly.** Setting off, stopping, sharp corners and turning on the spot are blends, not recordings: feet slide 28 to 38 cm, and somebody turns round on one step. Measured in the running village: `art/motion/LIVE.md`. A walking controller is to cure it (`art/motion/CONTROLLER_A.md`).
- **Collarbones, and in many movements wrists and fingers, hardly move,** because the recordings do not have them (`art/motion/alive.py` counts them). A shared shoulder layer is on its way.
- **What people do was read from single films or recordings.** Each job is one round of 2 to 33 seconds that repeats. Whoever watches one person for minutes sees the round again.
- **People** do not step out of your way or react when you take something from them. Animals do: they go round things and move aside.
- **Factory objects** read off a photograph show one true side; the others are good guesses. Built ones (`parts`) are exact all round.
- **Houses** cannot be entered, apart from the open smithy and the mill door. The rooms behind the windows are painted.

## Check results

Last run on 28 December 2026, all on this PC.

| Check | Result |
|---|---|
| `clay check` on the game and every tool | No errors |
| Controls, walls, time of day (`dev/controls.ts`) | 9 of 9 passed |
| Physics: settle, fly, break, lift, throw (`dev/physics.ts`) | 7 of 7 passed |
| Things that start inside something else (`dev/clash.ts`) | 4, none deeper than 0.5 cm |
| Snaps: heads or hips that speed up harder than people do (`art/motion/snaps.py`) | Watched, no limit set |
| Animals standing in something (`dev/herds.ts`) | 18 of 5,400 looks (0.3%) |
| Doubles standing near each other (`dev/twins.ts`) | None |
| Villagers compared with the real recording (`art/motion/alive.py`) | 61 of 61 movements |
| Feet, ankles, ends of loops (`dev/feet.py`) | 61 of 61 movements |
| Figures whole: skin and clothes there, no face without its points (`dev/sound.py`) | 21 of 21 |
| Tools that go through somebody (`dev/through.py`) | 24 movements, 27 tools. Open: the second gardener's hoe brushes her thigh (1.7 cm; her movement is next on the list to be replaced), 2.4 cm of bread in the standing baker's forearm, the miller's sack 2.2 cm at his coif |
| People getting about in the running village (`dev/live.py`) | Steady walking good, everything between two walks not: see Limits |
| Smith: 27 blows on the glowing iron | All within 2 mm, up to 6.4 m/s |
| Woodcutter: edge on the log | Within 0.1 mm, 8.4 m/s |
| Finished Windows game | Built again on 30 December from the newest source. Unpacked from its zip it started, ran 300 pictures and closed normally; most memory 8.0 GB. With less free memory it stops while loading |

## Rebuild

```sh
clay check main.ts
clay test dev/controls.ts                       # keys, walking, walls, time of day
clay test dev/physics.ts                        # things settle, fly, spill, break, can be lifted and thrown
clay test dev/clash.ts                          # anything that begins inside something else
clay test dev/twins.ts                          # two people who look the same near each other
clay bake models/inn.ts                         # any building
third_party/venv/Scripts/python.exe factory/make.py --all          # every ordered asset, only what changed
third_party/venv/Scripts/python.exe art/motion/perform.py smith@hammer   # one movement; then cloth.py, dress.py
clay build --out dist/opus-settlement
```

## Credits

See [CREDITS.md](CREDITS.md).
