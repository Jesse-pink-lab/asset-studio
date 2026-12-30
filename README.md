# Asset studio

Makes animated people and animals for games seen from above. One settings file per person, one command, finished pictures: eight directions, real ground shadows, and a mask so the game can dye clothes and hair.

![Movements](docs/movements.jpg)

![In a village scene](docs/village.jpg)

*The village in the second picture comes from another project. The people, animals and their shadows come from this studio.*

## Read this too
- **[GUIDE.md](GUIDE.md)**: how to make rich, immersive assets in the style you are after, and screens, sounds and moments that make players feel something. With checklists.
- **[SOURCES.md](SOURCES.md)**: everything we learned from, sorted by question. Go there when the studio doesn't get something right.
- **[figures-3d](figures-3d/README.md)**: the 3D side. A man you can walk through a harbour in the browser (GLB, Blender scene, 28 movements, exporter, the page's source) and a medieval village at work.
- Working with an AI assistant? It finds its instructions in [AGENTS.md](AGENTS.md).

## What you need
- **Blender 5.2**: https://www.blender.org/download/
- **Python 3.11 or newer**
- A graphics card helps a lot (NVIDIA was used here; AMD, Intel and Apple should work but are untested). Without one it still runs, slowly.
- About 16 GB of memory and 10 GB of free disk space. One movement can fill 0.5 to 2 GB while it is being worked on.

It was built and tested on Windows. Mac and Linux are prepared, but nobody has tried them yet.

## Start
```
python -m pip install -r requirements.txt
python setup.py
python studio/make.py labourer --only hammer
python studio/show.py labourer hammer
```
The last line writes a small film (GIF) that opens in any browser. The first figure takes a few minutes: the clothes are really simulated.

If Blender is somewhere unusual, set the variable `BLENDER` to its program file.

## Play with it
| Do this | Command |
|---|---|
| See who there is | `python studio/make.py --list` |
| Make somebody | `python studio/make.py raider` |
| Only one movement | `python studio/make.py guard --only strike` |
| Another colour of clothes | `python studio/show.py labourer hammer --dye moss` |
| An animal | `blender -b --factory-startup -P studio/animals.py -- sheep`, then `python -I studio/animals_pack.py sheep`, then `python studio/show.py animal-sheep walk` |

Colours: linen, madder, woad, ochre, moss, grey, brown, rust. Animals: ox, donkey, sheep, ram.

**A new person:** copy a file in `studio/people/recipes/`, give it a new name, change it, run `make.py` with that name.
- `body`: sex, age, muscle, weight, height, skin, hair, and shapes of the face.
- `wear`: tunic or gown (`hem`, `sleeve`, `color`, `cloth`), apron, hood, veil, cape, helmet, straw hat, beard, belt, pouch, boots.
- `walk`, `carry_walk`, `idle`: which recorded movement, or a mixture such as `{"old_fw": 0.45, "s4_slow_walk": 0.55}`. All names are in `studio/moves/moves.json`.
- `tools`: axe, sword, shield, bow, stick, for each movement.
- `clips`: walk, carry, basket, hammer, strike, shoot, idle, take, die.

**The same person with another movement:** a small file with `"from": "labourer"` and only what is different. See `raider-flee.json` or `labourer-idle.json`.

**Your own movement:** `"take"` plays a file from `assets/takes/`. Those came from NVIDIA's free model [Kimodo](https://github.com/nv-tlabs/kimodo), which turns a sentence into a movement. It is not included. `docs/more-movements.md` lists the format.

**Another camera:** copy `studio/games/village.json`, change `px` (pixels per unit), `elevation` (how steeply it looks down) and `turn`, then add `--game yourname`.

## Painting
Eleven people come with a painted surface, and that makes most of the quality. A new person works without one, but looks plainer. To paint, you need OpenAI's [codex](https://github.com/openai/codex), signed in with your own account; it uses your own allowance:
```
python studio/paint.py yourperson              makes a front and a back view: LOOK at them
python studio/paint.py yourperson --checked    you looked: fully dressed, nothing broken
python studio/paint.py yourperson --go         paints over them, one to two minutes
python studio/make.py yourperson               the pictures again, painted
```
The check in the middle is on purpose: only fully dressed figures may be sent.

## What you get
In `output/<name>/out/`:
- `<name>.webp`: all pictures on one sheet, `<name>-mask.webp`: half size, red = tunic, green = hood, veil, cape, blue = hair and beard, `<name>-shadow.webp`: the shadows.
- `<name>.json`: for each movement `frames`, `dirs`, `seconds`, `stride` (units of ground per loop), `times`, and for each picture x, y, width, height in the sheet and its place seen from the feet. Pictures are ordered by direction, then by moment.
- `rights.json`: whom to credit for this figure.

Move a walking figure by `stride / frames` for each picture and its feet will not slide.

## When something fails
- The log of each step is in `output/<name>/`, for example `hammer.log`.
- `Blender not found`: set `BLENDER`.
- Out of memory: make one person and one movement at a time (`--only`).
- To start a person from zero: `--redo`.

## Rights
Read [CREDITS.md](CREDITS.md) before you publish anything made with this. Short version: most parts are free (CC0), but the walks and the animals must be credited.
