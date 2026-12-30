# 3D figures: the rescuer and the village

The 3D side of the studio: a man you can walk through a harbour in the browser, a medieval village at work, and everything they were made with.

![The rescuer in the harbour](crew/review/harbour/view_1_sun.jpg)

![The village in the evening](docs/pictures/01-overview-evening.jpg)

## What you are probably looking for

| You want | Take | Good to know |
|---|---|---|
| **The man as an open 3D file** | [`rescuer/rescuer.glb`](rescuer/rescuer.glb) (67 MB) | 65 joints, 23 separate parts (hood, sleeves, vest, pack, trousers, boots, straps, radio ...), 16 movements of the face, 28 movements of the body. For Blender, Unity, Unreal, Godot, three.js |
| **The man in Blender** | [`rescuer/rescuer.blend`](rescuer/rescuer.blend) (87 MB) | Blender 5.2. Every garment is an object of its own, every movement an action. Press Space and he walks. The text "READ ME" inside explains the rest |
| **The motion library** | in both files, [list below](#the-28-movements) | 13 minutes. The page keeps the same recordings in `crew/play/assets/moves.bin`; `crew/play/src/walk/library.js` reads them |
| **The exporter** | [`crew/export.py`](crew/export.py), [how to run it](#run-the-exporter) | Puts the man together from his parts and writes the GLB |
| **The 3D viewer** | [`crew/play`](crew/play), [how to build it](#build-the-page) | The page itself: walking, face, eyes, water, harbour, sound. Makes one HTML file |

There never was an older Blender scene than this one: the man was made by scripts, not in Blender. `rescuer.blend` is made from the finished model by [`crew/blend.py`](crew/blend.py). Under his clothes there is no body, only head, hands and forearms.

## Just try it

| What | Download | How to start |
|---|---|---|
| **The rescuer** | [`rescuer.html`](https://github.com/Jesse-pink-lab/asset-studio/releases/download/figures-3d-1/rescuer.html) (108 MB) | Double-click it. It opens in the browser and needs no internet |
| **The village** | [`village-windows.zip`](https://github.com/Jesse-pink-lab/asset-studio/releases/download/figures-3d-1/village-windows.zip) (794 MB) | Unpack it, then start `opus-settlement.exe`. Windows only, needs about 8 GB of free memory |
| Only watch | [`rescuer-film.mp4`](https://github.com/Jesse-pink-lab/asset-studio/releases/download/figures-3d-1/rescuer-film.mp4) (81 MB), [`village-tour.mp4`](https://github.com/Jesse-pink-lab/asset-studio/releases/download/figures-3d-1/village-tour.mp4) (249 MB) | Any video player |

Both need a real graphics card. They were only ever tried on one computer: Windows 11, GeForce RTX 5070 Ti, Chrome.

The village program is not signed, so Windows may say that it does not know who made it. Whether you start it is up to you. You can also run the village from its source, see below.

**Rescuer:** walk `W` `A` `S` `D` or arrows, run with `Shift`. Drag to look round, mouse wheel for nearer or farther. `C` close-up, `Q` greet, `E` radio, `1` `2` `3` fixed views, `M` sound, `H` help.

**Village:** it shows no text, so keep this. `1` filmed tour, `2` free flight, `3` walk. Move with `W` `A` `S` `D`, faster with `Shift`. Click, then use the mouse to look around; `Esc` frees it. `Q` `E` down and up in flight. On foot: left click picks up or puts down, right click throws. `Z` `X` `C` `V` `B` morning, noon, evening, dusk, night. Hold `T` or `R` to run time forward or back.

## Build the page

You need [Node.js](https://nodejs.org) 20.11 or newer. Nothing else.

```sh
cd figures-3d/crew/play
npm ci
node tools/build.mjs
```

That writes `crew/play/dist/index.html`, the same file as `rescuer.html`. Good places to start:

| File | What it does |
|---|---|
| `crew/play/src/man.js`, `stuff.js` | The man: his parts, his cloth, his skin, his eyes |
| `crew/play/src/motion.js`, `walk/` | How he moves: finds the recorded moment that fits, keeps the feet on the ground |
| `crew/play/src/harbour.js`, `light.js`, `water/` | Where every board, stone and boat lies; sun and sky; the water |
| `crew/play/src/life.js` | Eyes, lids, smile |
| `crew/play/src/sound.js` | Steps, water, gulls, radio |

`node tools/keys.mjs` presses all the keys in a hidden Chrome and says what broke. If Chrome is not in its usual place, set the variable `CHROME` to its program file.

## Run the exporter

You need Python 3.12 (made and tested on Windows). Download [`exporter.zip`](https://github.com/Jesse-pink-lab/asset-studio/releases/download/figures-3d-1/exporter.zip) (182 MB: his fitted clothes, straps and painted surfaces) and unpack it into the folder `figures-3d`. Then, in that folder:

```sh
python -m pip install -r crew/requirements.txt
python crew/get_gnm.py              # Google's model of head and body, 134 MB, straight from Google
python crew/man.py                  # his body from it, 20 seconds
python crew/export.py               # the model for the page, 1 minute   -> crew/play/assets/rescuer.glb
python crew/export.py --master      # the model for other programs       -> crew/play/dist/rescuer.glb
cd crew/play
npm ci
node tools/moves.mjs                # with all movements                 -> crew/play/dist/rescuer-moves.glb
```

The last file is `rescuer/rescuer.glb`. Done exactly like this from a fresh download, with a new Python, every one of these files came out the same, byte for byte. The Blender scene from it: `blender -b --factory-startup -P crew/blend.py -- crew/play/dist/rescuer-moves.glb rescuer.blend`.

| To change | Look in |
|---|---|
| The parts and how they hang on the bones | `crew/export.py`, `crew/rig.py` |
| Straps, buckles, stitches | `crew/straps.py`, `crew/gear.ts` |
| Colours of the hard parts | `crew/colours.py` |
| Cloth, skin and boots as pictures | `crew/build/*.png`, then `python crew/export.py --pictures` |

The step before that, making and fitting his clothes from pictures (`crew/fit.py`, `bake.py`, `skin.py` ...), needs TripoSG and an NVIDIA card as well. [How he was made](crew/README.md) describes it.

## The 28 movements

30 pictures a second. Each begins at the middle of the scene, looking forward, and carries him along; the hips hold the way he goes.

| Name | What |
|---|---|
| `play_stand`, `play_walk`, `play_run`, `play_greet`, `play_radio` | As the page makes him move: hands clear of the vest, feet on the ground. Take these first |
| `rec_walk_002` to `rec_walk_007` | Walking about, half a minute each |
| `rec_walk_speeds_001`, `rec_walk_jog_001` | Two minutes each: slow, fast, walking into jogging and back |
| `rec_jog_*` (5), `rec_mixed_smooth_u4_000`, `rec_mixed_sharp_u4_000` | Jogging; wide and sharp turns |
| `rec_stand_1` to `rec_stand_8` | Standing, small shifts of weight |

`rec_*` are recordings of real people (HOLD, CC BY 4.0) on his skeleton, as they are: hands may brush the vest.

## The village: change it yourself

1. Install [Clay Engine](https://clayengine.com). It is free and wants an account. The village was built with version 0.5.10.
2. Download [`village-assets.zip`](https://github.com/Jesse-pink-lab/asset-studio/releases/download/figures-3d-1/village-assets.zip) (700 MB) and unpack it into `figures-3d`, so that the folder `assets` lies beside `main.ts`. The villagers are in `assets/models/folk`, each a GLB with its movements.
3. Run `clay run` in this folder. Edits to `.ts` files show while it runs.

`src/world` is the land and the houses, `src/life` the people, animals and loose things, `src/render` light, water and mist.

## New people, animals and things

`factory` turns a sentence into a finished asset; `art` makes people, clothes and movements. This is here to read and to borrow from. It does not run right after download, because it needs other people's models that you have to fetch yourself:

| Needed | For | Put it in |
|---|---|---|
| Python 3.12 with numpy, scipy, numba, trimesh, pillow, opencv-python, manifold3d, xatlas, fast_simplification, scikit-image, jax, mujoco, mink | everything | |
| [GNM](https://github.com/google/GNM) head and body | every person | `python crew/get_gnm.py` fetches it |
| [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | picture to solid | `third_party/triposg`, own Python in `third_party/shape3d/.venv` |
| [GEM-X](https://github.com/NVlabs/GEM-X) | film to movement | `third_party/gemx` |
| [Kimodo](https://github.com/nv-tlabs/kimodo) | words to movement | `third_party/kimodo` |
| [HOLD](https://github.com/rai-opensource/hold), [CMU](http://mocap.cs.cmu.edu), [Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) | recorded movement | `third_party/hold`, `third_party/cmu`, `third_party/rocketbox` |
| [Blender](https://www.blender.org) 5.2, an NVIDIA card, ChatGPT through the Codex program | pictures | |

[`workshop.zip`](https://github.com/Jesse-pink-lab/asset-studio/releases/download/figures-3d-1/workshop.zip) (530 MB) holds the pictures, fitted heads, cloth surfaces and sound recordings these tools start from. Unpack it into `figures-3d` too. With it and `ffmpeg`, `python crew/sound/make.py` makes all the sounds of the rescuer again.

## What is where

| Folder | Contents |
|---|---|
| `rescuer` | The man, ready to use |
| `crew` | How he was made: exporter, tools, page. [The whole story](crew/README.md) |
| `src`, `models`, `textures`, `main.ts` | The village. [How it was made](VILLAGE.md) |
| `factory` | The asset factory. [How it works](factory/README.md). `factory/catalog/index.html` shows every asset |
| `art` | People, clothes, movement, surfaces, sounds. [From a film to a villager's job](art/motion/HOWTO.md), [what we found and tried](art/RESEARCH.md) |
| `dev` | Test and picture tools for the village |
| `LICENSES`, [`CREDITS.md`](CREDITS.md) | Whose work is in here, and what you have to do when you use it |

## What is not in here

| Left out | Why | Where to get it |
|---|---|---|
| Google's GNM, TripoSG, GEM-X, Kimodo and their weights | Other people's work, large, better fetched fresh | links above |
| The films the villagers' movements were read from | They show real people | listed in [`CREDITS.md`](CREDITS.md) |
| The picture the man was made after | It belongs to the owner | not needed for anything here |
| The factory's half-finished steps (1.8 GB) | The tools make them again | |

## Before you pass it on

Playing and changing is fine. Before you publish or sell something made from this, read [`CREDITS.md`](CREDITS.md): some parts want their makers named, and four of the villagers' movements may only be passed on under the same licence.
