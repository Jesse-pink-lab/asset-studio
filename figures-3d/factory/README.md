# Asset factory

One sentence goes in, a finished asset comes out: a thing you can throw, a person who works, an animal that walks.

```sh
P=third_party/venv/Scripts/python.exe
$P factory/new.py "a wooden bird cage for a songbird that hangs under the eaves"     # writes the order and makes it
$P factory/new.py "old fisherwoman, thin, blue headscarf" --only-order               # only the order, to read it first
$P factory/new.py --rebuild chest  # an order that failed as a photograph is written again as a list of parts
$P factory/make.py jug             # make what factory/orders/jug.json asks for
$P factory/kit.py wheelbarrow      # shows a list of parts as grey clay and says what does not fit
$P factory/make.py --all           # everything new or changed
$P factory/make.py --status        # what stands where, checks and marks
$P factory/make.py jug --brief     # the question for the reviewer
$P factory/catalog.py              # factory/catalog/index.html with pictures, checks and marks
$P dev/budget.py                   # how much of the engine's 2 GB the game uses
$P dev/feet.py                     # feet, ankles and loop ends of every movement
$P dev/tools.py                    # does every tool fit the hands it was made for
```

Every step remembers what it was made from. Change one line of an order and only what depends on it is made again.

## An order

`new.py` writes it for you. By hand it looks like this, `factory/orders/jug.json`:

```json
{
  "kind": "object",
  "what": "a green-glazed baluster jug of coarse medieval pottery, about 30 centimetres tall, with a pinched spout, a ribbed strap handle ...",
  "height": 0.30,
  "matter": "clay",
  "weight": 1.9,
  "triangles": 5000
}
```

| Line | Meaning |
|---|---|
| `kind` | `object`, `animal`, `person` or `movement` |
| `what` | What a photographer would be told. Name the parts and how many there are, the material, the wear, the size |
| `height`, `width`, `depth` or `longest` | One real measure in metres |
| `matter` | What it is made of (`factory/matter.py`): sets shine, friction, sound, whether it floats or breaks |
| `weight` | Kilograms. Checked against size and material |
| `triangles` | Budget. 2,000 to 5,000 for something small, 20,000 for a basket of single fruits |
| `stands`: false | It lies or hangs and need not stand by itself |
| `hollow`: true | Somebody can look into it: it is also photographed at a slant from above |
| `dense`: true or a share such as 0.13 | Hay, straw, heaps: closes the holes the generator leaves. Not for leaves |
| `picture` | Use this photograph instead of a new one |
| `turn` | Degrees to turn it, if the front came out wrong |
| `box`: [x, y, z] | All three measures, for a thing that has to fit something |
| `like`: `file.glb#tool` | Takes the place of an older tool: same size, same origin, same thickness of handle, so that hands fitted to the old one still fit |
| `model`: `file.glb#tool` | Keeps our own shape and only gets a photographed surface |
| `grade` | Last correction of the paint: `{"hue": [5, 85], "chroma": 0.74, "light": 0.8, "turn": 10}` made the horse brown |
| `ears` | Animals: degrees by which the ears hang lower than in the photograph |

### Two ways to a shape

**Off a photograph**, for everything solid or soft: pots, sacks, loaves, saddles, shoes, animals. The generator reads the solid out of the picture.

**From parts**, for everything joined from thin or repeated pieces: wickerwork, cages, spoked wheels, ladders, carts, crates, baskets full of single fruits.
No photograph shows how bars run on behind each other, so the generator guesses; the first bird cage came back with six bars instead of nine, the spinning
wheel with a cord in pieces. Such an order carries `parts`, and `kit.py` builds exactly those:

```json
"parts": [
  {"board": [0.24, 0.02, 0.24], "at": [0, 0.01, 0]},
  {"rod": [[-0.08, 0.012, 0.106], [-0.08, 0.326, 0.106]], "d": 0.008, "times": 9, "step": [0.02, 0, 0], "of": "ash"},
  {"basket": [0.37, 0.48], "high": 0.23, "full": true},
  {"heap": "apple", "at": [0, 0.19, 0], "across": 0.47, "size": [0.054, 0.068], "high": 0.09, "leaves": 6}
]
```

There are rods, cords, belts, lashings, boards and turned pieces with holes, hoops, wickerwork, heaps of other assets and leaves; the full list with every option stands at
the top of `kit.py`. `new.py` decides by itself which way fits, writes the parts, has them checked (does every part touch another, is the measure right, does
it stand) and gets to see one picture of what was built before it signs the order. Everything after the shape is the same for both ways, except that each
part shines like its own matter: iron next to oak.

A person has `face` (for the portrait), `what` (for the clothes), `eyes`, `height`, `shape` (centimetres more or less than average), `cut` (`TUNIC`, `GOWN`,
`HABIT`), `main` and `steps` (garments, as in `art/wardrobe.py`) and `does` (movements). See `orders/potter.json`. A movement has `who` and `job`; the job
itself is a short function that says which film or recording leads and what the hands hold. `art/motion/HOWTO.md` goes through one from film to village.

Moving parts are ordered as things of their own: a churn and its dash, a well and its bucket.

## What happens to it

| | Object | Animal | Person | Movement |
|---|---|---|---|---|
| 1 | Photograph (Astra) | same | Three-view portrait (Astra) | A film of somebody who really does it, read by NVIDIA GEM-X on this PC; or a motion-capture recording |
| 2 | Solid (TripoSG, on this PC), or built from `parts` | same | Head and body (Google GNM) | The recording leads. Only the hands are guided to the tool and the standing feet held still |
| 3 | Real size, specks and warts off, level base | same | Clothes cut and draped | Fingers closed on the tool's real surface |
| 4 | Clay pictures from six to eight sides | same | same, four sides | Cloth simulated for this movement |
| 5 | Repainted as photographs (Astra), pulled into register, baked | same | same | Put into the villager's file |
| 6 | Weight, collision shape, sound, float, break | Skeleton found in the solid, weights, gaits, torn skin mended | Walk, rest, talk, trade | Compared with the real person: hips, trunk, head, feet |
| 7 | Checks by numbers | same | same | same |
| 8 | Filmed in the game's light | same | same | same |
| 9 | Marked by a reviewer who did not make it | same | same | same |

An object takes about 6 minutes, most of it waiting for pictures; ten at once take about half an hour. An animal takes about 10 minutes, a person about
25 minutes plus their trade.

## Review

`--brief` writes the question. Give it to a **new** reviewer each time, never to the one who made the asset: first ChatGPT 6.3 Astra, the main reviewer (it takes the film apart with ffmpeg and measures), then Gemini 4 Neon for a second opinion (it watches the film running). Neither sees what the other wrote. The
reviewer files `marks.json` beside the film. 7 or more and no serious fault: into the game. Otherwise back with the list of faults.

Two versions of the same thing are judged blind: neutral names, same light, same clothes, same cameras, letters swapped from one pair to the next. In
December 2026 a Claude and a Neon each animated the same four jobs this way; every winner was then finished with the best parts of the loser. That gave
better clips than either made alone.

**A fault that could return in another asset is never fixed in the asset.** It becomes a rule in a station or a check in `checks.py`. That is how the
factory gets better with every asset:

| Fault somebody saw | Rule that now prevents it |
|---|---|
| Legs showing through the tunic | Legs sit 2 cm deeper under cloth, every movement has cloth shapes of its own, checked in millimetres |
| Belt pouch sinking into the tunic | Pouch and buckle ride on top of the cloth |
| A tunic that swelled at the waist and snapped back | Who sits gets two rounds to settle and less room at the waist |
| Colour of the hood on the tunic beneath it | Colour that belongs to the garment next door is not believed |
| Hammer and basket not really held | The tool leads, the hand follows; fingers are solved on the tool's surface, 0 to 3 mm away |
| Basket hanging at an impossible angle | Loads are free bodies that hang plumb from the grip |
| Work that looked weird and wrong although every number was right | Movement is not made up any more. A film of a real person at that work leads the whole body; `art/motion/alive.py` fails a villager whose hips, trunk, head or feet do less than theirs |
| A scythe 24 cm too short, a hoe held the wrong way round | Tools are measured in the film, and the way the hands lie on them is copied from it |
| A painted tool that was not the one the movement was made for | `dev/tools.py` compares every tool in the village with the shape the hands were fitted to |
| A skirt that hung behind the shins of a bent woman | Before a deep bend the clothes are put on standing up, then she bends. `art/motion/skirts.py` checks that both legs are inside |
| White or neon yellow cloth painted on the dress behind a swinging apron, red stockings under a blue dress | The photographs show what is on top, not what is under it; `art/under.py` gives every garment its own colour |
| Two maids in the same red dress in one picture | `art/sister.py` gives the same body another dress and other hair; it costs two pictures and no geometry |
| A potter standing on the edge of his foot, a miller with his toes pulled up by 76 degrees, a head that jerked at the end of every second step | `dev/feet.py` looks for all three in every movement; the solver bends the knee instead of tipping the foot |
| Hands holding a tool like a stick laid across the palm | Middle joints have to lie on the handle as well as finger tips (`snug` in `grasp.py`) |
| A dress showing through the veil in patches | A veil lies on collar, nape and wimple at once, its trembling is taken out, and it is lifted where a few shapes cannot hold it exactly |
| Recordings at double speed | Known faulty sets are corrected when they are read |
| Leather that folded like linen | Hide resists wide bends and follows the body |
| Sliding feet | Walks are filmed over moving planks; slip is measured against the ground that runs past |
| Bumps on a smooth pot | Small lone bumps are pressed flat, long ones such as hoops stay |
| Holes in a haystack | `dense`: only what can be seen past the surface from outside is empty |
| Smeared inside of a basket | Hollow things are also photographed from above at a slant |
| Sacks and barrels that toppled | What stands gets a flat, true foot in its collision shape |
| A goat that looked into the camera | The photograph is ordered with nose, neck and back in one line |
| Fruit that looked black in the shade | Brightness of the paint is checked; leaves and fruit never go fully dark |
| An apple that became a flat shard | When the simplifier gets stuck on a crumpled spot, the solid modeller takes over; every light model is compared with its full solid |
| A bay horse as red as a brick | `grade` in the order corrects hue, strength and lightness of a coat after painting |
| Skin torn at the mane when the horse lowered its head | Where neighbouring points obey different bones, their weights are blended until the skin holds in every movement |
| Things too big or too light | One real measure and a weight are part of every order and are checked |
| Crates that started inside a wall | `dev/clash.ts` lists everything that begins inside something else |
| A game that no longer started | The engine holds 2 GB of decoded files. Pictures have a largest size per kind (`art/glb.py`), and only what the village names is loaded |
| Bird cage with six bars instead of nine, a drive cord in pieces, a basket like a sponge | Second way to a shape: what is joined from thin or repeated pieces is built from a list of parts |
| Apples melted together, one hollowed out | Contents are single assets, laid into the basket one by one; each rolls into the nearest hollow |
| Iron that looked like stone, a spindle painted as wood | Every part has the gloss and metal of its own matter, and small parts keep its colour (`tone` in `matter.py`) |
| Cord in loose loops round a corner that would fall apart | `lash` finds what crosses at a point and winds the cord the shortest way round it, each rail by itself |
| Smeared grain on faces no camera saw | They are painted like the face straight across the same board |
| A lid nailed shut by its own straps | The author of a parts list is asked what has to open |
| A man walking through the round shot | He steps aside while the camera goes round, and animals stand still for it |
| A reviewer who agreed with the maker | Blind, a new one each time |

## Files

| Path | Contents |
|---|---|
| `new.py` | One sentence to an order |
| `make.py` | Front door, ledger, order of steps |
| `kit.py` | Parts to shape: the second way, its language and its checks |
| `shape.py` | Photograph to solid (own Python: `third_party/shape3d/.venv`) |
| `studio.py`, `skin.py` | Cameras, clay pictures, repainting, register, baking |
| `life.py`, `matter.py` | Weight, collision, materials |
| `people.py`, `animals.py` | The stations for people and animals (`ANIMALS.md` is the brief the animals were built after) |
| `checks.py`, `film.py`, `review.py`, `catalog.py` | Checks, films, the reviewer's question, the catalogue |
| `orders/` | One file per asset |
| `out/NAME/` | Everything made on the way, `ledger.json`, film and marks |
| `../src/life/made.ts` | The list the game reads. Written by the factory |

To put an object into the village, add a line in `src/life/loose.ts`: `set("jug", new Vector3(x, 0, z), turn)`. It then falls, rolls, floats and breaks by
itself. What should never move goes into `src/life/goods.ts`. Then run any order again so that the list is written with it.

## Limits

- One photograph shows one side; the solid's far side is a good guess. If it matters, describe it, or give a photograph with `picture`.
- Thin things (cords, spokes, slats) break when they are read off a photograph: order them from `parts`. Grass and tendrils are modelled in Clay.
- Buildings and trees do not come from here: they have to be exact and very light. They are written as Clay models in `models/`.
- The game can hold about 130 assets of this kind at once. More than that needs smaller pictures or a second scene.
- The dearer picture-to-3D models (TRELLIS.2, Direct3D-V3, Pixal3D) are sharper, but they read pictures with Meta's DINOv3, whose terms only you can accept.
