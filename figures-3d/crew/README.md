# The rescuer: how he was made

A man from a picture, as a 3D character that can be walked about in the browser. "The owner" is the person who had him made; the picture itself is not in here.

**Open:** download `rescuer.html` from the release page and double-click it, or build it yourself: `cd crew/play`, `npm ci`, `node tools/build.mjs`, then open `play/dist/index.html`. One file, no internet, no server. Made and tested with Chrome on Windows.

| Do | Keys |
|---|---|
| Walk, run | W A S D or arrows, with Shift |
| Look round, nearer or farther | drag, mouse wheel |
| Close-up of the face | C |
| Greet | Q |
| Speak into the radio | E |
| The three views of the picture | 1, 2, 3 |
| Sound, help text | M, H |

A gamepad (sticks, right trigger to run, A greet, X radio, Y close-up) and touch (left half of the screen walks, right half looks) are built in. Touch was tried with simulated touches only, the gamepad not at all.

## Files

- `play/dist/index.html`: the finished page, written by `tools/build.mjs`; `rescuer.html` on the release page.
- `play/dist/rescuer.glb`, written by `export.py --master`: the model alone for other programs: bones, skin weights, 16 face movements, ordinary materials. No movements in it.
- `play/tools/moves.mjs` puts all his movements into it (28: standing, walking, running, greeting and radio as the page plays them, and the 23 recordings), `blend.py` makes a Blender scene of that: every garment an object, every movement an action. Both are ready in [`rescuer`](../rescuer).
- `get_gnm.py`, `requirements.txt`: what `man.py` and `export.py` need on another computer. Tried with a new Python: the same model comes out, byte for byte.
- `play/assets/`: what the page is built from. `play/src/`: its code.
- `refs/` comes from `workshop.zip` on the release page. `refs/sharp_*.png`: the owner's three views and three faces, redrawn sharp by ChatGPT 6.3 Astra. The other pictures in `refs/` are Astra's too: other sides, equipment, clothes one by one, and the painted skin, trousers and boots (`rp_*`).
- `review/`: comparison, faces, reference sheet. `review/harbour/`: nine views of the finished harbour, screenshots of the page. `review/eyes.jpg`: his eyes very large, picture, before, now. The film is `rescuer-film.mp4` on the release page.
- `gear.ts`, `pier.ts`: the hard parts and the harbour things (boat, beacon, bollards, buoys, boxes, lamps), built with Clay's modelling kit. `thin.py` makes them light enough for the page.
- `scenery.py`, `scans.py`: the harbour's surfaces, sky and far things, and the scanned props, made ready for the page.
- `refs/target_0.png` to `target_3.png`: photographs that Astra made of four views of the older harbour, with the order to keep the camera. They were the yardstick for the new one. `refs/far_*.png`, `quaywall.png`, `openings.png`, `endgrain.png`: Astra's pictures that are used in the page.

## How he was made

1. **Sharp reference.** The owner's picture is 518 pixels wide. Astra redrew the three views and three faces sharp, with the order that nothing may move. `lay.py` checks that: made as soft as the original and laid over it, half of all places lie within about a tenth of its pixels, nine of ten within about half a pixel. What the "Canvas" button covers in the side view is invented.
2. **Head.** Google's GNM head model fitted to the three sharp faces (`art/fit_heads.py rescuer2:9.3`). The number is the lens: without it the fitter takes the camera to stand a hand's length from the face, and the eyes come out too close together and too low. Marks in the face miss by 3.4 pixels on average, about 0.6 mm. The fitter does not look at the outline, so `outline.py` compares the edge of skull, nose, cheeks, jaw and neck with the picture's edge against the wall and `man.py` moves them there, by up to 4.4 mm.
3. **Skin.** Flat renders of that head were painted by Astra with his skin from the sharp faces and laid back onto it (`skin.py`). The back of the head comes from an earlier painting. Red spots and small moles that the picture does not have were taken out (`skin.py tint`).
4. **Body.** GNM body with his measures (`man.py`).
5. **Clothes.** TripoSG turned pictures of hoodie, vest, trousers, boot and pack into sculpts. `fit.py` bends each onto his body so that hem, neck, arm holes and cuffs land where the picture has them. `iron.py` takes creases, bumps and small tunnels of the sculpt out of the sleeves' shoulders; the larger tunnels, which looked like holes when the sun fell along the sleeve, are cut out and closed with cloth from a clean place of the same sleeve (`export.py covers`). `weave.py` makes the fine cloth pictures: fleece, canvas, webbing, twill, leather.
6. **Webbing and metal.** `straps.py` lays the straps over the vest, pulls them tight and presses the padding in; buckles, rings, radio, hook, zip and badge are CAD parts drawn after the sharp picture; the stitches are real threads. Corners between straps, metal and cloth are shaded (`export.py corners`), and metal mirrors a small room of its own with bright windows (`light.js metalRoom`).
7. **Light model.** `bake.py` drops what cannot be seen, reduces the rest and bakes folds into relief pictures. `soles.py` gives the boots rubber soles with a tread.
8. **Movement.** Recordings of a real person from HOLD: 12 minutes of standing, walking, turning and jogging. Ten times a second the page looks for the recorded moment that fits his feet and the path asked for (after our own `play-a` controller). Feet are held where they touch down. On top of the recordings: he slows down before the pier's edge or turns along it; every boot is led to a free place on the steps and in front of the timbers; hands keep clear of hips, pockets and vest; both arms swing at the same height (the recorded people carry one hand higher) and a third more; the head nods less, and it really arrives where he looks; on level ground his knees straighten almost fully.
9. **Face.** Eyes, lids and mouth live by themselves (`play/src/life.js`). His broad smile is the one the fit found in the portrait (`grin.py`), with both halves nearly alike and the eyes as wide open as there; the lines round eyes and mouth that come with it are drawn by `skin.py creases`. His left lids are the mirror of the right ones (`visage.py evened`: the fit had left that eye 0.8 mm less open), and the pupils sit on their balls as in the picture, 4 degrees outward and 5 down (`visage.py AIM`); turned straight ahead he squinted. Each eye aims at the viewer, the head leads and leaves the eyes about three degrees at rest. The painted brows are drawn together to the picture's width (`skin.py brows`); the lids are skin, not painted lashes.
10. **Eyes.** Two rays are followed for every point of an eye (`play/src/stuff.js eye`). One is thrown back by the cornea into the real harbour, which is drawn from the place of his head into a small cube (`play/src/mirror.js`), unless lashes, lid, brow, nose or cheek are in its way. The other is bent by the cornea and lands on the iris behind it, which the light coming in on one side brightens on the other. The bright cloud that shines into his eyes stands over the viewer's left shoulder. Lids throw a shade on the ball, and a thin line of water stands on the lower one.
11. **Greeting.** A man's wave made for games, from Microsoft's Rocketbox library (whether it was recorded or drawn by hand the library does not say), with its shoulders and shift of weight (`motion/wave.py`). The elbow is 20 degrees lower than there, because he greets somebody three metres away; the sweep, 2.8 a second, goes on where the original holds the hand still. Films of people waving served as the yardstick.
12. **Sound.** Recordings, no computed noises (`sound/make.py`, played by `play/src/sound.js`). His boots were chosen by ear, blind, and not by title (`logs/boots_listening.md`). That showed what had been wrong: the steps on planks were mixed from a yard with concrete and a recording called "deck walking", and a listener takes them for stone, 9 of 10 for a quay and 1 of 10 for a deck; one sound file in four held the next step of the recording as well, and many were loudest 150 milliseconds after the heel, so that `play/tools/stepcheck.mjs` finds 71 strikes without a boot and 35 that came too late in 156 footfalls (now none in 154); and the loudest were cut off. Now he has on boards the steps that ChatGPT 6.3 Astra made for him (`sound/boards.py`): the knock of a wooden patio, a leather boot settling on wood under it, and on the jetty the low swing of a real dock. On stone he has whole footfalls of a man on concrete outdoors, cut from one heel to just before the next (`sound/footfalls.py`), with a little more weight. Each boot sounds by the ground that this boot lands on. Every board and slab has its own voice, always the same one: hollow between two beams, firm on top of one; some boards creak, and sand scrapes when a sole leaves the stone. The page knows a landing a moment before it happens and starts the sound so early that it is heard when the heel is seen to touch (5 to 17 milliseconds after it), on stairs and slopes too, and on a slow (wireless) loudspeaker as far as the browser knows its delay. Buckles and jacket, harbour, water under the planks and gulls are recordings too. The radio call is three recorded voices, and his lips follow the loudness of his own; a speech recogniser reads all three lines word for word.
13. **Water** (`play/src/water/`). Wave spectra are turned into heights and slopes for every picture on the graphics card, in tiles of 41 m down to 73 cm (after Ultra-Water, MIT, set to a sheltered harbour: waves of eight centimetres). The harbour is drawn a second time from below the surface, with him in it, and every ripple looks up its own reflected ray in that picture, as far away as the thing stands that it meets. The sun's reflection is as wide as the ripples inside a point are uneven, and breaks up into single sparks. The wind touches the water in patches, dark and rippled beside smooth and light, and in the lee of the quay it is calmer. No tile shows as a pattern, because each size of wave is looked up in two of them, turned against each other. One sees about a metre into it. Where the sun gets in it is green, in the shade of the jetty dark, with soft edges, because light spreads inside water. Waves lap at piles, walls and hulls and send out rings now and then; light thrown up by the ripples plays on wall and hull.
14. **Harbour** (`play/src/harbour.js`, `play/src/place/`). Every plank, timber, pile and kerbstone is its own body with worn edges. The surfaces are scans, and a layer of weather lies over them (`place/weather.js`): dirt and moss in corners, damp patches and puddles, rust that runs from the bolts, droppings, barnacles and weed as high as the tide goes. Rough wood and stone throw light back towards the sun as real ones do (Oren and Nayar): without that the deck was 40 % too dark with the sun behind the viewer, measured against the target photographs. The edge of a shadow is sharp at his feet and soft at its far end, as wide as the half degree of the sun makes it, and the sky lights it: it holds 19 % of the light beside it (photograph: 24 %). How much sky each point sees is worked out when the page opens (96 directions, 0.2 seconds), and so are the long shadows of the houses. The sky is a photographed one, turned so that its sun stands where ours does. Mole, houses, moored boats and hills far off are flat cut-out pictures, and so is the inside of the store behind the open gate.

Checks: `camfit.py` (how far every part lies from its place in the picture), `tone3.py` (colours), `compare.py` and `bigface.py` (side by side), then `gaze.py` (where the pupils sit) and `browcheck.py` (how thick the brows are), `over3.py` (outlines over the picture), `play/tools/walkcheck.mjs` (feet), `play/tools/edgecheck.mjs` (boots in timbers and steps, hands in the body), `collar.py` with `play/tools/collarcheck.mjs` (no bare shoulder and no vest inside the hood, in sixteen moments of movement), `play/tools/parts.mjs` (every part in its own colour), `play/tools/spy.mjs` (close-ups of any joint in movement), `play/tools/holdcheck.mjs` (hand and radio), `play/tools/armcheck.mjs` (arms and head in the recordings), `play/tools/keys.mjs` (the finished file with real key presses), `play/tools/eyecheck.mjs` (where each eye looks and how wide it stands, with large pictures), `play/tools/greet.mjs` (the greeting, picture by picture), `play/tools/stepcheck.mjs` (does he sound the way he walks: works out the page's sound and compares every strike in it with the moments when the drawn boots touch), `play/tools/steplive.mjs` (the same in real time with real key presses: how far ear and eye lie apart), `play/tools/stress.mjs` (three minutes of random keys), `play/tools/cost.mjs` (what a picture costs at eight places), `play/tools/start.mjs` (how long opening takes, stage by stage), `play/tools/slopes.mjs` (how high and steep the waves are), `look/tones.py` with `look/cmp.sh` (colours beside the target photographs), `look/shade_ratio.py` (how dark his shadow is beside the photograph), `look/flicker.py` (where a film shimmers), `look/steplevel.py` (how loud his steps are against the harbour).

Rebuild from the pictures up (needs GNM and TripoSG, see the main [README](../README.md)): `sh crew/full.sh` (about 25 minutes), then `node tools/build.mjs` in `play/`. `sound/make.py fetch` downloads the sound recordings again if they are gone, `fetch_scans.py` the scans and the sky.

## Where our man and the picture differ on purpose

- The picture shows the badge on his right arm in one view and on his left arm in the others. He wears it on both.
- The three views were drawn, not photographed, and the portrait does not agree with the other two: from the cords' eyelets to the zip slider it is 14 cm in the front view and 9 in the portrait. He was built after front and side.
- Trousers and boots are not in the picture. Astra added navy work trousers and honey-brown boots in the same colours.

## Reviews

Blind: the reviewers saw the picture, the comparison and the film, not each other's marks.

| Reviewer | Version | Face | Clothes, equipment | Movement | Whole |
|---|---|---|---|---|---|
| ChatGPT 6.3 Astra | first | 7 | 7.5 | 5.5 | 6.5 |
| ChatGPT 6.3 Astra | second | 8 | 7 | 6.5 | 7 |
| Gemini 4 Neon | third | 7 | 6 | 4 | 6 |
| ChatGPT 6.3 Astra | fourth | 8.3 | 7.7 | 7.4 | 7.9 |
| Gemini 4 Neon | fourth | 7 | 6 | 4 | 5 |

After the owner's notes on eyes, brows, greeting and sound two reviewers looked at these things alone, blind: ChatGPT 6.3 Astra gave eyes 9, brows 8, greeting 7; Gemini 4 Neon, which also listened, eyes 7, greeting 4, sound 6. What was true in it was repaired afterwards, and the eyes were built anew (`logs/review_5_astra.md`, `logs/review_5_neon.md`); nobody has marked the result.

His footsteps were judged by ear alone, blind, by both, in several rounds (`logs/boots_listening.md`). In the page's own sound, six scenes, mean of rhythm, naturalness and boots: 3.4 of 10 for the version before, 7.8 to 8.0 for three new ones, of which the best parts were taken and repaired. At the end the same walk with the old and the new sound: Astra 5.5 and 8, Neon 3 and 8, and neither found a plain fault any more. (Astra heard it before the last two small changes: softer water at the gangway, a heavier run on stone.)

The harbour was looked at alone, blind, beside the target photographs, first in a version before most repairs:

| Reviewer | Water | Sky, distance | Deck | Stone, buildings | Boat, props | Light | Movement | Harbour sound | Boots | Whole |
|---|---|---|---|---|---|---|---|---|---|---|
| ChatGPT 6.3 Astra | 6.5 | 7 | 7.5 | 6.5 | 6.5 | 7 | 7 | | | 7 |
| Gemini 4 Neon | 5 | 5 | 7 | 5 | 4 | 6 | 5 | 7 | 3 | 5 |

Then Astra looked again, blind, at the repaired version: water 6, sky 7, deck 7, stone 7, boat 6, light 7, movement 6, whole 7, nothing plainly broken. So its marks did not rise; what it found was other things than before. Four of its five points were repaired after that, wholly or in part, and nobody has marked the result. `logs/review_6_astra.md`, `logs/review_6_neon.md` and `logs/review_7_astra.md` hold all three, with what became of each point.

What was true in them was repaired each time (`logs/review_4_astra.md` and `logs/review_4_neon.md` hold the last two in full). After the fourth version: canvas, fleece, webbing and gold after the enlarged picture; the radio turned as there; brows and stubble as single hairs, eyes less red, lines round the eyes when he smiles; cuffs that hug the arm; the hand that went through the radio (16 mm) lies on it now (2 mm of soft contact); straps that lie on the vest; cloth between vest and pack; no seam across the front of the arms; round knees; arms that come down and knees that straighten after a stop; shorter steps before a sharp turn; leaning into the stairs; calmer rings.

Not true, measured or looked up in the film: boots that twist or skate when planted (at most 4 degrees and 1.1 cm in walking, 3.7 cm in the sharpest turn at a run, `walkcheck.mjs`), jumps of light after the cuts (the mean changes by less than half a step of 255), a change between walking and jogging on the ramp, an ear "far too small" (5 %), eyelets under the hood.

## Sources and terms

| Part | From | Terms |
|---|---|---|
| Look of the man and his clothes, skin, trousers and boots | the owner's picture and pictures made from it with ChatGPT 6.3 Astra on the owner's account | OpenAI's terms for pictures you make |
| Head and body model | [GNM](https://github.com/google/GNM), Google | Apache 2.0 |
| Picture to sculpt | [TripoSG](https://github.com/VAST-AI-Research/TripoSG) with DINOv2 | MIT, Apache 2.0 |
| Movement | [HOLD](https://github.com/rai-opensource/hold), RAI Institute and Boston Dynamics | CC BY 4.0: name them when you publish |
| Wood, stone, brick, sheet, rust | [Poly Haven](https://polyhaven.com): brown_planks_03, wood_planks_grey, rough_wood, rock_tile_floor, medieval_blocks_03, medieval_red_brick, corrugated_iron, rusty_metal_02, rust_coarse_01 | CC0 |
| Sky | Poly Haven: scythian_tombs_puresky | CC0 |
| Life ring, tyres, barrels, crates, jerrycans, hand truck, switch box, two sea marks | Poly Haven: lifebuoy, old_tyre, Barrel_02, barrel_03, plastic_crate_02, wooden_crate_01, metal_jerrycan, hand_truck, utility_box_02, ocean_buoy, lateral_sea_marker | CC0; the scans show writing and a maker's sign of the real things |
| Water: waves, froth, slope statistics, sparks | [Ultra-Water](https://github.com/IanCadle/Ultra-Water), Copyright (c) 2026 Humpalumps, changed | MIT: the licence text goes with it (`LICENSES/ultra-water.txt`, `ultra-water-notices.md`) |
| Mole, houses and boats far off, hills, quay wall, gates and windows, inside of the store, pile heads | pictures made with ChatGPT 6.3 Astra on the owner's account | OpenAI's terms for pictures you make |
| Page | [three.js](https://threejs.org) 0.180.0 | MIT |
| Radio, metal, badge, harbour things | own, with Clay's modelling kit | own |
| Greeting | [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox), `m_wave_01`, Copyright (c) 2020 Microsoft | MIT: the licence text goes with it (`LICENSES/rocketbox.txt`) |
| Sounds | [FSD50K](https://zenodo.org/records/4060432) (Universitat Pompeu Fabra), clips by Freesound users, and one recording from [radio aporee](https://archive.org/details/radio-aporee-maps), list below | CC0, CC BY 3.0, public domain |
| Controller, face, cloth weaves, the rest of the harbour | own | own |

Credit lines for a published game: "Movement from HOLD (RAI Institute and Boston Dynamics), CC BY 4.0, adapted. Greeting from the Microsoft Rocketbox library, MIT. Sounds from freesound.org: AlienXXX, Corsica_S, Satoration, CC BY 3.0, cut and mixed. Water after Ultra-Water by Humpalumps, MIT."

| Sound | Freesound clip | By | Licence |
|---|---|---|---|
| his boots on boards: the knock | [Footsteps On Wood](https://freesound.org/s/407450/) | JordanWoodland | CC0 |
| his boots on boards: the boot settling | [WoodType_1_Footstep_LeatherBoot](https://freesound.org/s/405112/) | monte32 | CC0 |
| the low swing of the jetty's boards | [footsteps wooden dock low boomy](https://freesound.org/s/275252/) | lwdickens | CC0 |
| his boots on stone | [Footsteps on Concrete](https://freesound.org/s/219673/) | harrietniamh | CC0 |
| sand under his soles | [Footsteps_Deck_Walking](https://freesound.org/s/154663/) | crcavol | CC0 |
| boards that creak | [Viaducto de Conchi, footsteps on a wooden bridge](https://archive.org/details/aporee_37135_42540) | Felix Blume | Public Domain Mark |
| his buckles and straps | [metal clips and climbing gear handling](https://freesound.org/s/405043/) | kyles | CC0 |
| his clothes | [jacket zipping and rustling](https://freesound.org/s/208689/) | Ownederd | CC0 |
| the harbour | [Harbor Ambience 2](https://freesound.org/s/254130/) | cliftonmcarlson | CC0 |
| the harbour | [Marina Ambient](https://freesound.org/s/275617/) | Chernoby | CC0 |
| water under the planks | [Small waves at a small pier](https://freesound.org/s/58504/) | Satoration | CC BY 3.0 |
| water under the planks | [Middle waves at a small pier](https://freesound.org/s/58503/) | Satoration | CC BY 3.0 |
| a herring gull | [Gull](https://freesound.org/s/73497/) | nigelcoop | CC0 |
| gulls | [Seagulls_Circling](https://freesound.org/s/207131/) | ahill86 | CC0 |
| the voice in the radio, through a real walkie-talkie | [frequency_change_approved](https://freesound.org/s/95672/) | Corsica_S | CC BY 3.0 |
| the voice in the radio | [voice_male_radio_roger_that_2](https://freesound.org/s/67662/) | qubodup | CC0 |
| his own voice | [Here_we_go](https://freesound.org/s/168560/) | AlienXXX | CC BY 3.0 |

He is an invented person from a generated picture. If the picture was made from a photograph of somebody real, that person has to agree before he is published.

## Limits

- The hoodie and vest follow his bones; they are not simulated cloth. The page draws the sleeve in over a bent elbow. Rings, zip puller, antenna and cords do swing.
- He cannot jump, sit, climb into the boat or pick things up.
- Houses, hills, mole and boats beyond the pontoon are pictures: he cannot get there, and from another side they would be flat. The boat at the pontoon rocks by itself, not with each single wave.
- The page draws three to four million triangles for a picture (himself 544,000; everything is drawn again for shadows and for the mirror in the water) and needs a desktop graphics card. At 1920 x 1080 it ran at about 170 pictures a second on an RTX 5070 Ti, not tried on anything smaller. It lowers its resolution by itself when it runs slowly.
