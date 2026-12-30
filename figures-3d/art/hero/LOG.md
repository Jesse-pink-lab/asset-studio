# Making farmer3 again: what each stage took

For the next characters: how long from the first line to the state in the film, how many corrections, and what was done by hand for him alone. Times are those of the files, 28 December 2026.

| Stage | From, to | Corrections | By hand, for him alone |
|---|---|---|---|
| Form agreed with the cloth's agent | 21:40 to 21:52 | 1 (rows 40 to 36) | the note |
| Materials: straw, wool, linen, leather (`tiles.py`) | 21:57 to 22:07 | 3 (straw too bright; leather too orange; wool looked like denim until it got loose fibres) | nothing |
| Hat (`hat.py`) | 22:07 to 22:13, again 23:20 to 23:24 | 4 (tilt and front of the brim; band like rubber; plait half as wide as on real old hats; loose end hung over the temple) | tilt, knot, dents, stains are numbers in `hat()` |
| Skin (`skin.py`) | 22:14 to 22:19 | 6 (collar remains; violet back of the head; nape too red; stubble laid round the nape; painted hair ended in a band; hands twice as strong in colour as in a photograph) | one row of numbers in `TONE` |
| Hair (`haircut.py`) | 22:18 to 22:30 | 5 (lay under the old hair; tufts at the nape; ended like a cap; too brown; too blue) | one row in `STYLE` |
| Drape of tunic and skirt (`drapery.py`) | 22:27 to 22:36 | 6 (hung over the belt, three times; skirt flared like a gown; folds evenly spaced and starting on one line; sharp ridge in the back) | the cut: one row in `CUT` |
| Tunic, shirt, skirt, stitches, colour (`garb.py`) | 22:36 to 22:39 | 6 (streaks like hessian; skirt came through the belt; armpit found in the wrong place with a finer net; wool too dark; linen at the wrist too short; bright strip behind the belt) | dye |
| Belt, buckle, strap, pouch (`girdle.py`) | 22:40 to 22:49 | 3 (iron black; pouch stood off by 40 degrees; skirt came through the pouch) | where buckle, strap and pouch sit |
| Skirt, pouch and strap in motion (`swing.py`) | 22:50 to 22:55 | 3 (too few shapes; calf came through the hem because the solver did not know the hose; pouch) | nothing |
| Face at rest (`FARMER` in `src/life/mien.ts`) | 22:55 to 22:59 | 2 (scowl; violet in the shade of the brim) | his row of numbers |
| Film (`dev/hero.ts`, `dev/hero.py`) | 23:00 to 23:11 | 2 (village fills the engine's memory, so its people stay away; sun from behind) | the shots |
| Blind review and what followed | 23:27 to 23:50 | 7: brim open between the rounds, lids black in a blink, folds of the skirt too even, specks at the nape, hand too pale, patch behind the ear, black column in the sky opposite the sun (`.agents/review_hero_truth.md`) | nothing |

About two hours and a quarter from the first tile to the final film, all stages together. Most corrections came from looking at full-size pictures from the engine, not from the tools' own drawings.

A new villager of the same kind now needs: his row in `CUT`, `DYE`, `TONE`, `STYLE`, `GIRDLE` and a temper. Women's gowns, veils, hoods and children need cuts of their own; those tools do not exist yet. A build takes 14 s when nothing of the cloth has changed, about a minute when the skirt has to be simulated for two movements, and 33 s more when the skin is painted again.

## What this costs in the game

152,000 points, 251,000 triangles, 34 MB with two movements (the plain model: 146,000 points, 30 MB), 187 MB of decoded pictures. That is a figure for close looks: the whole village has 2 GB for everything and is full. For a crowd he needs smaller pictures (a quarter) and a net a third as dense; not made yet.
