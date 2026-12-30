# A face that lives: the test on one villager

28 December 2026. The storyteller at the inn, because he is the one seen closest. Everybody else has the old face until the owner decides.

**Film:** `captures/eyes/before_after.mp4`, 36.7 seconds at normal speed, the same man, moment, light and lens; left as he was, right with the living face.
The body follows the same recording in both. The aperture is opened for his face (he sits in the shade), equally on both sides.

## What is new

| | Before | Now |
|---|---|---|
| Eyes | part of the fixed head | two eyeballs on bones of their own (`eyeL`, `eyeR`, from GNM's eye joints). They rest on something in the world, jump, follow, turn towards each other for what is near, and take back every movement of the head |
| What he looks at | nothing | the man opposite, the others round the tables, his own hand now and then, the air while he looks for words, the player who comes near |
| Lids and pupils | only a blink | the lids go down and up with the eye and close completely; a shade under them, a wet film over the eye that shows this village's own sky and sun; pupils as wide as in shade |
| Face | four shapes | sixteen movements from Google's scans of people (action codes: blink, look down, look up, inner brow, outer brow left and right, frown, squint, smile left and right, corners down, lips pressed, pucker, lip raised, jaw, lips wide) |
| Mouth | one shape, opened by loudness; a black hole | opens with loudness, goes wide or round with the vowel (second formant of the same real voice), closes for m, b, p; teeth and tongue |
| In a pause | the recording goes on | swallows, sighs, presses his lips, smiles to himself, nods, lifts his brows; never the same twice running, chosen by a table of numbers that makes his temper |
| Head and breath | recording only | goes along with a look: a small share aside, more of it the further the look goes (up to 8 degrees in the film), most of the way up (85 %, at most 13), as people do; a breath before each sentence |

The recording keeps the body. Everything is added on top of it in small amounts, on head, neck, upper chest and collarbones only.

## Measured

| | Him | People |
|---|---|---|
| Blinks a minute | 26 in the film | 26 in conversation, 17 at rest ([Bentivoglio and others 1997](https://movementdisorders.onlinelibrary.wiley.com/doi/abs/10.1002/mds.870120629)) |
| Jumps of the eyes | 100 in the film's 37 seconds | |
| Fastest | 481 degrees a second | |
| Eyes in the head, up and down | half the time 2 degrees below the middle; from 15 below to 5 above | |
| Eyes in the head, aside | 16 degrees one way, 21 the other at the very most | |
| Looks at | listener 64 %, others 8 %, player 13 %, air 15 % | |
| The head adds | up to 8 degrees aside and 12 up | |

These are the figures of the fourth version, from the film itself.

## What two judges said who did not know which was which

| | Old face: alive / free of faults | New face |
|---|---|---|
| ChatGPT 6.3 Astra, first version | 3 / 3 | 6 / 4 |
| Gemini 4 Neon, second version | 4 / 4 | 6 / 3 |
| ChatGPT 6.3 Astra, third version | 3.5 / 4 | **7 / 6.5** |

10 would pass for a filmed person, 7 is a good current game, 5 is visibly artificial, 3 a doll. Both preferred the new face every time. Everything they named was checked in the pictures; of 18 findings
none was a false alarm. Repaired since the third version: he seemed to nod off when he looked at his own hand, looked too far into the corner of the eye, showed pale points at the corners of the mouth,
and had a hard strip of sky on small pupils. Left as they are: lids a little swollen while they close, and an upper row of teeth that reads as one plate in a broad smile.

## Cost for one villager

| | |
|---|---|
| Processor | **0.09 ms** a picture (0.07 to 0.16 in four runs, the last beside other work). Only for people within 26 metres; 26 at once would be 2.4 ms |
| File | **2.1 MB** more (24.5 to 26.6) |
| Memory in the engine | **3 MB** more. All 26 looks: about 80 of the 212 MB that are still free |
| Work per villager | none by hand: `art/dress.py NAME --alive`, 20 seconds. A temper is one row of numbers in `src/life/mien.ts` |

The first figure is measured on this PC on the plain stage (`dev/face.ts`); what the graphics card needs for five more small meshes was not measured.

## What is taken from "Nobody"

How long a jump of the eyes lasts and how it speeds up, the course of a blink, how far lids go with the eye, the head's late and small share, the small jumps while eyes rest; the order in
an expression (eyes, brows, mouth), one stronger side, the choice of small acts by temper. Written new and shorter (`src/life/gaze.ts`, `src/life/mien.ts`), MIT licence text in
`LICENSES/nobody.txt`, credit in the README. Left out, as told: soft tissue, single hairs, ray traced skin, skin colour from blood.

## Limits

- One face, one temper. Children and old people need their own tables; veil and hood were not tried with it.
- The words are not lip-read: loudness, vowel colour and closures of a real voice, no language.
- From nearer than half a metre the teeth look plain, and there are no lashes.
