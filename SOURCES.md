# Sources

Everything we used, studied or looked at while building this studio and the game around it. Use it to learn when the studio doesn't get something right ([GUIDE.md](GUIDE.md), part 7).

**How to read it.** *Used*: it is in the studio or in our finished work. *Studied*: we took lessons or numbers from it. *Look here next*: promising, not tried by us. Some papers and articles were read only as summaries or excerpts. Licences change: open the page and check before you use anything, and keep the credit. What is inside this repository is listed in [CREDITS.md](CREDITS.md).

## 1. Bodies and movement

**Used**
| Source | What it is good for |
|---|---|
| [100STYLE](https://zenodo.org/records/8127870) | 100 ways of walking and running: proud, old, rushed, heavy. CC BY 4.0 |
| [HOLD](https://github.com/rai-opensource/hold) | Walks at many speeds, turns, reaching, boxes, with shoulders that live. CC BY 4.0 |
| [Kimodo](https://github.com/nv-tlabs/kimodo) | Turns a sentence into a movement. Best for falls, blows, talking, grief: things nobody has recorded |
| [MPFB](https://static.makehumancommunity.org/mpfb.html) and [MakeHuman](http://www.makehumancommunity.org/) | Bodies of any age and build |
| [vinish.dev farm animals](https://vinish.dev/free-3d-models/farm-animals) | Rigged bull, sheep, ram, donkey with walk, idle, graze. CC BY 4.0 |

**Studied: how real people move**
- Eyes lead the hand by about half a second to a second: [everyday eye movements](https://pmc.ncbi.nlm.nih.gov/articles/PMC4330286/), [eye, head and hand in a natural task](https://www.researchgate.net/publication/11802018_The_coordination_of_eye_head_and_hand_movements_in_a_natural_task)
- Turning a corner: eyes, head, chest, hips, in that order: [study](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.00022/full), [six walkers](https://sciencedirect.com/science/article/abs/pii/S0304394098006259)
- Shoulder blade and collarbone when an arm is raised: [Physiopedia](https://www.physio-pedia.com/Scapulohumeral_Rhythm), [BLAB measurements](https://zenodo.org/records/21102041)
- Looking at each other while talking: [Ho](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0136905), [Interaction Behavior Database](https://zenodo.org/records/3820510)
- Distance between people who pass each other: [THÖR-MAGNI](https://zenodo.org/records/13865754)
- A horse's walk and trot in numbers: [428 horses](https://data.mendeley.com/datasets/c24tf9332k/2); [films of sheep](https://data.mendeley.com/datasets/w65pvb84dg/1)

**Look here next**
- Real work with tools, shoulders and fingers alive: [Industrial tasks and European crafts](https://zenodo.org/records/6472155) ([paper](https://arxiv.org/abs/2304.03771))
- Lifting and carrying: [AnDy](https://zenodo.org/records/1471975), [Manual Material Handling](https://zenodo.org/records/24949663), [RoboMoCap](https://github.com/MAGICLAB-NUS/RoboMoCap)
- Handing something over: [MH2HO](https://zenodo.org/records/7895500). Two bodies in contact: [GrappleMap](https://github.com/Eelis/GrappleMap)
- Fingers: [KIN-MUS UJI](https://zenodo.org/records/3469380), [SOMA-X](https://github.com/NVlabs/SOMA-X), [GraspQP](https://github.com/leggedrobotics/graspqp), [hand model for video](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mediapipe)
- Movement out of ordinary film: [GEM-X](https://github.com/NVlabs/GEM-X), [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)
- Weight and balance from physics: [ProtoMotions](https://github.com/NVlabs/ProtoMotions), [GaitDynamics](https://github.com/stanfordnmbl/GaitDynamics), [NimblePhysics](https://github.com/keenon/nimblephysics), [MuscleMimic](https://github.com/amathislab/musclemimic), [MyoArm](https://github.com/MyoHub/myo_sim), [HumanTracker](https://github.com/GalaxyGeneralRobotics/HumanTracker)
- Hands and feet on objects, a well written method: [Conceptual Smooth Rigging](https://github.com/gokayfem/conceptual-smooth-rigging) (no licence shown: read, don't copy)
- Walk cycles from tables of numbers: [Gait Motion](https://github.com/na-bey/gait-motion). Comparing a film with a figure: [Motion Lab](https://patch.gg/blendi/motion-lab)
- Bodies that bend cleanly: [MHR](https://github.com/facebookresearch/MHR). Rigs for any creature: [SkinTokens](https://github.com/VAST-AI-Research/SkinTokens), [UniRig](https://github.com/VAST-AI-Research/UniRig)
- In the browser: [three-vrm springbone](https://github.com/pixiv/three-vrm) for skirts and hair, [recast-navigation-js](https://github.com/isaac-mason/recast-navigation-js) and [Yuka](https://github.com/Mugen87/yuka) for people who step aside, [JoltPhysics.js](https://github.com/jrouwe/JoltPhysics.js), [three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh)
- Faces that speak: [AI-SPEAK](https://zenodo.org/records/20310208), [Audio2Face-3D](https://github.com/NVIDIA/Audio2Face-3D-SDK)

**Not for a game you sell** (as far as we could read): LaFAN1, SMPL-X, MANO, Bandai Namco, UMONS-TAICHI, Talking With Hands, [AI4AnimationPy](https://github.com/facebookresearch/ai4animationpy). Ask before using [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed). CMU's recordings may be used in a game but not sold on.

## 2. Animation as acting

- [Mariel Cartwright, *Powerful and Effective Animation*, GDC China 2014](https://media.gdcvault.com/gdcchina14/presentations/833784_MarielCartwright_PowerfulAndEffective_EN.pdf): clear shapes, holding the wind-up, why even animation has no impact. For close fights
- [Animating with video reference](https://www.animationmentor.com/blog/animating-with-video-reference/): act it out yourself first. [Keith Lango](https://keithlango.blogspot.com/2005/04/video-reference.html): choose and exaggerate, don't trace
- [Blender Studio, Sprite Fright lessons](https://studio.blender.org/blog/sprite-fright-animation-tips-learned-hard-way/): beats first, fingers and face last
- *Arcane*: [how the pipeline works](https://www.redsharknews.com/why-netflixs-arcane-looks-so-good-how-fortiche-ramped-up-the-animation-pipeline), [its animation lead](https://ianimate.net/animationpodcast/arcane-magic-secrets-fortiche-lead-alexis-wanneroy-podcast)
- *Puss in Boots: The Last Wish*: [exploring a painted look](https://news.yahoo.com/puss-boots-last-wish-exploring-200035742.html), [changing frame rate to tell who is stronger](https://www.yahoo.com/lifestyle/why-puss-boots-last-wish-003000386.html)
- [*Flow*, made in Blender](https://vfxvoice.com/charting-a-new-course-for-flow/): more naturalistic than realistic

## 3. Fights

- Groups instead of duels: [Total War: Warhammer](https://www.pcgamesn.com/total-war-warhammer/total-war-warhammer-revealed-creative-assembly-unleash-a-beast) moved from paired animations to a crowd that reacts; [where Medieval 2's readable movements came from](https://www.dbltap.com/news/total-war-medieval-2-matched-combat-animations-spartan-total-warrior-history); players on [ranks against duels](https://www.twcenter.net/threads/combat-synced-or-matched.741661/)
- Real fencers, whole bodies, still camera: Schildwache Potsdam, [sword and shield](https://www.youtube.com/watch?v=uRtk74bcYbE), [sword and buckler](https://www.youtube.com/watch?v=3hP7tP-vaMM), [spear and shield](https://www.youtube.com/watch?v=2Yy1RM30N-s); [wrestling](https://www.youtube.com/watch?v=dRVDVLz9yTI); [duel in plate](https://www.youtube.com/watch?v=ttV8sRLrbDw)
- Numbers: [longsword speed, a thesis](https://noah.nrw/ubbihs/download/pdf/5139823), [the lunge](https://www.mdpi.com/1660-4601/16/13/2315), [what armour costs the body](https://pmc.ncbi.nlm.nih.gov/articles/PMC3248716/), [an armoured duel measured](https://pmc.ncbi.nlm.nih.gov/articles/PMC11174425/)

## 4. Style, surfaces, clothes, houses

- Shape or surface, what makes a stylised face uneasy: [To stylize or not to stylize](https://www.researchgate.net/publication/283539685_To_stylize_or_not_to_stylize), [a later study](https://diglib.eg.org/server/api/core/bitstreams/5224aae2-6a1d-4f9b-8b08-6fec224dd900/content)
- Hand-painted worlds: [80 Level breakdown](https://80.lv/articles/check-out-how-hand-painted-environments-were-created-in-this-unity-game), [Blender Studio's DOGWALK](https://studio.blender.org/blog/dogwalk-assembling-the-world/), [Brushstroke Tools](https://extensions.blender.org/add-ons/brushstroke-tools/)
- Characters: [Blender Studio's Snow](https://studio.blender.org/characters/snow/v2/) and [Rain](https://studio.blender.org/characters/rain/v3/), [clean topology](https://studio.blender.org/training/realistic-human-research/retopology/)
- Props: [Poly Haven's workflow](https://blog.polyhaven.com/simple-prop-workflow/), [sculpt and bake lesson](https://www.youtube.com/watch?v=LvFilHJfinU&t=285s), [stylised props](https://www.youtube.com/watch?v=kF1BwhoS7Bs), [Marmoset on baking](https://marmoset.co/posts/toolbag-baking-tutorial/), [normal maps](https://wiki.polycount.com/wiki/Normal_Map_Technical_Details), [Factorio's texture experiments](https://www.factorio.com/blog/post/fff-264)
- Free surfaces (CC0), *used*: [Poly Haven](https://polyhaven.com/), [ambientCG](https://ambientcg.com)
- One figure in many looks: [three-anime-style](https://github.com/xymeow/three-anime-style), [glb2pixel](https://github.com/CodeByPinar/glb2pixel), [Oil Paint](https://patch.gg/blendi/oil-paint), [claymation](https://github.com/fournarin/claymation)
- Clothes from patterns: [GarmentCode](https://github.com/maria-korosteleva/GarmentCode). Timber houses: [Fachwerk3D](https://github.com/maxliebscher/Fachwerk3D). Exact hard parts: [build123d](https://github.com/build123d/build123d). Whole landscapes: [Infinigen](https://github.com/princeton-vl/infinigen)
- Real things as models: [Meshroom](https://github.com/alicevision/Meshroom), [COLMAP](https://github.com/colmap/colmap/blob/main/doc/tutorial.rst), [Poly Haven's course on capture](https://polyhaven.com/learn/photogrammetry)
- Models from pictures: [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) (read its licence, it excludes some countries), [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), [Pixal3D](https://github.com/TencentARC/Pixal3D). Useful for small props, weak for people
- Assets that run well: [Khronos guidelines](https://github.com/KhronosGroup/3DC-Asset-Creation/blob/main/asset-creation-guidelines/RealtimeAssetCreationGuidelines.md), [gltfpack](https://github.com/zeux/meshoptimizer/blob/master/gltf/README.md)

## 5. Feeling, choice and the player's mind

- Why people play and keep playing: [Ryan, Rigby and Przybylski, the pull of games](https://selfdeterminationtheory.org/wp-content/uploads/2020/10/2006_RyanRigbyPrzybylski_MandE.pdf) (being able, being free, being with others)
- [The first hour](https://www.microsoft.com/en-us/research/publication/the-first-hour-experience-how-the-initial-play-can-engage-or-lose-new-players/): how the beginning wins or loses people
- [Do tutorials help? 45,000 players in three games](https://grail.cs.washington.edu/wp-content/uploads/2015/08/andersen2012tio.pdf): they help complex games, hardly simple ones
- [*Frostpunk*: choices that hurt](https://www.gamedeveloper.com/design/ethically-designing-unethical-worlds)
- [*Thronefall*: small and deep](https://www.gamedeveloper.com/design/mastering-minimalism-and-layering-complexity-with-strategy-game-thronefall)
- [*Slay the Spire*: listening to numbers without obeying them](https://www.gamedeveloper.com/design/how-i-slay-the-spire-i-s-devs-use-data-to-balance-their-roguelike-deck-builder)
- Places people love to look at: [Manor Lords](https://store.steampowered.com/app/1363080/Manor_Lords/), [Anno's carts](https://www.anno-union.com/devblog-pushing-carts/), [Against the Storm's devlogs](https://eremitegames.com/devlog-1/), [Norland](https://store.steampowered.com/app/1857090/Norland/)

## 6. Interface

- [Clash of Clans redraws its interface](https://supercell.com/en/games/clashofclans/blog/news/weve-revamped-the-clash-of-clans-user-interface/)
- Looking something up without losing your place: [Factorio](https://www.factorio.com/blog/post/fff-423), [numbers people can use](https://www.factorio.com/blog/post/fff-408)
- Showing stores and production: [Against the Storm](https://eremitegames.com/ats-quality-of-life-update-2/), [Anno 1800](https://www.anno-union.com/updates/game-update-6-december-10-2019/)
- Teaching by doing: [Age of Empires IV, Art of War](https://www.ageofempires.com/news/quickstart-guide-age-of-empires-iv/)
- For everyone: [size of targets](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html), [text that grows](https://www.w3.org/WAI/WCAG22/Understanding/resize-text.html), [other ways than dragging](https://www.w3.org/WAI/WCAG22/Understanding/dragging-movements.html), [taking back a tap](https://www.w3.org/WAI/WCAG22/Understanding/pointer-cancellation.html)
- What good looks like: [Apple's Design Awards](https://developer.apple.com/design/awards/)

## 7. Sound

**Studied: how others build it**
- Layers of a weapon: [Chivalry 2](https://chivalry2.com/2022/06/24/chivalry-2-audio-with-buckley-twitch-stream-recap/). Materials: [Bannerlord](https://www.taleworlds.com/en/Games/Bannerlord/Blog/95). Places with their own signals: [For Honor](https://mcvuk.com/development-news/drums-of-war-for-honors-audio-design/)
- Armies from above: [Total War](https://www.asoundeffect.com/total-war-sound/). Zooming out: [Civilization VII](https://www.asoundeffect.com/civilization-vii-game-audio/). A clear mix: [Pathfinder](https://habr.com/en/companies/vk/articles/440894/)
- Weather, forest, night: [The Witcher 3](https://www.asoundeffect.com/the-witcher-3-sound/). Real bows and doors: [Kingdom Come: Deliverance II](https://www.gamesradar.com/games/rpg/we-were-having-so-much-fun-trying-not-to-overdo-it-kingdom-come-deliverance-2-devs-talk-us-through-the-medieval-spice-that-brought-the-rpgs-sound-to-life/), [Robin Hood](https://designingsound.org/2010/06/08/exclusive-interview-with-ann-scibelli-sound-designer-on-robin-hood/)
- [Factorio's sound](https://factorio.com/blog/post/fff-396) and [its music](https://factorio.com/blog/post/fff-407), [Manor Lords' composers](https://pressurecookerstudios.co.za/manor-lords-original-soundtrack/)
- Recording medieval weapons: [Still North](https://www.asoundeffect.com/kickstarting-a-medieval-sound-effect-library/), [344 Audio, blades](https://sonniss.com/sound-effects/historical-weapons-vol-1/) and [shields](https://sonniss.com/sound-effects/historical-weapons-vol-2/). [An arrow's shot, measured](https://www.sciencedirect.com/science/article/pii/S1877705812017043)

**Where sounds come from** (none are in this repository)
| Source | Rights as we read them | Note |
|---|---|---|
| [Sonniss GDC bundles](https://gdc.sonniss.com/) | Free in games, not to be sold on | Best quality for weapons and armour |
| [Versilian VCSL](https://github.com/sgossner/VCSL) and [VSCO 2](https://versilian-studios.com/vsco-community/) | CC0 | Harp, drums, recorders, bells |
| [Work With Sounds on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:WWS_Blacksmith8217sanvil.ogg) | CC BY 4.0 | Real old trades: anvil, bellows, mill, saw |
| [aporee sound maps](https://archive.org/details/radio-aporee-maps) | Each its own, many public domain | Real places, birds, water |
| [USC and Sunset film library](https://archive.org/details/sound-effect-libraries-red-gold-sunset-editorial) | Marked CC0, true owner of single reels unproven | Fine for trying out; check before you sell |
| [Medieval weapon recordings](https://github.com/PanderMusubi/sound-effects-library-weapons) | CC0 | A real axe on a real sword |
| [BigSoundBank](https://bigsoundbank.com/) | CC0 | Asks programs not to download: a person can take many at once with a free account |
| [Freesound](https://freesound.org/) | Each sound its own licence | Go slowly; it blocks programs that ask too fast |
| [OpenGameArt](https://opengameart.org/) | Each its own licence | Doesn't allow AI agents; go there yourself |

Be a good guest: read a site's `robots.txt` and terms, ask one thing at a time, and take a no for a no.

## 8. Rights

- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [CC0](https://creativecommons.org/publicdomain/zero/1.0/), [Sonniss' licence](https://sonniss.com/gdc-bundle-license/), [Poly Haven](https://polyhaven.com/license), [ambientCG](https://docs.ambientcg.com/license/)
- For every asset write down: source, link, licence, date, what you changed. Four separate questions: the code, the model's weights, the data it learned from, and what comes out of it.
- Avoid anything marked NC (not commercial), ND (no changes) or without a licence if you ever want to sell your work.
