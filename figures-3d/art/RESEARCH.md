# What exists out there, and what we use

Two research agents and one Gemini 4 Neon agent searched in parallel in December 2026. "Claimed" means the source is somebody else's statement
that we did not check ourselves.

## People and movement

| Project | What it is | Verdict |
|---|---|---|
| [NVIDIA Kimodo](https://github.com/nv-tlabs/kimodo) with the [open Qwen text encoder](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter) | Movement from plain words, on this PC, 2.4 GB of graphics memory, no locked model needed | **Used** for jobs without a good recording (`art/motion/dream.py`) |
| [CMU motion capture](http://mocap.cs.cmu.edu) | Real recordings of work, free for any use | **Used** as the base of most jobs |
| [Crafts set](https://zenodo.org/records/6472155) (MINES ParisTech, CC BY 4.0, [paper](https://arxiv.org/abs/2304.03771)) | People at real work in a suit with sensors at every joint: mastic farmer, glassblower, silk weaver, factory workers | **Used** for the sweeper. The best source so far for how work moves: collarbones, wrists and fingers live. How a joint rests is often wrong (an idle wrist bent sideways by 54 degrees); the photographs in the paper put it right |
| [HOLD](https://github.com/rai-opensource/hold) (RAI Institute and Boston Dynamics, CC BY 4.0) | Walking, turning, reaching, carrying, recorded with cameras; no fingers | Read and tried, not in the village yet; meant for carriers and walkers |
| [GNM](https://github.com/google/GNM) (Google) | Head and body model | **Used** for every villager |
| [MuJoCo](https://github.com/google-deepmind/mujoco), [Newton](https://github.com/newton-physics/newton), [ProtoMotions](https://github.com/NVlabs/ProtoMotions) | Physics for robots and characters | Not needed: our own solver (`art/motion/solve.py`) does the balance and effort sums for a whole movement at once |
| [PhysicsNeMo](https://github.com/NVIDIA/physicsnemo) | Machine learning for engineering simulation (air flow, heat, stress) | Does not animate people. Not usable here |
| [nanolize](https://github.com/NVlabs/nanolize) | Turns a brief into a short video, with frame sheets for review | Not a physics tool; we copied its habit of reviewing frame sheets |
| [GEM-X](https://github.com/NVlabs/GEM-X) (NVIDIA) | Video of a person to movement, commercial use allowed | **Used.** Reads smith, mower, storyteller and six more out of films, 3 to 12 minutes each on this PC, and follows them exactly. The best decision of the project: it replaced movements that were computed and looked dead. Its image reader is built like DINOv3; the weights themselves are open |
| [RoboMoCap](https://huggingface.co/datasets/BitRobot/robomocap) | Recorded carrying, CC BY 4.0 | Good for loads; upper body only |
| [Mesh2Motion](https://github.com/Mesh2Motion/mesh2motion-app), [KayKit](https://kaylousberg.itch.io/kaykit-character-animations), [Quaternius](https://quaternius.com) | Free hand-made animations, CC0 | Look weightless next to recordings |
| [InterPrior](https://github.com/Sirui-Xu/InterPrior), [MotionBricks](https://github.com/NVlabs/motionbricks), [FORM-HOI](https://huggingface.co/datasets/nvidia/form-hoi) | People handling objects | No open model hammers or sweeps yet |
| [FashionCraft](https://github.com/opopina/fashioncraft), [ThreadFit](https://github.com/ycwdjb599-hub/ThreadFit) | Garments | Tried the first; our own cloth solver is faster and stays editable |

How the big engines do it: the **tool leads and the hands follow**. Unreal moves weapon bones along with the hands and ends the correction
[at the strike](https://dev.epicgames.com/documentation/unreal-engine/motion-warping-in-unreal-engine); Unity lets
[hand and item swap leadership](https://docs.unity3d.com/Packages/com.unity.animation.rigging@1.3/manual/constraints/MultiReferentialConstraint.html).
Skirts are simulated beforehand and played back as shapes (Kingdom Come: Deliverance II, Unreal's ML Deformer). We do both.

## The world

| Project | What it is | Verdict |
|---|---|---|
| [Dueppel village scans](https://zenodo.org/records/10220457) | 16 scanned houses of a rebuilt village of about 1200 in Berlin | **Take as models** for house shapes. CC BY 4.0, credit "HTW Berlin - DE:HIVE/City Museum Berlin" |
| [3DBigDataSpace](https://zenodo.org/communities/3dbigdataspace) | 2,457 CC0 museum objects: [beehive](https://zenodo.org/records/10350995), [grain chest](https://zenodo.org/records/21377250), [creel basket](https://zenodo.org/records/10386263), [market cross](https://zenodo.org/records/10321414) | Good for props |
| [Medieval Architecture Kit](https://github.com/Lunarsong/medieval-architecture-kit) | 184 timber-frame parts, MIT | Useful, but looks like a fantasy inn |
| TRELLIS.2 through [trellis.cpp](https://github.com/pwilkin/trellis.cpp) | Picture to 3D object, on this PC | Props only; needs 26 to 32 GB of main memory at full size [claimed], more than this PC has free |
| [Poly Haven](https://polyhaven.com/license), [ambientCG](https://docs.ambientcg.com/license/) | CC0 surfaces | **Used** |
| [EZ-Tree](https://github.com/dgreenheck/ez-tree) | Trees, MIT | Candidate for better trees |
| Lyra 2, HY-World 2.0, Hunyuan3D 2.1, Genie 3, WorldGen | World generators | Not usable: licence forbids sale or the EU, no meshes, or not released |

Ten changes the researchers would make, best first: (1) each house one side on the lane, two at right angles, yard and garden behind;
(2) at least five house silhouettes; (3) [no chimneys or glass on cottages](https://archaeology.co.uk/articles/peasant-houses-in-midland-england.htm), smoke through
the thatch; (4) smithy as a real interior with a slag-covered yard; (5) mill after the [Luttrell Psalter](https://commons.wikimedia.org/wiki/File:Psalm_103;_a_watermill_-_Luttrell_Psalter_%28c.1325-1335%29,_f.181_-_BL_Add_MS_42130.jpg);
(6) market stalls of 12 by 8 feet, [as recorded in 1329](https://winslow-history.org.uk/winslow_court_market.shtm), grouped by trade; (7) mud and wear only where use explains it; (8) one readable
event in each yard; (9) every loose object a real body; (10) lanes that bend and end on a landmark, clutter that does not repeat.
