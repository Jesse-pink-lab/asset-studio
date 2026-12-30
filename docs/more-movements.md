# The format of a movement in assets/takes

A `.npz` file with
- `R` [pictures, joints, 3, 3]: each joint turned from a standing T-pose, in world space
- `P` [pictures, joints, 3]: where each joint is, in metres, Y up, looking to +Z
- `names`: the joints (Hips, Spine1, Spine2, Chest, Neck1, Head, LeftShoulder, LeftArm, LeftForeArm, LeftHand, LeftLeg, LeftShin, LeftFoot, LeftToeBase and the same for Right)
- `fps`

This is what Kimodo-SOMA-RP writes. In a settings file:
```json
{"from": "labourer", "clips": ["take"],
 "take": {"name": "talk_man_2", "from": 0.4, "to": 4.4, "hit": 0},
 "frames": {"take": 81}, "draw": {"take": 9}, "tools": {"take": []}}
```
- `from`, `to`: which seconds of the movement.
- `frames`: how many pictures the clothes are simulated for (about 20 a second); `draw`: how many of them are drawn.
- `hit`: for a blow or a fall, the second in which it lands. Pictures are then drawn closer together around it.
- `warp`: `[[time shown, time in the movement], ...]` to hold a moment or make a blow faster. See `raider-hit.json`.
- `"clips": ["die"]` plays once and stays down.
