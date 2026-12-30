"""The question for the reviewer: python factory/make.py NAME ... --brief

The answer comes from a new ChatGPT 6.3 Astra each time, the main reviewer, and then from a new Gemini 4 Neon as a second opinion; neither made the asset or sees
what the other wrote. Each looks at the films itself and files its marks as marks.json next to them. An asset is accepted at 7 or more overall with no fault it calls serious.
"""
import json
from pathlib import Path
here = Path(__file__).resolve().parent; root = here.parent
ASK = {
    "object": ("shape (right parts, right number of them, nothing melted or missing)", "material (does it look like what it is made of, from all sides)", "paint (smears, seams between views, colour on the wrong part)", "size (beside the man)", "believable for a European village about 1340"),
    "animal": ("anatomy", "coat and colour (smears, seams)", "feet (do they stay where they stand)", "gait and rhythm", "weight and life when standing or feeding", "size (beside the man)"),
    "person": ("face", "hands", "clothes (cut, folds, legs showing through)", "skin and hair", "walk and stance", "believable for a European village about 1340"),
    "movement": ("grip", "contact with ground, tool and seat", "weight", "posture", "timing", "clothes (legs showing through, cloth cutting into things)"),
}
def brief(names):
    """One text for one reviewer; up to four assets of one kind keep the comparison fair."""
    from make import Job
    jobs = [Job(n) for n in names]; out = ["You are the reviewer of an asset factory for a realistic medieval village game. You did not make these assets. Your marks decide whether they go into the game, so be strict: 10 could be real footage, 8 a very good current game, 7 good enough, 5 clearly artificial, 3 broken.", "", "Watch each film yourself: whole at normal speed, then the critical passages at 8 pictures a second or more, then pull single frames (ffmpeg is installed) and enlarge what looks doubtful. Do not judge from the contact sheet alone. Before you call something a fault, make sure that it is not the shadow, the man who stands beside the thing for size, or the bare test ground.", "", "Read-only: change nothing in the project apart from the marks files named below. Put your own frames into a new folder under %TEMP% and delete that folder at the end.", ""]
    for j in jobs:
        o = j.order; w = o.get("what") or o.get("words", ""); out += [f"## {j.name} ({j.kind})", f"Ordered: {w}", *(f"{k}: {o[k]}" for k in ("height", "width", "longest", "weight", "matter", "who", "job") if k in o), f"Film: {j.dir / 'film.mp4'}", f"Contact sheet: {j.dir / 'film.png'}", *([f"The photograph it was made from: {j.dir / 'picture.png'}"] if (j.dir / "picture.png").exists() else []), "Give 1 to 10 for: " + "; ".join(ASK[j.kind]) + "; overall.", f"Write your marks to {j.dir / 'marks.json'} as JSON: {{\"marks\": {{\"...\": 0}}, \"overall\": 0, \"faults\": [{{\"what\": \"\", \"where\": \"second and place\", \"serious\": true, \"fix\": \"\"}}], \"praise\": \"\"}}", ""]
    out += ["At the end answer with a short table (asset, overall mark, worst fault) and say which faults are likely to come back in other assets, because those have to be fixed in the factory itself."]; text = "\n".join(out); p = here / "out" / f"brief_{'_'.join(names[:4])}.md"; p.write_text(text, encoding="utf-8"); return text
