"""Studio sheets and prompts for repainting the villagers as photographs.

python art/paint.py sheets NAME ...   renders art/studio/NAME_{front,back,sides}.png and writes art/prompts/dress_NAME_*.txt
python art/paint.py paint NAME ...    asks Astra for art/refs/dress_NAME_{front,back,sides}.png (front first, then the others with the front as reference)
"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
root = Path(__file__).resolve().parent; proj = root.parent; BL = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"; SPAN = {"boy": 1.96, "girl": 1.96}      # metres of height a studio sheet covers; 1.86 for grown-ups
from cast import CAST, ORDERED
span = lambda n: SPAN.get(n, 1.96 if CAST[n]["height"] < 1.45 else 1.86)
WHO = {
 "miller": "a heavy-set miller of about sixty around the year 1340. He wears an undyed oatmeal wool tunic, coarsely hand-woven and fulled, sleeves pushed up his forearms, dusted with pale flour on chest, shoulders and sleeves. Over it a plain white linen waist apron tied with a linen band, creased, floury, with grey smudges and a neatly hand-stitched hem. On his head a close white linen coif with fine seams, slightly grubby, tied under the chin with a narrow linen string. Brown wool hose. Scuffed brown leather ankle shoes whitened by flour. Strong bare forearms and working hands.",
 "smith": "a broad-shouldered blacksmith of about forty around the year 1340. He wears a dark brown-black coarse wool tunic with short sleeves rolled up above the elbows, worn and singed. Over it a long heavy cowhide apron with a bib and two leather neck straps: thick, cracked, scorched and soot-blackened leather with burn marks, riveted corners and coarsely stitched edges, tied at the waist with a leather thong. Charcoal wool hose. Dark scuffed calf-high leather boots. Strong bare forearms smudged with soot. Short black hair and stubble.",
 "farmer": "a lean farm labourer of about forty around the year 1340. He wears a moss-green hand-woven wool tunic with a visible coarse weave, slightly fulled and worn, a hand-stitched neckline with a narrow facing, small visible stitches along shoulder and sleeve seams, a frayed and mud-stained hem and plain cuffs. The edge of a linen shirt shows at the neck. A brown leather belt with an iron buckle and a small tan leather purse. Ochre-brown wool hose with natural wrinkles at knee and ankle. Low scuffed brown leather turnshoes. A broad-brimmed hat of plaited straw. Weathered working hands.",
 "carter": "a weather-beaten carter of about forty-five around the year 1340. He wears a blue-grey woad-dyed wool tunic, the dye faded and uneven, with hand-stitched seams. Round his shoulders a russet-red thick wool hood pushed back, its shoulder cape and neck lying in soft heavy folds, with a hand-stitched edge. A broad dark leather belt with an iron buckle and a brown leather purse with a flap and toggle. Grey wool hose. Tan calf-high leather boots, creased and dusty. Brown swept-back hair and a short reddish beard. Working hands.",
 "monk": "a stout monk of about fifty-five around the year 1340. He wears a very dark brown habit of heavy rough wool with wide sleeves, and a matching cowl lying in thick folds round neck and shoulders, slightly faded and rubbed at the edges, with a dusty hem. A belt of undyed twisted hemp rope with a hanging end. Plain dark leather shoes. Thinning grey-brown hair. Soft clean hands.",
 "woman": "a countrywoman of about thirty-five around the year 1340. She wears a woad-blue wool kirtle with a fitted bodice closed down the front with a row of small cloth-covered buttons, hand-stitched seams, narrow sleeves and a slightly muddy hem. A white linen smock shows at the neckline with a fine gathered edge. A cream linen apron, creased, with faint stains and a hand-stitched hem, tied with a linen band. A soft white linen veil over her head, thin crisp linen with visible weave and a narrow rolled hem. Brown leather shoes. Hands of a working woman.",
 "maid": "a young serving woman of about twenty-two around the year 1340. She wears a madder-red wool kirtle with a fitted bodice laced up the front with a pale linen cord through stitched eyelets, narrow sleeves, hand-stitched seams and a slightly dusty hem. A linen smock shows at the neckline with a fine gathered edge. An unbleached linen apron with small gathers at the waistband, creased and lightly floury. Tan leather shoes. Red hair combed back smoothly and pinned in a bun. Hands of a working woman.",
 "goodwife": "a dignified old village woman of about seventy around the year 1340. She wears a plum-brown wool gown of good thick cloth, hand-stitched seams, narrow sleeves and a dusty hem. A white linen wimple wrapped round throat and chin and a long white linen veil over her head, soft fine linen with visible weave and narrow rolled hems. A narrow dark leather girdle with a small buckle and a brown leather purse. Dark leather shoes. Old hands with thin skin, veins and age spots.",
 "boy": "a farm boy of about nine around the year 1340, fully clothed. He wears a mustard-yellow wool tunic with a neat patch near the hem and another at one elbow, hand-stitched seams and muddy hem. The edge of a linen shirt shows at the neck. A narrow brown leather belt with a small iron buckle. Thick dark brown wool hose with a darned knee. Scuffed brown leather shoes. Tousled dark blond hair.",
 "girl": "a village girl of about eight around the year 1340, fully clothed. She wears a russet-orange wool dress with long narrow sleeves, hand-stitched seams, and a slightly muddy hem. A white linen smock shows at the neck. A narrow tan leather belt with a small buckle. Thick cream wool stockings. Small brown leather shoes. Dark blond hair combed back and pinned in a bun.",
}
WHO.update({n: o["what"] for n, o in ORDERED.items()})
KEEP = "Keep the figure exactly where it is: identical outline, identical pose, identical size and position in the frame, identical arms, hands, fingers, legs and feet, every garment edge in exactly the same place, and every fold and crease of the cloth exactly where the render has it. Do not move, resize, crop, turn or re-pose anything, and do not add objects that stick out beyond the outline. Same image format, same plain mid-grey background."
LIGHT = "Light: completely flat, soft, even studio light from the camera direction, no cast shadows, no strong highlights, only soft natural shading inside the folds. Orthographic look, no perspective. Sharp focus everywhere, high detail in cloth, leather, skin and hair. No text, no props."
def prompts(n):
    front = f"Repaint the attached 3D render as a real photograph of a real person in real clothes, seen straight from the front. {KEEP}\n\nThe person: {WHO[n]} Keep the face as it is.\n\n{LIGHT}\n"
    same = "The second attached image is the finished photograph of the same person from the front: use exactly the same clothes, colours, cloth, stains, leather, skin and hair, continued round the body."
    back = f"Repaint the first attached 3D render as a real photograph of a real person in real clothes, seen straight from behind. {KEEP}\n\n{same}\n\nThe person: {WHO[n]} From behind, show natural centre-back details such as seams and the back of the head as it would really look.\n\n{LIGHT}\n"
    sides = f"Repaint the first attached 3D render as a real photograph. It shows the same person twice, side by side: once from their left side and once from their right side. Keep both figures. {KEEP}\n\n{same}\n\nThe person: {WHO[n]}\n\n{LIGHT}\n"
    return dict(front=front, back=back, sides=sides)
def render(n):
    t = time.time(); npz = proj / ".agents" / f"pp_{n}.npz"; out = proj / ".agents" / f"studio_{n}"; subprocess.run([sys.executable, "dev/parts.py", n, str(npz)], cwd=proj, check=True)
    for size, views in (("1024x1536", ["front:0", "back:180"]), ("768x1024", ["left:90", "right:-90"])):
        subprocess.run([BL, "-b", "--factory-startup", "-P", "art/sheet.py", "--", str(npz), str(out), str(span(n)), *views], cwd=proj, env={**os.environ, "SHEET": size}, check=True, capture_output=True)
    (root / "studio").mkdir(exist_ok=True); grey = lambda p: (lambda im: (lambda b: (b.alpha_composite(im), b.convert("RGB"))[1])(Image.new("RGBA", im.size, (150, 150, 150, 255))))(Image.open(p).convert("RGBA"))
    for v in ("front", "back"): grey(out / f"{v}.png").save(root / "studio" / f"{n}_{v}.png")
    s = Image.new("RGB", (1536, 1024)); s.paste(grey(out / "left.png"), (0, 0)); s.paste(grey(out / "right.png"), (768, 0)); s.save(root / "studio" / f"{n}_sides.png")
    for k, p in prompts(n).items(): (root / "prompts" / f"dress_{n}_{k}.txt").write_text(p, encoding="utf-8")
    print(f"{n}: studio sheets {time.time() - t:.0f}s", flush=True)
def ask(name, refs):
    for go in range(2):
        r = subprocess.run([sys.executable, "art/astra.py", name, f"art/prompts/{name}.txt", *map(str, refs)], cwd=proj, capture_output=True, text=True); print((r.stdout + r.stderr[-300:]).strip(), flush=True)
        if r.returncode == 0: return True
    return False
def person(n):
    front = root / "refs" / f"dress_{n}_front.png"
    if not front.exists() and not ask(f"dress_{n}_front", [root / "studio" / f"{n}_front.png"]): return
    for v in ("back", "sides"):
        if not (root / "refs" / f"dress_{n}_{v}.png").exists(): ask(f"dress_{n}_{v}", [root / "studio" / f"{n}_{v}.png", front])
if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex: list(ex.map(render if sys.argv[1] == "sheets" else person, sys.argv[2:]))
