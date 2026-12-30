"""Does a film stutter?  third_party/venv/Scripts/python.exe dev/stutter.py FILM.mp4 [...] [--start SECONDS]

Follows what moves fastest from picture to picture (optical flow) and compares every step with the two beside it. Smooth movement gives steps like 26 35 43 50 53 51, a stutter 11 19 11 28 11 19.
  alternating   how often the steps go big, small, big: a few percent is chance, 70 to 80 percent is a part of the picture that is drawn for every other picture only
  unevenness    how far a step usually is from the mean of its neighbours: under 6 percent is smooth
Between 25 and 50 percent it only says "look": somebody who hardly moves, or a thin line before a post, disturbs the measuring.
On 28 December shadows were drawn for every other picture to save time. People moved smoothly and their shadows jumped beside them, and in four rounds the judges called the people jerky before
anybody measured the film itself. Show no film to a judge that has not passed here. Exit code 1 if one stutters.
"""
import sys
import cv2, numpy as np
a = sys.argv[1:]; start = float(a.pop(a.index("--start") + 1)) if "--start" in a else 0.0; bad = 0
for f in [q for q in a if q != "--start"]:
    c = cv2.VideoCapture(f); fps = c.get(cv2.CAP_PROP_FPS); c.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps)); prev = None; S = []
    while len(S) < 380:
        ok, im = c.read()
        if not ok: break
        im = im[:, : im.shape[1] // 2] if im.shape[1] > im.shape[0] * 1.5 else im; g = cv2.cvtColor(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))), cv2.COLOR_BGR2GRAY)
        if prev is not None: fl = cv2.calcOpticalFlowFarneback(prev, g, None, .5, 4, 21, 3, 5, 1.1, 0); m = np.linalg.norm(fl, axis=2).ravel(); S.append(np.sort(m)[-max(400, m.size // 170):].mean())
        prev = g
    S = np.array(S[2:]); a_ = S[1:-1] - (S[:-2] + S[2:]) / 2; moving = S[1:-1] > max(1.0, np.median(S) * .5); sign = np.sign(a_) * (np.abs(a_) > .12 * S[1:-1]); alt = float(np.mean((sign[1:] * sign[:-1] < 0)[moving[1:]])) * 100 if moving.any() else 0.0; rough = float(np.median(np.abs(a_[moving]) / S[1:-1][moving])) * 100 if moving.any() else 0.0
    wrong = alt > 50; bad += wrong; look = alt > 25 or rough > 12; print(f"{f[-60:]:60} alternating {alt:3.0f}%, unevenness {rough:4.1f}%" + ("   <-- stutters" if wrong else "   look" if look else ""), flush=True)
print(f"{bad} stutter"); sys.exit(1 if bad else 0)
