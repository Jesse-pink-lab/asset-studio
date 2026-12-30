"""Sounds that answer something that happens: python art/sounds_loose.py -> assets/audio/{knock,crock,gittern}.wav

The gittern is played stroke for stroke with the boy's movement: 8 seconds, a chord every two, plucked with the fingers."""
from pathlib import Path
import wave
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
out = Path(__file__).resolve().parent.parent / "assets/audio"; SR = 32000; rng = np.random.default_rng(11); T = lambda s: np.arange(int(s * SR)) / SR
def band(x, lo, hi): return sosfilt(butter(2, [lo / (SR / 2), hi / (SR / 2)], "band", output="sos"), x)
def low(x, f): return sosfilt(butter(2, f / (SR / 2), "low", output="sos"), x)
def save(name, x, peak=.8):
    x = np.asarray(x, float); x = x - x.mean(); x = x / (np.abs(x).max() + 1e-9) * peak
    with wave.open(str(out / f"{name}.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x * 32767).astype("<i2").tobytes())
    print(f"{name}: {len(x) / SR:.1f}s")
# Wood on trodden earth: a dull body, a short clack of boards.
t = T(.45); save("knock", low(rng.normal(0, 1, len(t)), 700) * np.exp(-t * 60) * 1.6 + np.sin(2 * np.pi * 118 * t * (1 - .25 * t)) * np.exp(-t * 24) + .5 * np.sin(2 * np.pi * 263 * t) * np.exp(-t * 34) + .35 * np.sin(2 * np.pi * 421 * t) * np.exp(-t * 48), .75)
# Earthenware: one crack, then pieces settling.
t = T(1.1); x = band(rng.normal(0, 1, len(t)), 900, 9000) * np.exp(-t * 70) * 1.6
for k in range(26): i = int((.004 + .7 * rng.beta(1.1, 4.5)) * SR); u = T(.09); f = rng.uniform(1500, 6200); y = rng.uniform(.15, .8) * np.exp(-k * .035) * (np.sin(2 * np.pi * f * u) + .5 * np.sin(2 * np.pi * f * 1.53 * u)) * np.exp(-u * rng.uniform(70, 170)); x[i:i + len(y)] += y[: len(x) - i]
save("crock", x, .8)
# Metal: a pot or a pan, its tones not in tune with each other, and the clack of the blow.
t = T(1.6); x = band(rng.normal(0, 1, len(t)), 1800, 9000) * np.exp(-t * 140) * .8
for f, g, d in ((412, 1.0, 5.5), (1034, .75, 7.5), (1189, .4, 9), (1876, .5, 12), (2643, .32, 17), (3710, .2, 26)): x += g * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t * d) * (1 + .12 * np.sin(2 * np.pi * rng.uniform(3, 7) * t))
save("clang", x, .7)
# A full sack, a loaf, a saddle: air pushed out of cloth and a dull weight.
t = T(.4); save("thump", low(rng.normal(0, 1, len(t)), 320) * np.exp(-t * 26) * 1.5 + .9 * np.sin(2 * np.pi * 66 * t * (1 - .3 * t)) * np.exp(-t * 20) + band(rng.normal(0, 1, len(t)), 700, 3200) * np.exp(-((t - .03) / .03) ** 2) * .16, .75)
# Stone on earth.
t = T(.3); save("clunk", band(rng.normal(0, 1, len(t)), 500, 4200) * np.exp(-t * 95) * 1.3 + np.sin(2 * np.pi * 640 * t) * np.exp(-t * 80) * .6 + low(rng.normal(0, 1, len(t)), 380) * np.exp(-t * 48), .75)
# ---- Gittern, four gut strings
def string(f, s, bright=.55, hard=1.0):
    n = int(SR / f); b = low(rng.uniform(-1, 1, n * 3), 2600 + 4200 * bright)[n: 2 * n]; b = b - np.roll(b, max(1, int(n * .17))); y = np.zeros(int(s * SR)); y[:n] = b; g = .9962 - .0016 * (f / 440)
    for i in range(n, len(y), n): m = min(n, len(y) - i); p = y[i - n: i]; y[i: i + m] = (g * (.5 * p + .5 * np.r_[y[i - n - 1] if i > n else 0, p[:-1]]))[:m]
    return y * hard
N = lambda k: 440 * 2 ** ((k - 69) / 12); chords = [(62, 65, 69, 74), (60, 64, 67, 72), (57, 60, 64, 69), (60, 64, 67, 72)]; tune = [74, 72, 69, 72, 76, 74, 72, 67, 69, 72, 69, 64, 67, 72, 71, 72]; L = 8.0; x = np.zeros(int((L + 2.2) * SR))
# The moments come from the boy's own fingers (art/build/clips/boy@lute.npz): a pinch of bass and tune on the first beat, thumb on the second, tune, a light pickup.
import json
beats = json.loads(str(np.load(Path(__file__).resolve().parent / "build/clips/boy@lute.npz")["events"]))["plucks"]
def pluck(at, k, long, bright, hard):
    a = int((at + rng.uniform(0, .002)) * SR); y = string(N(k), long, bright, hard); x[a: a + len(y)] += y[: len(x) - a]
for i, at in enumerate(beats):
    c, b = chords[i // 4], i % 4
    if b == 0: pluck(at, c[0] - 12, 2.0, .35, .85); pluck(at + .006, tune[i], 2.0, .62, 1.0); pluck(at + .016, c[1], 1.8, .5, .42); pluck(at + .024, c[2], 1.8, .5, .42)
    elif b == 1: pluck(at, c[0], 1.7, .38, .72); pluck(at + .012, tune[i], 1.6, .55, .50)
    elif b == 2: pluck(at, tune[i], 1.8, .62, .84); pluck(at + .010, c[1], 1.5, .48, .34)
    else: pluck(at, tune[i], 1.3, .58, .52)
body = .7 * band(x, 180, 420) + x; room = fftconvolve(body, rng.normal(0, 1, int(.5 * SR)) * np.exp(-T(.5) * 9) * .02)[: len(x)]; save("gittern", (body + room) * np.r_[np.ones(int(L * SR)), np.linspace(1, 0, len(x) - int(L * SR)) ** 2], .7)
# A footstep on trodden earth: heel, then the roll of the sole over grit.
t = T(.26); heel = low(rng.normal(0, 1, len(t)), 420) * np.exp(-t * 55) * 1.5 + .6 * np.sin(2 * np.pi * 82 * t) * np.exp(-t * 40); grit = band(rng.normal(0, 1, len(t)), 1500, 6500) * np.exp(-((t - .075) / .045) ** 2) * (.4 + .6 * (rng.random(len(t)) > .7)) * .22
save("step", heel + grit, .7)
