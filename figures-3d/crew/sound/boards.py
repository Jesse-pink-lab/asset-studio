"""His boots on boards: the recipe and the choice of recordings are ChatGPT 6.3 Astra's (its own script, crew/logs/boots_astra.md, without its stone).
A step is the knock of a wooden patio (407450) with, under it, a leather boot settling on wood (405112); on the jetty the low swing of a real dock comes with it (275252). Every number is a place in a recording, in milliseconds."""
import numpy as np; from functools import lru_cache; from pathlib import Path; from scipy.signal import butter, sosfilt, resample_poly; from footfalls import load, SR
WAV = Path(__file__).resolve().parent / "source/wav"; ms = lambda n: round(n * SR / 1000); read = lru_cache(None)(lambda k: load(WAV / f"{k}.wav")); norm = lambda x: x / np.linalg.norm(x); peak = lambda x: np.max(abs(x)); filt = lambda x, hz, kind="highpass", order=2: sosfilt(butter(order, hz, fs=SR, btype=kind, output="sos"), x); speed = lambda x, pct: resample_poly(x, 100, pct) if pct != 100 else x.copy()
PATIO = [3221, 3800, 5472, 6027, 6554, 7164, 7608, 8306, 9263, 10361, 10868, 11438, 12740, 13921, 16079, 16617, 17171, 17702, 18227, 18738, 19300, 19827, 20897]; BOOT = [138, 1145, 2195, 3156, 4382, 5632, 6501, 7335, 8786]; DOCK = [795, 1360, 2090, 2731, 3290, 4662, 5270, 5895, 6540]
# which patio board, which boot, and when the ball of the foot follows the heel
WALK = [(0, 3, 56), (3, 1, 63), (5, 6, 65), (6, 8, 54), (2, 0, 57), (13, 2, 64), (14, 4, 61), (15, 5, 59), (16, 7, 52), (17, 3, 61), (18, 6, 54), (19, 1, 58), (21, 2, 60), (22, 4, 66)]; RUN = [(2, 6, 17), (6, 1, 18), (21, 3, 19), (0, 5, 18), (15, 0, 17), (8, 4, 18), (13, 6, 16), (22, 8, 18), (9, 2, 19), (3, 3, 16), (5, 1, 17), (19, 7, 17), (17, 0, 18), (16, 8, 17)]
def fade(x, n): n = ms(n); x[-n:] *= np.cos(np.linspace(0, np.pi / 2, n)) ** 2; return x
def hit(key, point, end, tail, pct, hp):
    """A strike from its first high-frequency edge on, before the much later pressure maximum."""
    raw = read(key)[ms(point) - ms(12):][:ms(24 + end)]; edge = abs(filt(raw, 1100)); lo, hi = ms(10), ms(15); at = lo + np.flatnonzero(edge[lo:hi] >= max(np.median(edge[ms(3):ms(9)]) * 5, edge[lo:hi].max() * .072))[0]; x = filt(raw, hp)[at:at + ms(end)]; x[:9] *= np.linspace(.12, 1, 9); return norm(fade(speed(x, pct), tail))
def under(x, y, delay, gain, ratio):
    """y under x, never louder than `ratio` of the first strike."""
    k = ms(delay); n = max(len(x), len(y) + k); return np.pad(x, (0, n - len(x))) + min(10 ** (gain / 20), ratio * peak(x[:ms(10)]) / peak(y)) * np.pad(y, (k, n - k - len(y)))
def board(take, i, run, jetty):
    p, b, ball = take; x = hit(407450, PATIO[p], 205 if run else 242, 137, (101 if run else 100) + (1, -2, 0, 2, 0)[i % 5], 67); sole = hit(405112, BOOT[b], 160 if run else 215, 99, 105 if run else 96, 48); x = norm(under(x, sole, max(2, ball - np.argmax(abs(sole[:ms(30)])) * 1000 / SR), -3 if run else -4, .54 if run else .63))
    if jetty: o = ms(DOCK[(i * 5 + int(run)) % len(DOCK)]); z = fade(speed(filt(filt(read(275252)[o:o + ms(264)], 51), 355, "lowpass"), (94, 102, 97, 105)[i % 4]), 150); z[:ms(14)] *= np.linspace(0, 1, ms(14)); x = fade(under(x, norm(z), 3, -1.6 if run else -2, .49), 113)
    rms = np.sqrt(np.convolve(x * x, np.ones(ms(8)) / ms(8), "same")); x *= np.interp(np.arange(len(x)), [0, ms(9), ms(24)], [1, 1, min(1, .84 * peak(rms[:ms(18)]) / peak(rms[ms(25):]))]); return np.pad(x, (ms(12), 0))      # some boards speak louder under the ball than under the heel: brought down once
def boards(run=False, jetty=False): return [board(t, i, run, jetty) for i, t in enumerate(RUN if run else WALK)]
