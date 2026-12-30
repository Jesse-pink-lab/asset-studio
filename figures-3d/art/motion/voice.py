"""How a real storyteller speaks, moment by moment: the mouths of the villagers follow it. Writes src/life/speech.ts.

third_party/venv/Scripts/python.exe art/motion/voice.py      (only these numbers are kept, never the sound)
  speech   how loud he is (the jaw)
  wide     what the vowel does to the lips: +1 drawn wide as in "ee", -1 round as in "oo"; from the second formant
  shut     1 where the lips close for a moment between two syllables (m, b, p)
"""
import subprocess, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import lfilter
root = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(root / "art/motion"), str(root / "art")]; FILM, START, SECS, RATE = "story_kurunmi.webm", 284.0, 32.9, 25
def sound(rate, filt): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", str(START), "-t", str(SECS), "-i", str(root / "third_party/footage" / FILM), "-vn", "-ac", "1", "-ar", str(rate), "-af", filt, "-f", "s16le", "-"], capture_output=True, check=True).stdout, np.int16).astype(float) / 32768
x = sound(16000, "highpass=f=250,lowpass=f=3200"); n = 16000 // RATE; e = np.sqrt(np.convolve(x ** 2, np.ones(n) / n, "same"))[n // 2::n]; floor, top = np.percentile(e, 12), np.percentile(e, 94); v = np.clip((e - floor) / (top - floor), 0, 1.15) ** .75
def formants(w, sr, order=12):
    """The resonances of the mouth in one short piece of sound (Hz), from linear prediction."""
    w = w * np.hamming(len(w)); r = np.correlate(w, w, "full")[len(w) - 1:len(w) + order]
    if r[0] < 1e-9: return []
    r[0] *= 1.0001; a = np.r_[1.0, -np.linalg.solve(r[np.abs(np.subtract.outer(np.arange(order), np.arange(order)))], r[1:])]; z = np.roots(a); z = z[z.imag > .01]; f = np.angle(z) * sr / 2 / np.pi; b = -np.log(np.abs(z)) * sr / np.pi
    return sorted(f[(b < 420) & (f > 180) & (f < 4300)])
SR = 10000; y = lfilter([1, -.95], 1, sound(SR, "highpass=f=90,lowpass=f=4700")); half = int(.014 * SR); F = np.full((len(v), 2), np.nan)
for i in range(len(v)):
    c = int((i + .5) / RATE * SR); got = []
    for d in (-.010, 0, .010):      # three looks at each moment; the middle one counts
        k = c + int(d * SR); w = y[max(0, k - half):k + half]
        if len(w) < half: continue
        f = formants(w, SR)
        if len(f) > 1: got.append((f[0], f[1] if f[1] > f[0] + 250 or len(f) < 3 else f[2]))
    if got and v[i] > .16: F[i] = np.median(np.array(got), 0)
ok = np.isfinite(F[:, 1]); f2 = np.interp(np.arange(len(v)), np.flatnonzero(ok), F[ok, 1]); lo, mid, hi = np.percentile(F[ok, 1], (10, 50, 90)); wide = np.where(f2 > mid, (f2 - mid) / (hi - mid), (f2 - mid) / (mid - lo)); wide = gaussian_filter1d(np.clip(wide, -1.2, 1.2), .7) * np.clip(v / .25, 0, 1); wide = np.clip(wide, -1, 1)
# Lips meet in the short dips between two loud syllables: a stop is a sudden drop for 40 to 160 ms and a burst after it.
near = np.minimum(np.r_[np.zeros(4), maximum_filter1d(v, 4)[:-4]], np.r_[maximum_filter1d(v, 4)[4:], np.zeros(4)]); dip = (v < .8 * near) & (near > .32) & (v <= np.r_[v[1:], 1]) & (v <= np.r_[1, v[:-1]]); shut = np.zeros(len(v)); at = np.flatnonzero(dip); burst = np.array([v[min(i + 2, len(v) - 1)] - v[i] for i in at]); shut[at[burst > np.percentile(burst, 55)]] = 1; shut = np.maximum(shut, .45 * np.maximum(np.r_[shut[1:], 0], np.r_[0, shut[:-1]]))
import jobs_real
t0, t1 = jobs_real.FILMS["tell"]["at"]; print(f"{len(v)} values, speaking {np.mean(v > .25) * 100:.0f}% of the time, {np.sum((v[1:-1] > v[:-2]) & (v[1:-1] > v[2:]) & (v[1:-1] > .3)) / SECS:.1f} peaks a second; F1 {np.nanpercentile(F[:, 0], (10, 50, 90)).round()} F2 {np.nanpercentile(F[:, 1], (10, 50, 90)).round()} Hz; lips meet {np.sum(shut == 1) / SECS:.1f} times a second")
quiet = np.flatnonzero(gaussian_filter1d(v, 1.5) < .2); runs = np.split(quiet, np.flatnonzero(np.diff(quiet) > 1) + 1); print("pauses over 0.3 s, seconds of the film:", [(round(r[0] / RATE, 1), round(len(r) / RATE, 1)) for r in runs if len(r) > .3 * RATE])
short = lambda a: "[" + ", ".join(f"{q:.2f}".rstrip("0").rstrip(".").replace("-0.", "-.").replace("0.", ".") if abs(q) >= .005 else "0" for q in a) + "]"
(root / "src/life/speech.ts").write_text("// Written by art/motion/voice.py from the sound of a real storyteller, " + f"{RATE} values a second. Do not edit.\nexport const RATE = {RATE};\n/** The storyteller's own movement begins at this second. */\nexport const TALE = {t0};\n/** How loud. */\nexport const speech: number[] = {short(v)};\n/** Lips drawn wide (1) or round (-1) by the vowel. */\nexport const wide: number[] = {short(wide)};\n/** Lips closed for a moment. */\nexport const shut: number[] = {short(shut)};\n", encoding="utf8")
