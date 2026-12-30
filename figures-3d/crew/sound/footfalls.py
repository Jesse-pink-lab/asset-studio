"""Finds the footfalls in a recording of somebody walking and cuts them out whole: from one heel to just before the next, so that no footfall brings a second one along.

python crew/sound/footfalls.py FILE [milliseconds from step to step]    lists them: when, how loud, how quiet before the heel, how loud ball and scuffs are against it
"""
import subprocess, sys; from pathlib import Path; import numpy as np
from scipy.signal import butter, sosfiltfilt, stft, find_peaks
SR = 44100; HEEL = int(.012 * SR)      # every footfall begins this long before the heel touches; the page counts on it (play/src/sound.js)
dB = lambda v: 20 * np.log10(np.maximum(v, 1e-9))
def load(f):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True); return np.frombuffer(r.stdout, np.float32).astype(np.float64)
def band(a, lo=None, hi=None, n=2):
    if lo: a = sosfiltfilt(butter(n, lo, "hp", fs=SR, output="sos"), a)
    if hi: a = sosfiltfilt(butter(n, hi, "lp", fs=SR, output="sos"), a)
    return a
def level(a, ms=5): n = max(1, int(SR * ms / 1000)); return np.sqrt(np.convolve(a * a, np.ones(n) / n, "same") + 1e-14)
def strikes(a, least=.35):
    """Where it suddenly gets louder in all bands together: (millisecond, how suddenly, how loud)."""
    f, _, Z = stft(a, SR, nperseg=512, noverlap=512 - 44, boundary=None); m = np.log10(np.abs(Z) ** 2 + 1e-9); B = np.array([m[(f >= lo) & (f < hi)].mean(0) for lo, hi in ((90, 250), (250, 600), (600, 1400), (1400, 3200), (3200, 7000))]); d = np.r_[np.zeros(17), np.maximum(B[:, 12:] - B[:, :-12], 0).mean(0)]; P, _ = find_peaks(d, height=least, distance=45); e = dB(level(a, 8))[::44]; return [(int(p), float(d[p]), float(e[p:p + 45].max())) for p in P if p + 45 < len(e)]
def heels(a, pace, least=.68, most=1.45):
    """The best chain of heels through all strikes: loud and sudden ones, at even distances."""
    H = strikes(a); t, s, l = (np.array(x) for x in zip(*H)); w = s + .9 * np.clip((l - np.median(l)) / 10, -1.5, 1.5); best = w.copy(); back = -np.ones(len(H), int)
    for i in range(len(H)):
        for j in range(i - 1, -1, -1):
            g = t[i] - t[j]
            if g < pace * least: continue
            if g > pace * most: break
            c = best[j] + w[i] + 1.1 - 3 * abs(np.log(g / pace))
            if c > best[i]: best[i], back[i] = c, j
    out, i = [], int(np.argmax(best))
    while i >= 0: out.append(H[i]); i = back[i]
    return out[::-1]
def touch(a, at):
    """The sample at which the heel first touches: the high part of the sound rises out of what was there before."""
    i = max(0, at - int(.045 * SR)); h = level(band(a[i:at + int(.03 * SR)], 700), 1.2); return i + int(np.argmax(h > max(h.max() * .14, np.median(h[:int(.015 * SR)]) * 2.5)))
def footfalls(a, pace, long=.50, low=45, **k):
    """-> the recording without rumble, and its footfalls: at (sample), long (samples), and in dB against the heel: before, ball, later."""
    b = band(a, low); C = heels(b, pace, **k); out = []
    for i, (t, sudden, _) in enumerate(C):
        at = touch(b, t * 44); nxt = C[i + 1][0] * 44 if i + 1 < len(C) else len(b); n = min(int(long * SR), nxt - at - int(.030 * SR))
        if n < .30 * SR or at < SR // 4: continue
        e = dB(level(b[at - HEEL:at + n], 6))[::44]; h = e[:60].max(); out.append(dict(at=at, long=n, heel=h, before=dB(level(b[at - int(.09 * SR):at - int(.018 * SR)], 6)).max() - h, ball=e[62:190].max() - h, later=e[190:].max() - h))
    return b, out
def cut(b, u, fall):
    """One footfall as a sound of its own; its last `fall` seconds die away."""
    s = b[u["at"] - HEEL:u["at"] + u["long"]].copy(); n, m = int(.008 * SR), int(fall * SR); s[:n] *= np.linspace(0, 1, n) ** 2; s[-m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2; return s
if __name__ == "__main__":
    b, U = footfalls(load(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 540); m = np.median([u["heel"] for u in U]); print(f"{len(U)} footfalls, one every {np.median(np.diff([u['at'] for u in U])) / SR:.2f} s")
    for u in U: print(f"{u['at'] / SR:8.2f} s   heel {u['heel'] - m:5.1f}   before it {u['before']:4.0f}   ball {u['ball']:4.0f}   later {u['later']:4.0f}   {u['long'] / SR:.2f} s long")
