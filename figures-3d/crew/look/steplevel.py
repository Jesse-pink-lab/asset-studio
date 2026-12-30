"""How loud his steps are against the harbour, and how long they ring: python steplevel.py FILE.wav (the page's sound of sound_scenes.json: SOUND=1 node tools/film.mjs OUT.wav ../look/sound_scenes.json 640 360)"""
import sys, wave, subprocess, numpy as np; from scipy.signal import butter, sosfiltfilt
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", sys.argv[1], "-ac", "1", "-ar", "48000", "_new.wav"], check=True); w = wave.open("_new.wav"); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float) / 32768; sr = 48000
band = lambda x, lo, hi: sosfiltfilt(butter(3, [lo, hi], "bp", fs=sr, output="sos"), x); env = lambda x, ms=8: np.sqrt(np.convolve(x * x, np.ones(int(sr * ms / 1000)) / int(sr * ms / 1000), "same") + 1e-12); dB = lambda v: 20 * np.log10(np.maximum(v, 1e-9)); low, mid, high, full = env(band(a, 60, 250)), env(band(a, 400, 2500)), env(band(a, 2500, 9000)), env(a)
def study(n, t0, t1):
    i0, i1 = int(t0 * sr), int(t1 * sr); f = full[i0:i1]; hits = []; k = 0; thr = np.percentile(f, 50) * 2.0
    while k < len(f) - int(.3 * sr):
        if f[k] > thr: j = k + int(np.argmax(f[k:k + int(.06 * sr)])); hits.append(i0 + j); k = j + int(.24 * sr)
        else: k += 48
    if len(hits) < 2: print(n, "too few"); return
    D = lambda e: np.median([dB(np.sqrt((e[h + int(.08 * sr):h + int(.20 * sr)] ** 2).mean())) - dB(e[h - 480:h + 960].max()) for h in hits]); P = lambda e: np.median([dB(e[h - 480:h + 960].max()) for h in hits])
    print(f"{n:16s} {len(hits):2d} steps  peak {P(full):6.1f} dB, harbour between {dB(np.percentile(f, 20)):6.1f}   low {P(low):6.1f}, middle {P(mid):6.1f}, high {P(high):6.1f}   80-200 ms later: low {D(low):5.1f}, middle {D(mid):5.1f}")
t = 0
for n, l in (("walk, deck", 6), ("run, deck", 3.2), ("walk, stone", 6), ("run, stone", 5), ("walk, jetty", 6), ("walk, pontoon", 5)): study(n, t + .6, t + l); t += l
