"""Synthesises every sound in the village: python art/sounds.py -> assets/audio/*.wav (mono, 16 bit). Loops join without a click."""
from pathlib import Path
import wave
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, fftconvolve
out = Path(__file__).resolve().parent.parent / "assets/audio"; out.mkdir(parents=True, exist_ok=True); SR = 32000
rng = np.random.default_rng(7); T = lambda s: np.arange(int(s * SR)) / SR
def band(x, lo, hi, order=2): return sosfilt(butter(order, [lo / (SR / 2), hi / (SR / 2)], "band", output="sos"), x)
def low(x, f, order=2): return sosfilt(butter(order, f / (SR / 2), "low", output="sos"), x)
def high(x, f, order=2): return sosfilt(butter(order, f / (SR / 2), "high", output="sos"), x)
def noise(s): return rng.normal(0, 1, int(s * SR))
def pink(s):
    n = int(s * SR); f = np.fft.rfftfreq(n, 1 / SR); X = np.fft.rfft(rng.normal(0, 1, n)); X[1:] /= np.sqrt(f[1:]); X[0] = 0; x = np.fft.irfft(X, n); return x / x.std()
def slow(s, f): x = low(noise(s + 4), f)[2 * SR:2 * SR + int(s * SR)]; return x / (np.abs(x).max() + 1e-9)
def loop(x, fade=1.0): n = int(fade * SR); w = np.linspace(0, 1, n); y = x[n:].copy(); y[-n:] = y[-n:] * np.sqrt(1 - w) + x[:n] * np.sqrt(w); return y
def save(name, x, peak=0.8):
    x = np.asarray(x, float); x = x - x.mean(); x = x / (np.abs(x).max() + 1e-9) * peak
    with wave.open(str(out / f"{name}.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x * 32767).astype("<i2").tobytes())
    print(f"{name}: {len(x) / SR:.1f}s")
def reson(x, f, q): w = 2 * np.pi * f / SR; r = np.exp(-w / (2 * q)); return lfilter([1 - r], [1, -2 * r * np.cos(w), r * r], x)
def voice(f0, s, formants, rough=0.15, breath=0.05):
    """A buzzing source through a throat: f0 may be a curve."""
    n = int(s * SR); f = np.broadcast_to(f0, (n,)) * (1 + 0.012 * slow(s, 6) * 1.0); ph = np.cumsum(f) / SR; src = np.power(np.maximum(0, 1 - (ph % 1) * 1.8), 2) - 0.2 + breath * rng.normal(0, 1, n); src *= 1 + rough * np.sign(np.sin(2 * np.pi * ph * 0.5)); y = np.zeros(n)
    for ff, q, g in formants: y += g * reson(src, ff, q)
    return y
hump = lambda t: np.clip(np.sin(np.pi * t / t[-1]), 0, 1)
def env(n, a, r): t = np.arange(n) / SR; T_ = n / SR; return np.clip(t / a, 0, 1) * np.clip((T_ - t) / r, 0, 1)
# ---- Loops ----
s = 13; x = 0.8 * band(noise(s), 250, 1400) * (1 + 0.3 * slow(s, 0.8)) + 0.45 * band(noise(s), 1400, 5200) * (1 + 0.4 * slow(s, 2)) + 0.6 * low(pink(s), 260) * 0.3
for _ in range(520): i = rng.integers(0, len(x) - 4000); f = rng.uniform(380, 1300); t = T(rng.uniform(0.02, 0.07)); x[i:i + len(t)] += rng.uniform(0.2, 0.9) * np.sin(2 * np.pi * f * (1 + 2.2 * t) * t) * np.exp(-t * 55)
save("river", loop(x), 0.6)
s = 20.35; t = T(s); beat = 60 / 6.2 / 24; x = 0.9 * low(noise(s), 90, 3) * 3 * (1 + 0.35 * np.sin(2 * np.pi * t * 1.65)); x += 0.5 * band(noise(s), 500, 4200) * (0.55 + 0.45 * np.maximum(0, np.sin(2 * np.pi * t / beat)) ** 2)
for k in range(int(s / beat * 1.0)):      # paddles meeting the water, pegs meeting cogs
    i = int(k * beat * SR)
    for d, f, g, dec in ((0.0, 170, 0.9, 26), (0.11, 520, 0.35, 60), (0.24, 610, 0.3, 70)): u = T(0.16); j = i + int((d + rng.uniform(-0.01, 0.01)) * SR); y = g * (np.sin(2 * np.pi * f * u) * np.exp(-u * dec) + 0.35 * rng.normal(0, 1, len(u)) * np.exp(-u * dec * 2)); e = min(len(x), j + len(u)); x[max(j, 0):e] += y[: e - max(j, 0)]
for k in range(5): i = int(rng.uniform(0, s - 1.4) * SR); u = T(1.1); f = 240 + 60 * np.sin(2 * np.pi * u * 0.8) + 25 * slow(1.1, 9); y = np.sin(2 * np.pi * np.cumsum(f) / SR); x[i:i + len(u)] += 0.16 * np.sign(y) * np.abs(y) ** 0.4 * env(len(u), 0.2, 0.5) * (0.5 + 0.5 * slow(1.1, 22))
save("mill", loop(x), 0.7)
s = 21; g = 0.45 + 0.55 * np.clip(slow(s, 0.25) * 1.1 + 0.3, 0, 1); save("leaves", loop(band(pink(s), 700, 6500) * g + 0.35 * band(pink(s), 120, 500) * g), 0.5)
s = 9; x = 0.5 * low(noise(s), 160) * 2 * (1 + 0.5 * slow(s, 3)) + 0.12 * band(noise(s), 800, 5000)
for _ in range(330): i = rng.integers(0, len(x) - 3000); u = T(rng.uniform(0.004, 0.02)); x[i:i + len(u)] += rng.exponential(0.45) * rng.normal(0, 1, len(u)) * np.exp(-u * 380)
save("fire", loop(x, 0.6), 0.7)
def chirp(kind):
    if kind == 0: t = T(0.09); return [np.sin(2 * np.pi * np.cumsum(4200 + 1700 * hump(t)) / SR) * hump(t) ** 0.7] * int(rng.integers(3, 7)), 0.13
    if kind == 1: return [(lambda t, f: np.sin(2 * np.pi * np.cumsum(f - 900 * t / t[-1]) / SR) * hump(t))(T(0.16), f) for f in (3300, 2900, 3300, 2700)], 0.22
    if kind == 2: t = T(0.05); return [np.sin(2 * np.pi * np.cumsum(6100 - 2300 * t / t[-1]) / SR) * np.exp(-t * 40)] * int(rng.integers(6, 14)), 0.075
    return [(lambda t, f: np.sin(2 * np.pi * np.cumsum(f + 260 * np.sin(2 * np.pi * 28 * t)) / SR) * hump(t) ** 0.5)(T(rng.uniform(0.14, 0.4)), f) for f in rng.uniform(1900, 3400, int(rng.integers(4, 8)))], 0.34      # blackbird
s = 32; x = np.zeros(int(s * SR)); at = 0.3
while at < s - 4:
    k = int(rng.choice([0, 1, 2, 3], p=[0.3, 0.25, 0.2, 0.25])); notes, gap = chirp(k); g = rng.uniform(0.12, 0.8); p = at
    for y in notes: i = int(p * SR); x[i:i + len(y)] += g * y; p += gap * rng.uniform(0.9, 1.15)
    at += rng.uniform(0.25, 1.9)
wet = fftconvolve(x, rng.normal(0, 1, int(0.9 * SR)) * np.exp(-T(0.9) * 6) * 0.03)[: len(x)]; save("birds", x + wet, 0.6)
s = 12; t = T(s); x = np.zeros(len(t))
for f, r, g in ((4350, 15.0, 1), (4720, 13.3, 0.7), (3900, 17.1, 0.5)): x += g * np.sin(2 * np.pi * f * t) * np.clip(np.sin(2 * np.pi * r * t) * 3, 0, 1) * (np.sin(2 * np.pi * t * r / 12 + g * 5) > -0.2)
for a in (3.1, 8.4):
    for d, l in ((0, 0.35), (0.62, 0.16), (0.86, 0.7)): u = T(l); i = int((a + d) * SR); x[i:i + len(u)] += 2.2 * np.sin(2 * np.pi * (395 - 30 * u) * u) * np.sin(np.pi * u / l) ** 0.8 * (0.5 if a > 5 else 1)
save("night", loop(low(x, 6500), 0.5), 0.5)
s = 17; x = np.zeros(int(s * SR))      # talk across the market, too far off to follow
for v in range(9):
    f0 = rng.uniform(95, 140) if v % 2 else rng.uniform(180, 240); p = rng.uniform(0, 1.5)
    while p < s - 1:
        for _ in range(int(rng.integers(3, 9))):
            l = rng.uniform(0.09, 0.24)
            if p + l > s - 0.3: break
            F = rng.uniform(320, 760), rng.uniform(900, 2100); y = voice(f0 * rng.uniform(0.85, 1.25), l, ((F[0], 7, 1.0), (F[1], 9, 0.6), (2700, 9, 0.2)), 0.05, 0.06) * env(int(l * SR), 0.02, 0.06); i = int(p * SR); x[i:i + len(y)] += y * rng.uniform(0.25, 1); p += l * rng.uniform(0.9, 1.3)
        p += rng.uniform(0.3, 2.2)
x = low(x, 3200); wet = fftconvolve(x, rng.normal(0, 1, int(0.5 * SR)) * np.exp(-T(0.5) * 9) * 0.05)[: len(x)]; save("murmur", loop(x + 0.8 * wet), 0.55)
s = 7; t = T(s); x = 0.7 * low(noise(s), 220) * 2 * (0.7 + 0.3 * np.sin(2 * np.pi * t * 0.5)) + 0.25 * band(noise(s), 900, 3600) * (0.5 + 0.5 * slow(s, 7))
for k in range(26): i = int(rng.uniform(0, s - 0.2) * SR); u = T(0.09); x[i:i + len(u)] += rng.uniform(0.2, 0.9) * np.sin(2 * np.pi * rng.uniform(170, 420) * u) * np.exp(-u * 45)
save("cart", loop(x, 0.6), 0.6)
# ---- Single sounds ----
def modes(s, f0, parts, hit=0.3): t = T(s); y = sum(g * np.sin(2 * np.pi * f0 * r * t + rng.uniform(0, 6)) * np.exp(-t * d) for r, g, d in parts); n = int(0.012 * SR); y[:n] += hit * rng.normal(0, 1, n) * np.linspace(1, 0, n); return y
save("anvil", modes(1.5, 1180, ((1, 1, 5), (1.62, 0.7, 7), (2.41, 0.6, 9), (3.3, 0.45, 13), (4.7, 0.3, 20), (0.31, 0.35, 28)), 0.9), 0.75)
save("chop", (lambda t: (rng.normal(0, 1, len(t)) * np.exp(-t * 90) * 0.8 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 26) + 0.6 * np.sin(2 * np.pi * 470 * t) * np.exp(-t * 38) + 0.35 * band(rng.normal(0, 1, len(t)), 900, 3800) * np.exp(-t * 22)))(T(0.45)), 0.8)
save("bell", modes(8.0, 236, ((0.5, 0.7, 0.42), (1, 0.9, 0.55), (1.19, 0.8, 0.7), (1.5, 0.35, 0.95), (2.0, 1.0, 1.0), (2.51, 0.35, 1.7), (2.66, 0.3, 1.9), (3.01, 0.35, 2.3), (4.1, 0.25, 3.4), (5.4, 0.15, 5)), 0.25), 0.8)
save("clop", (lambda t: np.sin(2 * np.pi * (300 - 700 * t) * t) * np.exp(-t * 60) + 0.5 * band(rng.normal(0, 1, len(t)), 300, 2400) * np.exp(-t * 70))(T(0.16)), 0.7)
save("splash", (lambda t: band(rng.normal(0, 1, len(t)), 500, 5200) * np.exp(-t * 9) * np.clip(t / 0.02, 0, 1))(T(0.6)), 0.5)
n = int(1.15 * SR); t = T(1.15); save("sheep", voice(255 * (1 + 0.05 * np.sin(2 * np.pi * 7.5 * t)) * (1 - 0.12 * t), 1.15, ((640, 6, 1), (1250, 7, 0.9), (2600, 8, 0.5)), 0.1, 0.08) * (0.55 + 0.45 * np.sin(2 * np.pi * 7.5 * t)) * env(n, 0.05, 0.25), 0.6)
n = int(1.9 * SR); t = T(1.9); save("cow", voice(105 + 38 * np.sin(np.pi * np.clip(t / 1.7, 0, 1)) ** 1.4, 1.9, ((330, 6, 1), (720, 6, 0.6), (1500, 7, 0.16)), 0.18, 0.05) * env(n, 0.22, 0.5), 0.7)
y = np.zeros(int(1.5 * SR)); p = 0.0
for k, l in enumerate((0.07, 0.07, 0.08, 0.07, 0.34)): u = T(l); f = (430 + 230 * np.exp(-u * 30)) if k < 4 else 520 + 330 * np.sin(np.pi * u / l); v = voice(f, l, ((820, 5, 1), (1900, 6, 0.7), (3300, 8, 0.3)), 0.2, 0.1) * env(len(u), 0.008, 0.05); i = int(p * SR); y[i:i + len(v)] += v[: len(y) - i]; p += l + (0.16 if k < 3 else 0.09)
save("hen", y, 0.5)
y = np.zeros(int(1.3 * SR))
for k, a in enumerate((0, 0.34, 0.7)): l = 0.24; u = T(l); v = voice(330 + 210 * (u > 0.09), l, ((900, 5, 1), (1700, 6, 0.9), (2900, 7, 0.5)), 0.3, 0.08) * env(len(u), 0.015, 0.08); i = int(a * SR); y[i:i + len(v)] += v
save("goose", y, 0.5)
# ---- The lute: plucked strings, a small dance of my own in D dorian ----
def pluck(f, l, soft=0.5): n = int(SR / f); b = rng.uniform(-1, 1, n); b = low(np.tile(b, 3), 3800 * soft + 900)[n:2 * n]; m = int(l * SR); y = np.zeros(m + n); y[:n] = b; a = [1.0] + [0.0] * (n - 1) + [-0.4985, -0.4985]; e = np.zeros(m); e[:n] = b; return lfilter([1.0], a, e) * np.exp(-T(l)[:m] * 1.2)
N = dict(D3=146.83, F3=174.61, G3=196.0, A3=220.0, C4=261.63, D4=293.66, E4=329.63, F4=349.23, G4=392.0, A4=440.0, B4=493.88, C5=523.25, D5=587.33); q = 0.30
tune = "D4 F4 G4 A4 - A4 B4 A4 | G4 E4 C4 E4 - - G4 F4 | E4 F4 D4 - D4 E4 F4 G4 | A4 - C5 A4 G4 E4 D4 - | D5 C5 A4 B4 - A4 G4 A4 | F4 G4 A4 F4 E4 C4 D4 E4 | F4 E4 D4 C4 E4 - G4 - | D4 - A3 - D4 - - -".replace("|", " ").split(); bass = "D3 A3 C4 G3 D3 A3 C4 G3 D3 F3 A3 A3 D3 A3 D3 A3 D3 G3 A3 D3 F3 A3 C4 G3 D3 A3 C4 G3 D3 A3 D3 D3".split(); x = np.zeros(int((len(tune) * q + 3) * SR))
for k, nt in enumerate(tune):
    i = int((k * q + rng.uniform(-0.008, 0.012)) * SR)
    if nt != "-": y = pluck(N[nt], 1.6, 0.6); x[i:i + len(y)] += 0.8 * y * rng.uniform(0.8, 1)
    if k % 2 == 0: y = pluck(N[bass[k // 2]], 1.9, 0.3); x[i:i + len(y)] += 0.6 * y
body = fftconvolve(x, sum(np.sin(2 * np.pi * f * T(0.12)) * np.exp(-T(0.12) * 50) for f in (110, 215, 430)) * 0.012)[: len(x)]; save("lute", high(x + body, 90), 0.6)
