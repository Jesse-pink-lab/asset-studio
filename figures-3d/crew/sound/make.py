"""The sounds of the page, cut out of real recordings: Freesound users' own, as published in FSD50K (Universitat Pompeu Fabra) with a licence for every clip, and one from the sound map radio aporee (Internet Archive). Only CC0, public domain and CC BY are used here.

python crew/sound/make.py [fetch]      fetch: download the recordings again -> crew/sound/source/wav
-> crew/play/assets/shots.flac (footfalls, creaks, sand, gear, cloth, gulls, radio, voice: one behind the other), harbour.mp3, water.mp3 (long), sounds.json (where each begins, how long, the loudness of his voice for his lips)
His footfalls: boards.py (wood), footfalls.py (finds and cuts whole footfalls: stone). Which recordings: chosen by ear, blind, not by title (crew/logs/boots_listening.md): the one called "deck walking" is heard as stone.
"""
import json, subprocess, sys, wave; from pathlib import Path; import numpy as np
from scipy.ndimage import minimum_filter1d; from footfalls import SR, band, cut, footfalls, level, load; from boards import boards
here = Path(__file__).resolve().parent; WAV = here / "source/wav"; OUT = here.parent / "play/assets"
# clip: (title, author, licence, what for)
FROM = {
    407450: ("Footsteps On Wood", "JordanWoodland", "CC0", "his boots on boards: the knock of a wooden patio"), 405112: ("WoodType_1_Footstep_LeatherBoot", "monte32", "CC0", "his boots on boards: a leather boot settling on wood"), 275252: ("footsteps wooden dock low boomy", "lwdickens", "CC0", "the low swing of the jetty's boards, recorded on a wooden dock"),
    219673: ("Footsteps on Concrete", "harrietniamh", "CC0", "his boots on stone, outdoors"), 154663: ("Footsteps_Deck_Walking", "crcavol", "CC0", "sand under his soles as they leave the stone"), "aporee_37135_42540": ("Viaducto de Conchi - Footsteps on a wooden bridge", "Felix Blume", "public domain", "boards that creak under him, recorded on a wooden bridge"),
    405043: ("metal clips and climbing gear handling", "kyles", "CC0", "his buckles and straps, very faint"), 208689: ("jacket zipping and rustling", "Ownederd", "CC0", "his clothes"),
    254130: ("Harbor Ambience 2", "cliftonmcarlson", "CC0", "the harbour"), 275617: ("Marina Ambient", "Chernoby", "CC0", "the harbour"), 58504: ("Small waves at a small pier", "Satoration", "CC BY 3.0", "water under the planks"), 58503: ("Middle waves at a small pier", "Satoration", "CC BY 3.0", "water under the planks"),
    73497: ("Gull", "nigelcoop", "CC0", "a herring gull"), 207131: ("Seagulls_Circling", "ahill86", "CC0", "gulls"),
    95672: ("frequency_change_approved", "Corsica_S", "CC BY 3.0", "the voice in the radio, through a real walkie-talkie"), 67662: ("voice_male_radio_roger_that_2", "qubodup", "CC0", "the voice in the radio"), 168560: ("Here_we_go", "AlienXXX", "CC BY 3.0", "his own voice"),
}
def page(k): return f"https://archive.org/details/{k}" if isinstance(k, str) else f"https://freesound.org/s/{k}/"
def fetch():
    WAV.mkdir(parents=True, exist_ok=True); get = lambda url, f: subprocess.run(["curl", "-sfL", "--max-time", "90", url, "-o", str(f)])
    for k in FROM:
        if isinstance(k, str): (WAV / f"{k}.mp3").exists() or get(f"https://archive.org/download/{k}/PaspontdeboisviaducdeconchiCL170713T05441khz.mp3", WAV / f"{k}.mp3"); continue
        for part in ("dev", "eval"):
            if not (WAV / f"{k}.wav").exists(): get(f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/{part}/{k}.wav", WAV / f"{k}.wav")
def read(k): w = wave.open(str(WAV / f"{k}.wav")); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768; assert w.getframerate() == SR; return a.reshape(-1, w.getnchannels()).mean(1)
def fade(a, i=.004, o=.03): a = a.copy(); n, m = int(i * SR), int(o * SR); a[:n] *= np.linspace(0, 1, n); a[-m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2; return a
def peak(a, p): return a * p / np.abs(a).max()
def loud(a, db): e = level(a, 50); s = e[e > e.max() * .15]; return a * 10 ** (db / 20) / np.sqrt((s ** 2).mean())
def hits(a, floor, gap, rise=9):
    """Where something strikes: louder than floor (dB) and suddenly louder than just before."""
    h = int(SR * .004); d = 20 * np.log10(level(a, 6)[::h]); out = []; i = 3
    while i < len(d) - 5:
        if d[i] > floor and d[i] > d[max(0, i - 9):i - 1].max() + rise: out.append(i * h); i += int(gap / .004)
        else: i += 1
    return out
def weight(a, low=0.0, high=0.0): b = band(a, None, 190); t = a - band(a, None, 4500); return a + b * (10 ** (low / 20) - 1) + t * (10 ** (high / 20) - 1)      # decibels below 190 and above 4500 hertz
def loud_as(S, db, even=.6, most=9.5):
    """All footfalls of a set at one loudness (8 ms), of their natural differences 40 % left. No heel sticks out by more than `most` decibels: what does is turned down for a moment, not cut off."""
    p = np.array([level(s, 8).max() for s in S]); m = np.median(p); out = []
    for s, q in zip(S, p): top = q * 10 ** (most / 20); s = np.pad(s, 200); g = np.minimum(1, top / np.maximum(np.abs(s), 1e-9)); g = minimum_filter1d(g, 89); g = np.convolve(g, np.hanning(67) / np.hanning(67).sum(), "same"); out.append((s * g)[200:-200] * (m / q) ** even / m * 10 ** (db / 20))
    return out
def tight(S, bass, die, after=.035):
    """Out of doors a board has no room to boom in: the low end a little down, and it dies away sooner."""
    return [(s + band(s, None, 170) * (10 ** (bass / 20) - 1)) * np.exp(-np.maximum(np.arange(len(s)) / SR - .012 - after, 0) / (die / 1000)) for s in S]
def heavy(S, slower, low, click):
    """The same boots with more man in them: a little lower, and a short thud that is over before it could sound like a board."""
    out = []
    for s in S: x = np.interp(np.arange(int(len(s) * slower)) / slower, np.arange(len(s)), s); t = np.arange(len(x)) / SR - .012; out.append(x + band(x, 85, 250) * (10 ** (low / 20) - 1) * np.exp(-np.maximum(t - .025, 0) / .032) + band(x, 1300, None) * (10 ** (click / 20) - 1))
    return out
def whole(k, pace, heels, long, fall):
    """The footfalls whose heels touch at these seconds of a recording."""
    b, U = footfalls(load(WAV / f"{k}.wav"), pace, long); V = [min(U, key=lambda u: abs(u["at"] / SR - t)) for t in heels]; assert all(abs(u["at"] / SR - t) < .03 for u, t in zip(V, heels)); return [cut(b, u, fall) for u in V]
def pieces(k, T, lo, hi, i, o, db=-14):
    """Creaks and scuffs: from second to second, all equally loud."""
    a = band(load(k), lo, hi); S = [fade(a[int(t0 * SR):int(t1 * SR)], i, o) for t0, t1 in T]; return [s / level(s, 15).max() * 10 ** (db / 20) for s in S]
def bursts(a, n, floor, gap, long, lo, hi, p):
    a = band(a, lo, hi); H = hits(a, floor, gap, 7); S = [fade(a[max(0, t - int(.01 * SR)):t + int(long * SR)], .006, .10) for t in H if t + long * SR < len(a)]; S.sort(key=lambda s: -level(s, 20).max()); S = S[:n]; m = np.median([np.abs(s).max() for s in S]); return [np.clip(s * p / m, -.95, .95) for s in S]
def stereo_loop(parts, secs, lo, db):
    """A wide, calm ground of sound: different stretches of the same place left and right, faded into each other. parts: (clip, from, to, share)."""
    out = np.zeros((2, int(secs * SR))); X = int(2.5 * SR); up = np.sin(np.linspace(0, np.pi / 2, X))
    for side in (0, 1):
        for q, (k, t0, t1, share) in enumerate(parts):
            a = band(read(k), lo)[int(t0 * SR):int(t1 * SR)]; a = a / np.sqrt((a ** 2).mean()); at = -int(((side * .47 + q * .23) % 1) * len(a));
            while at < out.shape[1]:
                s = a.copy(); s[:X] *= up; s[-X:] *= up[::-1]; b, e = max(0, at), min(out.shape[1], at + len(s))
                if e > b: out[side, b:e] += s[b - at:e - at] * share
                at += len(s) - X
    m = out.mean(0); out = out * .85 + m * .15; return out * 10 ** (db / 20) / np.sqrt((out ** 2).mean())
def calm(a, over=3, much=.85):
    """Single slaps of water that would drown his steps are turned down: what is more than `over` decibels above the middle loses `much` of the rest."""
    e = np.sqrt(np.convolve((a ** 2).mean(0), np.ones(5292) / 5292, "same") + 1e-12); d = 20 * np.log10(e); g = -np.maximum(d - np.median(d) - over, 0) * much; g = np.convolve(g, np.hanning(4411) / np.hanning(4411).sum(), "same"); return a * 10 ** (g / 20)
def save(name, a, *how):
    a = np.clip(a, -.98, .98); f = here / "source" / f"{name}.wav"; w = wave.open(str(f), "wb"); w.setnchannels(1 if a.ndim == 1 else 2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((a.T.reshape(-1) * 32767).astype("<i2").tobytes()); w.close(); o = OUT / f"{name}.{how[0]}"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), *how[1:], str(o)], check=True); f.unlink(); return o
def main():
    stone = lambda long, fall: whole(219673, 510, (.68, 1.23, 1.76, 2.36, 2.91, 3.42, 4.39, 4.86, 5.32, 5.80, 6.31), long, fall); bank = {"deck": loud_as(tight(boards(), -4, 75), -14) + loud_as(tight(boards(run=True), -1, 70), -14), "deckrun": loud_as(tight(boards(run=True), -1, 70), -13, .75), "jetty": loud_as(tight(boards(jetty=True), -3, 100), -14, .75), "jettyrun": loud_as(tight(boards(run=True, jetty=True), -2, 75), -13, .75), "stone": loud_as(heavy(stone(.42, .12), 1.06, 8, -2), -14, .8, 9), "stonerun": loud_as(heavy(stone(.33, .11), 1.08, 11, -2.5), -14, .8, 9),
         "creak": pieces(WAV / "aporee_37135_42540.mp3", [(17.70, 17.96), (40.38, 40.66), (50.09, 50.27), (57.82, 57.95), (96.41, 96.61), (107.62, 107.90), (141.77, 141.90), (208.78, 208.89)], 900, 7000, .02, .05), "grit": pieces(WAV / "154663.wav", [(13.10, 13.24), (13.62, 13.75), (13.75, 13.88), (.72, .85), (8.52, 8.62), (15.70, 15.84), (3.73, 3.86), (7.02, 7.13)], 700, 9000, .015, .06),
         "gear": bursts(read(405043), 9, -44, .35, .34, 900, 12000, .42), "cloth": bursts(read(208689), 7, -46, .5, .42, 250, 9000, .40)}
    g = band(read(73497), 500, 9000); h = band(read(207131), 450, 9000); cut = lambda a, t0, t1, i=.05, o=.35: fade(a[int(t0 * SR):int(t1 * SR)], i, o); quiet = lambda a, db: a * np.clip((20 * np.log10(level(a, 40) / np.abs(a).max()) - db) / 8, 0, 1)
    bank["gull"] = [peak(x, .6) for x in (cut(g, 0, 3.6), cut(g, .9, 2.7), cut(quiet(h, -30), 13.6, 15.7))]
    # the radio: the squelch opens, hiss, the voice, and it closes; the second answer is laid into the same hiss
    r = band(read(95672), 180, 6500); base = loud(fade(r[int(.02 * SR):int(2.70 * SR)], .002, .02), -19); hiss = r[int(.12 * SR):int(.52 * SR)]; v = read(67662); v = band(np.tanh(loud(band(v, 380, 3000), -15) * 2.2) / 2.2, 350, 3400); v = np.r_[np.zeros(int(.16 * SR)), fade(v, .004, .02), np.zeros(int(.20 * SR))]; n = len(v); bed = np.tile(np.r_[hiss, hiss[::-1]], 4)[:n] * 10 ** (-19 / 20) / np.sqrt((r[int(.6 * SR):int(2.0 * SR)] ** 2).mean()) * .8; click = base[-int(.30 * SR):]; open_ = base[:int(.03 * SR)]; bank["base"] = [base, np.r_[open_, loud(v, -19) + bed, click]]
    # he stands in the open: nothing comes back, and a voice is a little duller there than at a microphone
    say = loud(fade(weight(np.r_[band(read(168560), 95, 11000), np.zeros(int(.04 * SR))], -1, -4), .004, .06), -18.5); bank["say"] = [say]
    bank["key"] = [peak(fade(band(base[-int(.30 * SR):-int(.12 * SR)], 400), .001, .05), .52), peak(fade(band(base[:int(.05 * SR)], 400), .001, .03), .46)]
    shots, index, at = [], {}, 0; rest = np.zeros(int(.05 * SR))
    for name, L in bank.items():
        index[name] = []
        for s in L: shots += [s, rest]; index[name].append([round(at / SR, 4), round(len(s) / SR, 4)]); at += len(s) + len(rest)
    f = save("shots", np.concatenate(shots), "flac", "-compression_level", "12"); harbour = stereo_loop([(254130, .8, 26.2, 1.0), (275617, 4.0, 20.0, .8)], 44, 70, -27); water = calm(stereo_loop([(58504, 1.0, 23.8, 1.0), (58503, .8, 24.0, .7)], 40, 120, -27)); a = save("harbour", harbour, "mp3", "-b:a", "160k"); b = save("water", water, "mp3", "-b:a", "160k")
    e = level(say, 24)[::int(SR / 60)]; e = (e / np.percentile(e, 97)).clip(0, 1); info = dict(shots=index, say=e.round(3).tolist(), long=dict(harbour=44, water=40), sources=[dict(page=page(k), title=t, by=u, licence=l, use=w) for k, (t, u, l, w) in FROM.items()]); (OUT / "sounds.json").write_text(json.dumps(info))
    print({k: len(v) for k, v in index.items()}, round(at / SR, 1), "s of single sounds;", {x.name: f"{x.stat().st_size / 1e6:.2f} MB" for x in (f, a, b)}); print("his line", round(len(say) / SR, 2), "s, loud:", "".join("_.:-=+*#"[int(x * 7.99)] for x in e))
if __name__ == "__main__":
    if "fetch" in sys.argv: fetch()
    main()
