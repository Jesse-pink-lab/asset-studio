# Boots on wood and stone: the recipe of ChatGPT 6.3 Astra (30 December 2026)

Asked for by the owner. Astra worked alone, without seeing the other set, and made 84 footfalls. Its boards are in the page (`sound/boards.py`, the same sounds, a little less boom); its stone is not: Astra itself, blind, heard stone in it, Gemini 4 Neon wood (`boots_listening.md`).

---

## Harbour boots (Astra's own words)

I heard audio previews of the source recordings, trial edits and demos.
I also checked the waveform timing, tails and spectrum. I have not heard the full scene.

### Five CC0 recordings from the supplied collection

- [JordanWoodland, Footsteps On Wood](https://freesound.org/s/407450/) gives the outdoor patio knock and the changing note from board to board.
- [monte32, WoodType 1 Footstep LeatherBoot](https://freesound.org/s/405112/) adds a leather army boot settling and scuffing on wood.
- [lwdickens, footsteps wooden dock low boomy](https://freesound.org/s/275252/) supplies the low vibration under the jetty.
- [sturmankin, paving 17c boots run](https://freesound.org/s/273116/) gives stone its weight. Real slabs on earth, recorded in a basement. I kept only the close, dry impact.
- [USC / Craig Smith, R27-45 Footsteps on Hard Surface](https://archive.org/details/Red_Library_Footsteps_4) adds a short hard edge and a scatter of grit.

### Edits

I paired recordings of like surfaces. Wood and stone share no audio.
On boards the softer sole follows the heel by about 60 ms walking and 17 ms running.
The jetty uses the same contacts plus the low part of the dock recording, rolled off above 355 Hz.
Stone has one compact strike. I slowed the two sources, softened the sharp slap and brought up the body of the boot.
I removed low rumble, kept the initial strike strongest and faded each tail before the next footfall.
No synthetic impacts, gate, noise reduction or added room sound.

### Playback

- Play one file per heel. The ball is already in it. Start 529 / (44100 × playbackRate) seconds before contact.
- Follow the animation. The demos use the measured 530 ms walking and 350 ms running with small timing variations.
- Shuffle the 14 takes per set. Avoid the last three numbers even across deck and jetty. Vary rate from 0.98 to 1.02 and gain by ±0.55 dB.
- Use a common fader. Relative levels are baked in at deck 0 dB, jetty +0.8 dB, stone −1.2 dB and running +3.2 dB on each surface.
- Each demo separately peaks at −6 dBFS for audition. Preserve the bank levels in the page. Leave the low-pass open at 3 m.
- Use stone for the stairs. For the pontoon try jetty at −0.6 dB. I have no separate float recording.

The main uncertainty is how much jetty resonance survives small speakers and the water bed.
The paving and hard-surface pair is a stand-in for granite. Check its grit against the separate gear track.

Run make_a.py with the project Python, NumPy, SciPy and ffmpeg on PATH. It checks the five source hashes in ../cand.
