# How people really do it

Numbers to animate by, with where they come from. "Counted" means measured from a film or recording by us or our researchers.

| Job | Numbers and posture | Basis |
|---|---|---|
| Smith | 95 to 120 blows a minute within a heat. Hammer to head height for hard blows. Stand close, upright, weight even. Loose grip near the handle's end, use the rebound. Tongs hand low and relaxed, bar turned every 1 to 5 blows. | Counted from commons.wikimedia.org/wiki/File:Uyghur_blacksmiths_-_Yengisar_Flickr.webm and File:Acampamento_Farroupilha,_Parque_da_Harmonia,_Porto_Alegre,_Brasil_2015_17.webm; ABANA, ocblacksmith.com/ABANAControlledHandForging.pdf p. 15 |
| Splitting wood | 25 to 35 strokes a minute. Hands 0.30 m apart at the top, 0.16 m at the end. Downswing 0.45 s. | FAO, fao.org/4/x5373e/x5373e04.htm; CMU 79_01 |
| Sweeping | About 70 strokes a minute. Hands 0.35 to 0.5 m apart, the lower hand travels 0.3 to 0.4 m, trunk bent 24 to 41 degrees. | CMU 13_23, 13_24, 14_16 |
| Scythe | 20 to 25 strokes a minute, swath 1.5 to 2.2 m, step 10 to 20 cm, cut in 0.9 s or less. | scytheconnection.com/adp/techn2.html; commons.wikimedia.org/wiki/File:Vikatikoolitus._How_to_use_a_scythe.webm |
| Carrying on the hip | Trunk leans about 3 degrees away from the load, wrist 0.27 m below the shoulder. | RoboMoCap LM18 |
| Load on the shoulder | Hand at shoulder height, elbow bent 130 to 145 degrees, trunk leans 1 to 3 degrees away. | RoboMoCap LM17 |
| Lute | Neck slightly raised and forward, back upright, feet flat, right forearm 25 to 30 degrees to the centre line, little finger on the soundboard. | luteshop.co.uk/articles/rhtechnique |
| Pole fishing | Long rod without a reel, thick butt, two hands. | Treatise of 1496, gutenberg.org/files/57943 |
| Hoeing | 53 strokes a minute with a low lift, 21 with a high lift. | Claimed: sciencedirect.com/science/article/abs/pii/0169814192901015 |
| Well crank | About 30 turns a minute, shaft at 0.9 of elbow height, crank 0.45 of the reach from shoulder to grip. | Claimed: mdpi.com/2673-4591/132/1/2 |

Limits we hold ourselves to: palm drift on a handle under 5 mm, hammer face within 10 mm and 5 degrees of the iron, basket tilt under 10 degrees,
planted feet sliding under 5 mm, a touch counts between 3 mm inside and 5 mm outside a surface, no joint jitter at 8 to 12 Hz except at blows.

CMU recordings of subjects 62, 79, 80 and 143 were taken at 60 frames a second but the common BVH files say 120, so they play at double speed
(github.com/nghorbani/amass/issues/75). `bvh.py` corrects this. Subject 79 mimes without tools.
